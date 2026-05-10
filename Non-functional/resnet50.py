#!/usr/bin/env python3
import argparse
import csv
import json
import os
import subprocess
import sys
import time
import venv
from datetime import datetime, timezone
from pathlib import Path


RESULT_DIR = Path.home() / "ai-benchmark-results"
VENV_DIR = Path.home() / "venvs" / "resnet50-native"


def now():
    return time.time()


def utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


def run(cmd, check=True):
    print(f"\n>>> {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=check)


def ensure_venv():
    if not VENV_DIR.exists():
        print(f"Creating venv: {VENV_DIR}", flush=True)
        venv.create(VENV_DIR, with_pip=True)

    pip = VENV_DIR / "bin" / "pip"

    run(f"{pip} install --upgrade pip")

    run(f"{pip} install tensorflow==2.16.2 psutil pynvml")

    run(
        f"{pip} install "
        "nvidia-cublas-cu12 "
        "nvidia-cuda-cupti-cu12 "
        "nvidia-cuda-nvcc-cu12 "
        "nvidia-cuda-nvrtc-cu12 "
        "nvidia-cuda-runtime-cu12 "
        "nvidia-cudnn-cu12 "
        "nvidia-cufft-cu12 "
        "nvidia-curand-cu12 "
        "nvidia-cusolver-cu12 "
        "nvidia-cusparse-cu12 "
        "nvidia-nccl-cu12 "
        "nvidia-nvjitlink-cu12"
    )


def get_site_packages(py):
    return subprocess.check_output(
        [str(py), "-c", "import site; print(site.getsitepackages()[0])"],
        text=True,
    ).strip()


def build_cuda_ld_library_path(py, existing_ld_library_path):
    site_packages = get_site_packages(py)

    nvidia_libs = [
        f"{site_packages}/nvidia/cublas/lib",
        f"{site_packages}/nvidia/cuda_cupti/lib",
        f"{site_packages}/nvidia/cuda_nvcc/lib",
        f"{site_packages}/nvidia/cuda_nvrtc/lib",
        f"{site_packages}/nvidia/cuda_runtime/lib",
        f"{site_packages}/nvidia/cudnn/lib",
        f"{site_packages}/nvidia/cufft/lib",
        f"{site_packages}/nvidia/curand/lib",
        f"{site_packages}/nvidia/cusolver/lib",
        f"{site_packages}/nvidia/cusparse/lib",
        f"{site_packages}/nvidia/nccl/lib",
        f"{site_packages}/nvidia/nvjitlink/lib",
    ]

    parts = [p for p in nvidia_libs if Path(p).exists()]

    if existing_ld_library_path:
        parts.append(existing_ld_library_path)

    return ":".join(parts)


TRAIN_SCRIPT = r'''
import json
import os
import subprocess
import threading
import time

import psutil
import tensorflow as tf


def now():
    return time.time()


def emit(event, **kwargs):
    print(json.dumps({
        "event": event,
        "timestamp": now(),
        **kwargs,
    }), flush=True)


def env_int(name, default):
    return int(os.environ.get(name, default))


def query_gpu():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

        if not out:
            return None

        util, mem = [x.strip() for x in out.splitlines()[0].split(",")]
        return {
            "gpu_util_percent": float(util),
            "gpu_mem_mib": float(mem),
        }
    except Exception:
        return None


class ResourceSampler:
    def __init__(self, interval=1.0):
        self.interval = interval
        self.samples = []
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.proc = psutil.Process(os.getpid())

    def start(self):
        psutil.cpu_percent(interval=None)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=5)

    def _run(self):
        while not self.stop_event.is_set():
            sample = {
                "timestamp": now(),
                "cpu_percent": psutil.cpu_percent(interval=None),
                "process_rss_mib": self.proc.memory_info().rss / 1024 / 1024,
            }

            gpu = query_gpu()
            if gpu:
                sample.update(gpu)

            self.samples.append(sample)
            time.sleep(self.interval)

    def summary(self):
        def avg(key):
            vals = [x[key] for x in self.samples if key in x]
            return sum(vals) / len(vals) if vals else None

        def peak(key):
            vals = [x[key] for x in self.samples if key in x]
            return max(vals) if vals else None

        return {
            "resource_samples": len(self.samples),
            "avg_cpu_percent": avg("cpu_percent"),
            "peak_cpu_percent": peak("cpu_percent"),
            "avg_process_rss_mib": avg("process_rss_mib"),
            "peak_process_rss_mib": peak("process_rss_mib"),
            "avg_gpu_util_percent": avg("gpu_util_percent"),
            "peak_gpu_util_percent": peak("gpu_util_percent"),
            "avg_gpu_mem_mib": avg("gpu_mem_mib"),
            "peak_gpu_mem_mib": peak("gpu_mem_mib"),
        }


def conv_bn_relu(x, filters, kernel_size, strides=1):
    x = tf.keras.layers.Conv2D(
        filters,
        kernel_size,
        strides=strides,
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
    )(x)
    x = tf.keras.layers.BatchNormalization()(x)
    return tf.keras.layers.ReLU()(x)


def bottleneck_block(x, filters, strides=1, projection=False):
    shortcut = x

    x = conv_bn_relu(x, filters, 1, strides=strides)
    x = conv_bn_relu(x, filters, 3, strides=1)

    x = tf.keras.layers.Conv2D(
        filters * 4,
        1,
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
    )(x)
    x = tf.keras.layers.BatchNormalization()(x)

    if projection:
        shortcut = tf.keras.layers.Conv2D(
            filters * 4,
            1,
            strides=strides,
            padding="same",
            use_bias=False,
            kernel_initializer="he_normal",
        )(shortcut)
        shortcut = tf.keras.layers.BatchNormalization()(shortcut)

    x = tf.keras.layers.Add()([x, shortcut])
    return tf.keras.layers.ReLU()(x)


def make_stage(x, filters, blocks, first_stride):
    x = bottleneck_block(x, filters, strides=first_stride, projection=True)
    for _ in range(1, blocks):
        x = bottleneck_block(x, filters)
    return x


def build_resnet50(input_shape, num_classes):
    inputs = tf.keras.Input(shape=input_shape)

    x = tf.keras.layers.Conv2D(
        64,
        7,
        strides=2,
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
    )(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.MaxPooling2D(pool_size=3, strides=2, padding="same")(x)

    x = make_stage(x, 64, 3, 1)
    x = make_stage(x, 128, 4, 2)
    x = make_stage(x, 256, 6, 2)
    x = make_stage(x, 512, 3, 2)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    return tf.keras.Model(inputs, outputs, name="ResNet50")


def make_dataset(batch_size, image_size, num_classes):
    def make_one_batch(_):
        images = tf.random.uniform(
            [batch_size, image_size, image_size, 3],
            dtype=tf.float32,
        )
        labels = tf.random.uniform(
            [batch_size],
            minval=0,
            maxval=num_classes,
            dtype=tf.int32,
        )
        return images, labels

    ds = tf.data.Dataset.range(10**12)
    ds = ds.map(make_one_batch, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


class JsonEpochLogger(tf.keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.epoch_start = None

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch_start = now()
        emit("epoch_begin", epoch=epoch + 1)

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        emit(
            "epoch_end",
            epoch=epoch + 1,
            epoch_seconds=now() - self.epoch_start if self.epoch_start else None,
            loss=float(logs.get("loss", 0.0)),
            accuracy=float(logs.get("accuracy", 0.0)),
        )


def main():
    emit("process_start")

    epochs = env_int("EPOCHS", 10)
    batch_size = env_int("BATCH_SIZE", 32)
    samples = env_int("SAMPLES", 32000)
    image_size = env_int("IMAGE_SIZE", 128)
    num_classes = env_int("NUM_CLASSES", 1000)
    cpu_threads = env_int("CPU_THREADS", 8)

    tf.config.threading.set_intra_op_parallelism_threads(cpu_threads)
    tf.config.threading.set_inter_op_parallelism_threads(max(1, min(2, cpu_threads)))

    steps_per_epoch = max(1, samples // batch_size)

    emit(
        "config",
        mode=os.environ.get("BENCHMARK_MODE", "native_venv"),
        tensorflow_version=tf.__version__,
        epochs=epochs,
        batch_size=batch_size,
        samples=samples,
        image_size=image_size,
        num_classes=num_classes,
        steps_per_epoch=steps_per_epoch,
        cpu_threads=cpu_threads,
        gpus=[str(x) for x in tf.config.list_physical_devices("GPU")],
    )

    sampler = ResourceSampler(interval=1.0)
    sampler.start()

    start = now()

    model = build_resnet50(
        input_shape=(image_size, image_size, 3),
        num_classes=num_classes,
    )

    model.compile(
        optimizer=tf.keras.optimizers.SGD(
            learning_rate=0.1,
            momentum=0.9,
            nesterov=True,
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    ds = make_dataset(batch_size, image_size, num_classes)

    emit("train_start")

    history = model.fit(
        ds,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        verbose=0,
        callbacks=[JsonEpochLogger()],
    )

    elapsed = now() - start
    sampler.stop()

    final_loss = history.history.get("loss", [None])[-1]
    final_accuracy = history.history.get("accuracy", [None])[-1]

    emit(
        "train_done",
        train_elapsed_seconds=elapsed,
        final_loss=float(final_loss) if final_loss is not None else None,
        final_accuracy=float(final_accuracy) if final_accuracy is not None else None,
        **sampler.summary(),
    )


if __name__ == "__main__":
    main()
'''


def parse_json_events(text):
    events = []

    for line in text.splitlines():
        line = line.strip()

        if not line.startswith("{"):
            continue

        try:
            events.append(json.loads(line))
        except Exception:
            pass

    return events


def find_event(events, name):
    for e in events:
        if e.get("event") == name:
            return e

    return None


def write_result(row):
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    ts = int(now())

    json_path = RESULT_DIR / f"ai_worker1_native_venv_{ts}.json"
    csv_path = RESULT_DIR / f"ai_worker1_native_venv_{ts}.csv"

    json_path.write_text(json.dumps(row, indent=2))

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)

    print(f"\nSaved JSON: {json_path}")
    print(f"Saved CSV:  {csv_path}")


def print_benchmark_summary(row):
    print("\n========== BENCHMARK SUMMARY ==========")
    print(f"mode: {row.get('mode')}")
    print(f"tensorflow_version: {row.get('tensorflow_version')}")
    print(f"turnaround_time_seconds: {row.get('turnaround_seconds')}")
    print(f"waiting_time_seconds: {row.get('waiting_time_seconds')}")
    print(f"process_start_latency_seconds: {row.get('process_start_latency_seconds')}")
    print(f"startup_latency_seconds: {row.get('startup_latency_seconds')}")
    print(f"train_elapsed_seconds: {row.get('train_elapsed_seconds')}")
    print(f"final_loss: {row.get('final_loss')}")
    print(f"final_accuracy: {row.get('final_accuracy')}")
    print(f"avg_cpu_percent: {row.get('avg_cpu_percent')}")
    print(f"peak_cpu_percent: {row.get('peak_cpu_percent')}")
    print(f"avg_process_rss_mib: {row.get('avg_process_rss_mib')}")
    print(f"peak_process_rss_mib: {row.get('peak_process_rss_mib')}")
    print(f"avg_gpu_util_percent: {row.get('avg_gpu_util_percent')}")
    print(f"peak_gpu_util_percent: {row.get('peak_gpu_util_percent')}")
    print(f"avg_gpu_mem_mib: {row.get('avg_gpu_mem_mib')}")
    print(f"peak_gpu_mem_mib: {row.get('peak_gpu_mem_mib')}")
    print("=======================================\n")


def main():
    p = argparse.ArgumentParser()

    p.add_argument("--cpu", default="8")
    p.add_argument("--memory", default="15Gi")
    p.add_argument("--gpu-index", default="0")

    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--samples", type=int, default=32000)
    p.add_argument("--image-size", type=int, default=128)
    p.add_argument("--num-classes", type=int, default=1000)

    args = p.parse_args()

    ensure_venv()

    py = VENV_DIR / "bin" / "python"

    script_path = Path("/tmp/ai_native_train.py")
    script_path.write_text(TRAIN_SCRIPT)

    env = os.environ.copy()

    env["BENCHMARK_MODE"] = "native_venv"
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu_index)
    env["EPOCHS"] = str(args.epochs)
    env["BATCH_SIZE"] = str(args.batch_size)
    env["SAMPLES"] = str(args.samples)
    env["IMAGE_SIZE"] = str(args.image_size)
    env["NUM_CLASSES"] = str(args.num_classes)
    env["CPU_THREADS"] = str(args.cpu)

    env["LD_LIBRARY_PATH"] = build_cuda_ld_library_path(
        py,
        env.get("LD_LIBRARY_PATH", ""),
    )

    submit_ts = now()
    submit_iso = utc_now_iso()

    print(f"\n>>> LOCAL VENV submit time: {submit_iso}")
    print(f">>> CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}")
    print(f">>> LD_LIBRARY_PATH={env['LD_LIBRARY_PATH']}")

    proc = subprocess.Popen(
        [str(py), str(script_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        bufsize=1,
    )

    lines = []

    for line in proc.stdout:
        print(line, end="")
        lines.append(line)

    rc = proc.wait()

    completed_ts = now()

    text = "".join(lines)

    events = parse_json_events(text)

    process_start = find_event(events, "process_start")
    config = find_event(events, "config")
    train_start = find_event(events, "train_start")
    train_done = find_event(events, "train_done")

    row = {
        "mode": "native_venv",
        "status": "success" if rc == 0 else "failed",
        "return_code": rc,
        "tensorflow_version": config.get("tensorflow_version") if config else None,
        "cpu": args.cpu,
        "memory": args.memory,
        "gpu_index": args.gpu_index,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "samples": args.samples,
        "image_size": args.image_size,
        "num_classes": args.num_classes,
        "submit_time": submit_ts,
        "submit_time_iso": submit_iso,
        "completed_time": completed_ts,
        "turnaround_seconds": completed_ts - submit_ts,
        "waiting_time_seconds": 0.0,
        "process_start_latency_seconds": (
            process_start["timestamp"] - submit_ts if process_start else None
        ),
        "startup_latency_seconds": (
            train_start["timestamp"] - submit_ts if train_start else None
        ),
        "train_elapsed_seconds": (
            train_done.get("train_elapsed_seconds") if train_done else None
        ),
        "final_loss": train_done.get("final_loss") if train_done else None,
        "final_accuracy": train_done.get("final_accuracy") if train_done else None,
        "avg_cpu_percent": train_done.get("avg_cpu_percent") if train_done else None,
        "peak_cpu_percent": train_done.get("peak_cpu_percent") if train_done else None,
        "avg_process_rss_mib": train_done.get("avg_process_rss_mib") if train_done else None,
        "peak_process_rss_mib": train_done.get("peak_process_rss_mib") if train_done else None,
        "avg_gpu_util_percent": train_done.get("avg_gpu_util_percent") if train_done else None,
        "peak_gpu_util_percent": train_done.get("peak_gpu_util_percent") if train_done else None,
        "avg_gpu_mem_mib": train_done.get("avg_gpu_mem_mib") if train_done else None,
        "peak_gpu_mem_mib": train_done.get("peak_gpu_mem_mib") if train_done else None,
    }

    write_result(row)
    print_benchmark_summary(row)

    if rc != 0:
        sys.exit(rc)


if __name__ == "__main__":
    main()


