#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
BUILD_DIR = ROOT / ".build" / "tests" / "efficientnet-k8s"
RESULT_DIR = ROOT / "tests" / "results"
MODEL_NAME = "EfficientNetB0"


TRAIN_PY = r'''
import json
import os
import subprocess
import threading
import time

import psutil
import tensorflow as tf


MODEL_NAME = "EfficientNetB0"


def now():
    return time.time()


def emit(event, **kwargs):
    print(json.dumps({"event": event, "timestamp": now(), **kwargs}), flush=True)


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


def build_model(image_size, num_classes):
    base = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights=None,
        input_shape=(image_size, image_size, 3),
        pooling="avg",
    )
    out = tf.keras.layers.Dense(num_classes, activation="softmax")(base.output)
    return tf.keras.Model(base.input, out, name=MODEL_NAME)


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

    return (
        tf.data.Dataset.range(10**12)
        .map(make_one_batch, num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )


class EpochLogger(tf.keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        self.epoch_start = now()
        emit("epoch_begin", epoch=epoch + 1)

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        emit(
            "epoch_end",
            epoch=epoch + 1,
            epoch_seconds=now() - self.epoch_start,
            loss=float(logs.get("loss", 0.0)),
            accuracy=float(logs.get("accuracy", 0.0)),
        )


def main():
    emit("process_start")

    epochs = env_int("EPOCHS", 2)
    batch_size = env_int("BATCH_SIZE", 32)
    samples = env_int("SAMPLES", 32000)
    image_size = env_int("IMAGE_SIZE", 128)
    num_classes = env_int("NUM_CLASSES", 1000)
    cpu_threads = env_int("CPU_THREADS", 8)
    steps_per_epoch = max(1, samples // batch_size)

    tf.config.threading.set_intra_op_parallelism_threads(cpu_threads)
    tf.config.threading.set_inter_op_parallelism_threads(max(1, min(2, cpu_threads)))

    emit(
        "config",
        mode=os.environ.get("BENCHMARK_MODE", "k8s"),
        model=MODEL_NAME,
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

    sampler = ResourceSampler()
    sampler.start()

    start = now()

    model = build_model(image_size, num_classes)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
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
        callbacks=[EpochLogger()],
    )

    elapsed = now() - start
    sampler.stop()

    emit(
        "train_done",
        train_elapsed_seconds=elapsed,
        final_loss=float(history.history["loss"][-1]),
        final_accuracy=float(history.history["accuracy"][-1]),
        **sampler.summary(),
    )


if __name__ == "__main__":
    main()
'''


def now():
    return time.time()


def utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


def run(cmd, check=True, capture=False, quiet=False):
    if not quiet:
        print(f"\n>>> {cmd}")
    return subprocess.run(
        cmd,
        shell=True,
        check=check,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
    )


def write_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def stable_hash(content, extra):
    h = hashlib.sha256()
    h.update(content.encode())
    h.update(json.dumps(extra, sort_keys=True).encode())
    return h.hexdigest()[:12]


def registry_has_image(image):
    registry_repo, tag = image.rsplit(":", 1)
    registry, repo = registry_repo.split("/", 1)
    cmd = (
        "curl -fsSL "
        "-H 'Accept: application/vnd.docker.distribution.manifest.v2+json' "
        f"http://{registry}/v2/{repo}/manifests/{tag} >/dev/null"
    )
    return subprocess.run(cmd, shell=True).returncode == 0


def build_image(args):
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    write_text(BUILD_DIR / "train.py", TRAIN_PY)

    dockerfile = """FROM tensorflow/tensorflow:2.16.2-gpu

WORKDIR /app

RUN pip install --no-cache-dir psutil

COPY train.py .

ENV PYTHONUNBUFFERED=1

CMD ["python", "-u", "train.py"]
"""
    write_text(BUILD_DIR / "Dockerfile", dockerfile)

    tag = stable_hash(
        TRAIN_PY,
        {
            "model": MODEL_NAME,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "samples": args.samples,
            "image_size": args.image_size,
            "cpu": args.cpu,
            "memory": args.memory,
            "gpu": args.gpu,
        },
    )

    image = f"{args.registry}/{args.image_name}:{tag}"

    if args.reuse_image_if_exists and registry_has_image(image):
        print(f">>> Image already exists, reuse: {image}")
        return image

    run(f"docker build -t {image} {BUILD_DIR}")
    run(f"docker push {image}")
    return image


def parse_json_events(text):
    events = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{"):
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


def parse_k8s_time(value):
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def kubectl_json(cmd):
    result = run(cmd, capture=True, quiet=True)
    return json.loads(result.stdout)


def make_job(args, image):
    labels = {
        "app": args.job_name,
        "workload-type": "ai-k8s-efficientnet",
        "yunikorn.apache.org/app-id": args.job_name,
        "yunikorn.apache.org/queue": "root.default",
    }

    annotations = {
        "yunikorn.apache.org/app-id": args.job_name,
        "yunikorn.apache.org/queue": "root.default",
        "yunikorn.apache.org/task-group-name": "trainer",
    }

    resources = {
        "requests": {"cpu": str(args.cpu), "memory": args.memory},
        "limits": {"cpu": str(args.cpu), "memory": args.memory},
    }

    if args.gpu > 0:
        resources["requests"]["nvidia.com/gpu"] = int(args.gpu)
        resources["limits"]["nvidia.com/gpu"] = int(args.gpu)

    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": args.job_name,
            "namespace": args.namespace,
            "labels": labels,
            "annotations": annotations,
        },
        "spec": {
            "backoffLimit": 0,
            "template": {
                "metadata": {"labels": labels, "annotations": annotations},
                "spec": {
                    "schedulerName": args.scheduler_name,
                    "restartPolicy": "Never",
                    "nodeSelector": {"kubernetes.io/hostname": args.worker_node},
                    "containers": [
                        {
                            "name": "trainer",
                            "image": image,
                            "imagePullPolicy": "IfNotPresent",
                            "command": ["python", "-u", "train.py"],
                            "env": [
                                {"name": "BENCHMARK_MODE", "value": "k8s"},
                                {"name": "EPOCHS", "value": str(args.epochs)},
                                {"name": "BATCH_SIZE", "value": str(args.batch_size)},
                                {"name": "SAMPLES", "value": str(args.samples)},
                                {"name": "IMAGE_SIZE", "value": str(args.image_size)},
                                {"name": "NUM_CLASSES", "value": str(args.num_classes)},
                                {"name": "CPU_THREADS", "value": str(args.cpu)},
                                {"name": "PYTHONUNBUFFERED", "value": "1"},
                            ],
                            "resources": resources,
                        }
                    ],
                },
            },
        },
    }


def get_pod(args):
    data = kubectl_json(f"kubectl -n {args.namespace} get pod -l app={args.job_name} -o json")
    items = data.get("items", [])
    return items[0] if items else None


def pod_times(pod):
    status = pod.get("status", {})
    created = parse_k8s_time(pod.get("metadata", {}).get("creationTimestamp"))

    scheduled = None
    for cond in status.get("conditions", []):
        if cond.get("type") == "PodScheduled" and cond.get("status") == "True":
            scheduled = parse_k8s_time(cond.get("lastTransitionTime"))

    started = None
    for cs in status.get("containerStatuses", []) or []:
        running = cs.get("state", {}).get("running", {})
        if running.get("startedAt"):
            started = parse_k8s_time(running.get("startedAt"))

    return {
        "pod_created_time": created,
        "pod_scheduled_time": scheduled,
        "container_started_time": started,
        "phase": status.get("phase"),
    }


def result_from_logs(args, image, submit_ts, submit_iso, completed_ts, pod_name, times, log_text, log_path):
    events = parse_json_events(log_text)
    process_start = find_event(events, "process_start")
    config = find_event(events, "config")
    train_start = find_event(events, "train_start")
    train_done = find_event(events, "train_done")

    return {
        "mode": "k8s",
        "model": config.get("model") if config else MODEL_NAME,
        "image": image,
        "job_name": args.job_name,
        "pod_name": pod_name,
        "worker_node": args.worker_node,
        "cpu": args.cpu,
        "memory": args.memory,
        "gpu": args.gpu,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "samples": args.samples,
        "image_size": args.image_size,
        "tensorflow_version": config.get("tensorflow_version") if config else None,
        "submit_time": submit_ts,
        "submit_time_iso": submit_iso,
        "completed_time": completed_ts,
        "turnaround_seconds": completed_ts - submit_ts,
        "pod_created_time": times.get("pod_created_time"),
        "pod_scheduled_time": times.get("pod_scheduled_time"),
        "container_started_time": times.get("container_started_time"),
        "waiting_time_seconds": times.get("pod_scheduled_time") - submit_ts if times.get("pod_scheduled_time") else None,
        "container_start_latency_seconds": times.get("container_started_time") - submit_ts if times.get("container_started_time") else None,
        "process_start_latency_seconds": process_start["timestamp"] - submit_ts if process_start else None,
        "startup_latency_seconds": train_start["timestamp"] - submit_ts if train_start else None,
        "train_elapsed_seconds": train_done.get("train_elapsed_seconds") if train_done else None,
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
        "log_path": str(log_path),
    }


def write_result(row):
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    ts = int(now())

    json_path = RESULT_DIR / f"ai_k8s_efficientnet_{ts}.json"
    csv_path = RESULT_DIR / f"ai_k8s_efficientnet_{ts}.csv"

    json_path.write_text(json.dumps(row, indent=2))

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)

    print(f"\nSaved JSON: {json_path}")
    print(f"Saved CSV:  {csv_path}")


def print_benchmark_summary(row):
    print("\n========== BENCHMARK SUMMARY ==========")
    for key in [
        "mode",
        "model",
        "image",
        "tensorflow_version",
        "worker_node",
        "turnaround_seconds",
        "waiting_time_seconds",
        "container_start_latency_seconds",
        "process_start_latency_seconds",
        "startup_latency_seconds",
        "train_elapsed_seconds",
        "final_loss",
        "final_accuracy",
        "avg_cpu_percent",
        "peak_cpu_percent",
        "avg_process_rss_mib",
        "peak_process_rss_mib",
        "avg_gpu_util_percent",
        "peak_gpu_util_percent",
        "avg_gpu_mem_mib",
        "peak_gpu_mem_mib",
    ]:
        print(f"{key}: {row.get(key)}")
    print("=======================================\n")


def main():
    p = argparse.ArgumentParser()

    p.add_argument("--registry", default="hpcc:32000")
    p.add_argument("--image-name", default="ai-efficientnet-overhead")
    p.add_argument("--reuse-image-if-exists", action="store_true", default=True)

    p.add_argument("--namespace", default="default")
    p.add_argument("--scheduler-name", default="yunikorn")
    p.add_argument("--job-name", default="ai-efficientnet-k8s")
    p.add_argument("--worker-node", default="worker-2")

    p.add_argument("--cpu", default="8")
    p.add_argument("--memory", default="15Gi")
    p.add_argument("--gpu", type=int, default=1)

    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--samples", type=int, default=32000)
    p.add_argument("--image-size", type=int, default=128)
    p.add_argument("--num-classes", type=int, default=1000)

    p.add_argument("--timeout-seconds", type=int, default=7200)

    args = p.parse_args()

    image = build_image(args)

    job = make_job(args, image)
    yaml_path = BUILD_DIR / "efficientnet-k8s-job.yaml"
    write_text(yaml_path, yaml.safe_dump(job, sort_keys=False))

    run(f"kubectl -n {args.namespace} delete job {args.job_name} --ignore-not-found")
    run(f"kubectl -n {args.namespace} delete pod -l app={args.job_name} --ignore-not-found")

    submit_ts = now()
    submit_iso = utc_now_iso()

    print(f"\n>>> K8S submit time: {submit_iso}")
    run(f"kubectl apply -f {yaml_path}")

    pod_name = None
    times = {}
    deadline = now() + args.timeout_seconds

    while now() < deadline:
        pod = get_pod(args)
        if pod:
            pod_name = pod["metadata"]["name"]
            times = pod_times(pod)
            break
        time.sleep(1)

    if not pod_name:
        raise RuntimeError("Pod was not created before timeout")

    print(f">>> Pod: {pod_name}")

    while now() < deadline:
        pod = get_pod(args)
        if pod:
            times.update(pod_times(pod))

        job_result = run(
            f"kubectl -n {args.namespace} get job {args.job_name} -o json",
            check=False,
            capture=True,
            quiet=True,
        )

        if job_result.returncode == 0:
            data = json.loads(job_result.stdout)
            conditions = data.get("status", {}).get("conditions", [])

            for cond in conditions:
                if cond.get("type") in ("Complete", "Failed") and cond.get("status") == "True":
                    completed_ts = now()

                    logs = run(
                        f"kubectl -n {args.namespace} logs job/{args.job_name}",
                        check=False,
                        capture=True,
                        quiet=True,
                    )

                    log_text = (logs.stdout or "") + (logs.stderr or "")

                    RESULT_DIR.mkdir(parents=True, exist_ok=True)
                    log_path = RESULT_DIR / f"ai_k8s_efficientnet_{int(now())}.log"
                    log_path.write_text(log_text)

                    print(log_text)

                    row = result_from_logs(
                        args=args,
                        image=image,
                        submit_ts=submit_ts,
                        submit_iso=submit_iso,
                        completed_ts=completed_ts,
                        pod_name=pod_name,
                        times=times,
                        log_text=log_text,
                        log_path=log_path,
                    )

                    write_result(row)
                    print_benchmark_summary(row)
                    return

        time.sleep(2)

    raise TimeoutError("K8s job timed out")


if __name__ == "__main__":
    main()

