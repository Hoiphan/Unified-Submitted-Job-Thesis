#!/usr/bin/env python3
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent
BUILD_DIR = ROOT / ".build"

HPC_CONFIG = ROOT / "configs" / "hpc.yaml"
AI_CONFIG = ROOT / "configs" / "ai.yaml"


def run(cmd, check=True):
    print(f"\n>>> {cmd}")
    return subprocess.run(cmd, shell=True, check=check)


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def write_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(content)


def stable_hash(paths, extra=None):
    h = hashlib.sha256()

    for path in paths:
        path = Path(path)

        if path.is_file():
            h.update(str(path.relative_to(ROOT)).encode())
            h.update(path.read_bytes())

        elif path.is_dir():
            for child in sorted(path.rglob("*")):
                if child.is_file():
                    h.update(str(child.relative_to(ROOT)).encode())
                    h.update(child.read_bytes())

    if extra:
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


def docker_build_push(context_dir, image, reuse=True):
    if reuse and registry_has_image(image):
        print(f">>> Image already exists, reuse: {image}")
        return

    run(f"docker build -t {image} {context_dir}")
    run(f"docker push {image}")


def scheduler_name(cfg):
    return cfg.get("scheduler_name") or "yunikorn"


def yunikorn_labels(app_id, workload_type):
    return {
        "app": app_id,
        "workload-type": workload_type,
        "yunikorn.apache.org/app-id": app_id,
        "yunikorn.apache.org/queue": "root.default",
    }


def yunikorn_annotations(app_id, task_group=None):
    annotations = {
        "yunikorn.apache.org/app-id": app_id,
        "yunikorn.apache.org/queue": "root.default",
    }

    if task_group:
        annotations["yunikorn.apache.org/task-group-name"] = task_group

    return annotations


def prepare_hpc_build_context(cfg):
    src_npb = ROOT / "hpc" / "NPB3.4-MPI"

    if not src_npb.exists():
        raise FileNotFoundError(f"Missing folder: {src_npb}")

    kernel = cfg.get("npb_kernel", "EP").upper()
    npb_class = cfg.get("npb_class", "A").upper()

    context = BUILD_DIR / "hpc"

    if context.exists():
        shutil.rmtree(context)

    context.mkdir(parents=True)
    shutil.copytree(src_npb, context / "NPB3.4-MPI")

    dockerfile = f"""FROM python:3.9-slim

RUN apt-get update && apt-get install -y \\
    openmpi-bin \\
    libopenmpi-dev \\
    gfortran \\
    make \\
    openssh-client \\
    openssh-server \\
    ca-certificates \\
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /var/run/sshd
RUN ssh-keygen -A

WORKDIR /opt/npb
COPY NPB3.4-MPI ./NPB3.4-MPI

WORKDIR /opt/npb/NPB3.4-MPI

RUN chmod -R +x sys
RUN cp config/make.def.template config/make.def
RUN make {kernel} CLASS={npb_class}

WORKDIR /opt/npb/NPB3.4-MPI
"""

    write_text(context / "Dockerfile", dockerfile)
    return context


def write_hpc_yaml(cfg, image):
    namespace = cfg.get("namespace", "default")
    kernel = cfg.get("npb_kernel", "EP").lower()
    npb_class = cfg.get("npb_class", "A").upper()

    job_name = f"npb-{kernel}-job"
    binary = f"/opt/npb/NPB3.4-MPI/bin/{kernel}.{npb_class}.x"

    replicas = int(cfg["replicas"])
    cpu_per_worker = int(cfg["cpu_per_worker"])
    total_cores = int(cfg["total_cores"])
    ram_per_worker = cfg["ram_per_worker"]

    labels = yunikorn_labels(job_name, "hpc")
    annotations = yunikorn_annotations(job_name)

    launcher_spec = {
        "restartPolicy": "Never",
        "schedulerName": scheduler_name(cfg),
        "containers": [
            {
                "name": "launcher",
                "image": image,
                "imagePullPolicy": "IfNotPresent",
                "command": ["/bin/bash", "-lc"],
                "args": [
                    f"""
set -e

echo "Preparing launcher SSH files..."
mkdir -p /tmp/ssh
cp /root/.ssh/* /tmp/ssh/ || true
chmod 700 /tmp/ssh
chmod 600 /tmp/ssh/* || true

KEY_FILE="/tmp/ssh/id_rsa"
if [ ! -f "$KEY_FILE" ]; then
  echo "ERROR: missing $KEY_FILE"
  echo "Available SSH files:"
  ls -la /tmp/ssh || true
  exit 1
fi

chmod +x {binary}

SRC_HOSTFILE=/etc/mpi/hostfile
MPI_HOSTS=""

echo "Operator hostfile:"
cat $SRC_HOSTFILE

echo "Building explicit MPI host list..."
while read -r host slots; do
  fqdn="$host.cluster.local"
  echo "Checking $fqdn"

  ip=""
  until [ -n "$ip" ]; do
    ip=$(getent hosts "$fqdn" | awk '{{print $1}}' | head -n1)
    sleep 2
  done

  slot_count=$(echo "$slots" | sed 's/slots=//')
  echo "$fqdn -> $ip slots=$slot_count"

  if [ -z "$MPI_HOSTS" ]; then
    MPI_HOSTS="$ip:$slot_count"
  else
    MPI_HOSTS="$MPI_HOSTS,$ip:$slot_count"
  fi
done < $SRC_HOSTFILE

echo "MPI_HOSTS=$MPI_HOSTS"

echo "Starting MPI..."
mpirun \\
  --allow-run-as-root \\
  --oversubscribe \\
  --host "$MPI_HOSTS" \\
  --map-by slot \\
  --bind-to none \\
  --display-map \\
  --mca plm_rsh_args "-i $KEY_FILE -o IdentitiesOnly=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null" \\
  -np {total_cores} \\
  {binary}
"""
                ],
                "resources": {
                    "requests": {
                        "cpu": "100m",
                        "memory": "128Mi",
                    },
                    "limits": {
                        "cpu": "1",
                        "memory": "1Gi",
                    },
                },
            }
        ],
    }

    worker_spec = {
        "schedulerName": scheduler_name(cfg),
        "containers": [
            {
                "name": "worker",
                "image": image,
                "imagePullPolicy": "IfNotPresent",
                "command": ["/bin/bash", "-lc"],
                "args": [
                    f"""
set -e

echo "Preparing worker SSH files..."
mkdir -p /tmp/ssh
cp /root/.ssh/* /tmp/ssh/ || true
chmod 700 /tmp/ssh

echo "SSH files:"
ls -la /tmp/ssh || true

if [ ! -f /tmp/ssh/id_rsa ]; then
  echo "ERROR: missing /tmp/ssh/id_rsa"
  exit 1
fi

chmod 600 /tmp/ssh/id_rsa

echo "Generating authorized_keys from id_rsa..."
ssh-keygen -y -f /tmp/ssh/id_rsa > /tmp/ssh/authorized_keys
chmod 600 /tmp/ssh/authorized_keys

chmod +x {binary}

mkdir -p /var/run/sshd

echo "Starting sshd..."
exec /usr/sbin/sshd \\
  -o PermitRootLogin=yes \\
  -o PubkeyAuthentication=yes \\
  -o PasswordAuthentication=no \\
  -o ChallengeResponseAuthentication=no \\
  -o StrictModes=no \\
  -o AuthorizedKeysFile=/tmp/ssh/authorized_keys \\
  -D \\
  -e
"""
                ],
                "resources": {
                    "requests": {
                        "cpu": str(cpu_per_worker),
                        "memory": ram_per_worker,
                    },
                    "limits": {
                        "cpu": str(cpu_per_worker),
                        "memory": ram_per_worker,
                    },
                },
            }
        ],
    }

    clean_policy = "Running" if cfg.get("clean_pods_after_finish", False) else "None"

    job = {
        "apiVersion": "kubeflow.org/v2beta1",
        "kind": "MPIJob",
        "metadata": {
            "name": job_name,
            "namespace": namespace,
            "labels": labels,
            "annotations": annotations,
        },
        "spec": {
            "slotsPerWorker": cpu_per_worker,
            "runPolicy": {
                "cleanPodPolicy": clean_policy,
            },
            "mpiReplicaSpecs": {
                "Launcher": {
                    "replicas": 1,
                    "template": {
                        "metadata": {
                            "labels": {
                                **labels,
                                "mpi-role": "launcher",
                            },
                            "annotations": yunikorn_annotations(job_name, "launcher"),
                        },
                        "spec": launcher_spec,
                    },
                },
                "Worker": {
                    "replicas": replicas,
                    "template": {
                        "metadata": {
                            "labels": {
                                **labels,
                                "mpi-role": "worker",
                            },
                            "annotations": yunikorn_annotations(job_name, "worker"),
                        },
                        "spec": worker_spec,
                    },
                },
            },
        },
    }

    out = BUILD_DIR / "hpc-job.yaml"
    write_text(out, yaml.safe_dump(job, sort_keys=False))
    return out, job_name, namespace


def deploy_hpc():
    cfg = load_yaml(HPC_CONFIG)

    tag = stable_hash(
        [ROOT / "hpc" / "NPB3.4-MPI"],
        {
            "npb_kernel": cfg.get("npb_kernel"),
            "npb_class": cfg.get("npb_class"),
            "cpu_per_worker": cfg.get("cpu_per_worker"),
            "replicas": cfg.get("replicas"),
            "total_cores": cfg.get("total_cores"),
        },
    )

    image = f"{cfg['registry']}/{cfg['image_name']}:{tag}"

    context = prepare_hpc_build_context(cfg)

    docker_build_push(
        context,
        image,
        reuse=bool(cfg.get("reuse_image_if_exists", True)),
    )

    yaml_path, job_name, namespace = write_hpc_yaml(cfg, image)

    run(f"kubectl -n {namespace} delete mpijob {job_name} --ignore-not-found")
    run(f"kubectl -n {namespace} delete pod -l app={job_name} --ignore-not-found")
    run(f"kubectl apply -f {yaml_path}")

    print("\nHPC job submitted.")
    print(f"Image: {image}")
    print(f"Check pods: kubectl -n {namespace} get pods -o wide | grep {job_name}")
    print(
        f"Logs: kubectl -n {namespace} logs -f "
        f"$(kubectl -n {namespace} get pods -o name | grep {job_name} | grep launcher)"
    )


def prepare_ai_build_context(cfg):
    src_train = ROOT / "ai" / "train.py"
    src_req = ROOT / "ai" / "requirements.txt"

    if not src_train.exists():
        raise FileNotFoundError(f"Missing file: {src_train}")

    if not src_req.exists():
        raise FileNotFoundError(f"Missing file: {src_req}")

    context = BUILD_DIR / "ai"

    if context.exists():
        shutil.rmtree(context)

    context.mkdir(parents=True)

    shutil.copy2(src_train, context / "train.py")
    shutil.copy2(src_req, context / "requirements.txt")

    dockerfile = """FROM tensorflow/tensorflow:2.15.0-gpu

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --ignore-installed -r requirements.txt

COPY train.py .

ENV PYTHONUNBUFFERED=1

CMD ["python", "-u", "train.py"]
"""

    write_text(context / "Dockerfile", dockerfile)
    return context


def write_ai_yaml(cfg, image):
    namespace = cfg.get("namespace", "default")
    job_name = "ai-resnet50-tfjob"

    chief_replicas = int(cfg.get("chief_replicas", 1))
    worker_replicas = int(cfg.get("worker_replicas", 2))
    gpu = int(cfg.get("gpu", 0))

    labels = yunikorn_labels(job_name, "ai")

    resources = {
        "requests": {
            "cpu": str(cfg.get("cpu", "8")),
            "memory": cfg.get("ram", "15Gi"),
        },
        "limits": {
            "cpu": str(cfg.get("cpu", "8")),
            "memory": cfg.get("ram", "15Gi"),
        },
    }

    if gpu > 0:
        resources["requests"]["nvidia.com/gpu"] = gpu
        resources["limits"]["nvidia.com/gpu"] = gpu

    env = [
        {"name": "EPOCHS", "value": str(cfg.get("epochs", 10))},
        {"name": "BATCH_SIZE", "value": str(cfg.get("batch_size", 96))},
        {"name": "SAMPLES", "value": str(cfg.get("samples", 30000))},
        {"name": "NUM_CLASSES", "value": str(cfg.get("num_classes", 1000))},
        {"name": "IMAGE_SIZE", "value": str(cfg.get("image_size", 96))},
        {"name": "PYTHONUNBUFFERED", "value": "1"},
    ]




    def replica_spec(role, replicas):
        return {
            "replicas": replicas,
            "restartPolicy": "Never",
            "template": {
                "metadata": {
                    "labels": {
                        **labels,
                        "tf-role": role.lower(),
                    },
                    "annotations": yunikorn_annotations(job_name, role.lower()),
                },
                "spec": {
                    "schedulerName": scheduler_name(cfg),
                    "restartPolicy": "Never",
                    "containers": [
                        {
                            "name": "tensorflow",
                            "image": image,
                            "imagePullPolicy": "IfNotPresent",
                            "command": ["python", "-u", "train.py"],
                            "env": env,
                            "resources": resources,
                        }
                    ],
                },
            },
        }

    job = {
        "apiVersion": "kubeflow.org/v1",
        "kind": "TFJob",
        "metadata": {
            "name": job_name,
            "namespace": namespace,
            "labels": labels,
            "annotations": yunikorn_annotations(job_name),
        },
        "spec": {
            "tfReplicaSpecs": {
                "Chief": replica_spec("chief", chief_replicas),
                "Worker": replica_spec("worker", worker_replicas),
            },
        },
    }

    out = BUILD_DIR / "ai-tfjob.yaml"
    write_text(out, yaml.safe_dump(job, sort_keys=False))
    return out, job_name, namespace


def deploy_ai():
    cfg = load_yaml(AI_CONFIG)

    tag = stable_hash(
        [ROOT / "ai" / "train.py", ROOT / "ai" / "requirements.txt"],
        {
            "cpu": cfg.get("cpu"),
            "ram": cfg.get("ram"),
            "gpu": cfg.get("gpu"),
            "epochs": cfg.get("epochs"),
            "batch_size": cfg.get("batch_size"),
            "samples": cfg.get("samples"),
            "chief_replicas": cfg.get("chief_replicas"),
            "worker_replicas": cfg.get("worker_replicas"),
        },
    )

    image = f"{cfg['registry']}/{cfg['image_name']}:{tag}"

    context = prepare_ai_build_context(cfg)

    docker_build_push(
        context,
        image,
        reuse=bool(cfg.get("reuse_image_if_exists", True)),
    )

    yaml_path, job_name, namespace = write_ai_yaml(cfg, image)

    run(f"kubectl -n {namespace} delete tfjob {job_name} --ignore-not-found", check=False)
    run(f"kubectl -n {namespace} delete job ai-train-job --ignore-not-found", check=False)
    run(f"kubectl -n {namespace} delete pod -l app={job_name} --ignore-not-found", check=False)
    run(f"kubectl -n {namespace} delete pod -l app=ai-train-job --ignore-not-found", check=False)
    run(f"kubectl apply -f {yaml_path}")

    print("\nAI TFJob submitted.")
    print(f"Image: {image}")
    print(f"Check pods: kubectl -n {namespace} get pods -o wide | grep {job_name}")
    print(
        f"Logs: kubectl -n {namespace} logs -f "
        f"-l app={job_name} --all-containers=true"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Deploy HPC MPIJob or AI TFJob to Kubernetes."
    )

    mode = parser.add_mutually_exclusive_group(required=True)

    mode.add_argument(
        "-hpc",
        "--hpc",
        action="store_true",
        help="Build and deploy HPC NPB MPIJob",
    )

    mode.add_argument(
        "-ai",
        "--ai",
        action="store_true",
        help="Build and deploy AI ResNet50 TFJob",
    )

    args = parser.parse_args()

    BUILD_DIR.mkdir(exist_ok=True)

    if args.hpc:
        deploy_hpc()

    elif args.ai:
        deploy_ai()


if __name__ == "__main__":
    main()


