# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Submit one pair's run to SageMaker, in YOUR AWS account (a training job used only for inference).

    pip install boto3
    cp .env.example .env     # fill in your role ARN, bucket and region
    python launch_sagemaker.py qwen3-4b [--smoke 20] [--dry-run]

The code, items and arm configuration are uploaded to your bucket, the job runs `run.py` on one GPU and
syncs its outputs to s3://<bucket>/<prefix>/raw/<job>/. Fetch them with `fetch_results.py`.
Nothing here refers to any particular account: all settings come from `.env`, the environment or flags.
"""

from __future__ import annotations

import argparse
import io
import json
import tarfile
import time
from pathlib import Path

import config

HERE = config.HERE
PAIRS = sorted(p.stem for p in (HERE / "arms").glob("*.json"))
IMAGE_TAG = "pytorch-training:2.10.0-gpu-py313-cu130-ubuntu22.04-sagemaker"
DLC_ACCOUNT = "763104351884"  # AWS's public Deep Learning Containers registry (commercial regions)


def build_items(smoke: int | None) -> bytes:
    import make_items

    its = make_items.items()
    if smoke:
        step = max(len(its) // smoke, 1)
        its = its[::step][:smoke]
    return "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in its).encode()


def tarball(pair: str, items: bytes) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in ("run.py", "requirements.txt"):
            tar.add(HERE / name, name)
        tar.add(HERE / "arms" / f"{pair}.json", f"arms/{pair}.json")
        info = tarfile.TarInfo("items.jsonl")
        info.size = len(items)
        info.mtime = int(time.time())
        tar.addfile(info, io.BytesIO(items))
    return buf.getvalue()


def job_spec(cfg: config.AwsConfig, pair: str, name: str) -> dict:
    code = f"{cfg.prefix}/code/{name}"
    image = cfg.image_uri or f"{DLC_ACCOUNT}.dkr.ecr.{cfg.region}.amazonaws.com/{IMAGE_TAG}"
    env = {"PAIR": pair, "ITEMS": "items.jsonl"}
    if cfg.hf_token:
        env["HF_TOKEN"] = cfg.hf_token
    return {
        "TrainingJobName": name,
        "RoleArn": cfg.role_arn,
        "AlgorithmSpecification": {"TrainingImage": image, "TrainingInputMode": "File",
                                   "ContainerEntrypoint": ["bash", "/opt/ml/input/data/code/sm_entry.sh"]},
        "InputDataConfig": [{"ChannelName": "code", "DataSource": {"S3DataSource": {
            "S3DataType": "S3Prefix", "S3DataDistributionType": "FullyReplicated",
            "S3Uri": f"s3://{cfg.bucket}/{code}/"}}}],
        "OutputDataConfig": {"S3OutputPath": f"s3://{cfg.bucket}/{cfg.prefix}/output"},
        "CheckpointConfig": {"S3Uri": f"s3://{cfg.bucket}/{cfg.prefix}/raw/{name}", "LocalPath": "/opt/ml/checkpoints"},
        "ResourceConfig": {"InstanceType": cfg.instance, "InstanceCount": 1, "VolumeSizeInGB": cfg.volume_gb},
        "StoppingCondition": {"MaxRuntimeInSeconds": cfg.max_hours * 3600},
        "Environment": env,
        "Tags": [{"Key": "project", "Value": "slate-model-comparison"}],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pair", choices=PAIRS)
    ap.add_argument("--smoke", type=int, default=0, help="run only N evenly spaced items (a quick, cheap check)")
    ap.add_argument("--dry-run", action="store_true", help="validate the settings and print the job, call nothing")
    ap.add_argument("--env-file", type=Path, default=None)
    for flag in ("region", "profile", "role_arn", "bucket", "prefix", "instance"):
        ap.add_argument(f"--{flag.replace('_', '-')}", dest=flag, default=None)
    a = ap.parse_args()
    env = config.load_env(a.env_file)
    flags = {"AWS_REGION": a.region, "AWS_PROFILE": a.profile, "SLATE_SAGEMAKER_ROLE_ARN": a.role_arn,
             "SLATE_S3_BUCKET": a.bucket, "SLATE_S3_PREFIX": a.prefix, "SLATE_INSTANCE_TYPE": a.instance}
    env.update({k: v for k, v in flags.items() if v})
    cfg = config.from_env(env)

    name = f"slate-model-comparison-{a.pair}{'-smoke' if a.smoke else ''}-{time.strftime('%m%d-%H%M%S')}"[:63]
    spec = job_spec(cfg, a.pair, name)
    shown = {**spec, "Environment": {k: ("***" if k == "HF_TOKEN" else v) for k, v in spec["Environment"].items()}}
    if a.dry_run:
        print(json.dumps(shown, indent=1))
        return

    import boto3

    session = boto3.Session(profile_name=cfg.profile, region_name=cfg.region)
    who = session.client("sts").get_caller_identity()
    if who["Account"] != cfg.role_account:
        raise SystemExit(f"your credentials are for account {who['Account']} but the role is in {cfg.role_account}")
    s3 = session.client("s3")
    s3.put_object(Bucket=cfg.bucket, Key=f"{cfg.prefix}/code/{name}/src.tar.gz", Body=tarball(a.pair, build_items(a.smoke)))
    s3.upload_file(str(HERE / "sm_entry.sh"), cfg.bucket, f"{cfg.prefix}/code/{name}/sm_entry.sh")
    session.client("sagemaker").create_training_job(**spec)
    print(f"submitted {name} in {cfg.region} on {cfg.instance}")
    print(f"outputs: s3://{cfg.bucket}/{cfg.prefix}/raw/{name}/")
    print(f"fetch:   python fetch_results.py {name} --out out")


if __name__ == "__main__":
    main()
