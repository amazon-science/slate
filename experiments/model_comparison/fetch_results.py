# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Download a finished SageMaker job's outputs, ready for score.py.

    python fetch_results.py <job-name> [<job-name> ...] --out out
    python score.py out --check expected/summary.json

Settings come from `.env` / the environment, as for launch_sagemaker.py. The status of each job is
printed first; unfinished jobs are skipped unless --partial is given.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--partial", action="store_true", help="also download from jobs that are still running or failed")
    ap.add_argument("--env-file", type=Path, default=None)
    ap.add_argument("--region", default=None)
    ap.add_argument("--profile", default=None)
    a = ap.parse_args()
    env = config.load_env(a.env_file)
    env.update({k: v for k, v in {"AWS_REGION": a.region, "AWS_PROFILE": a.profile}.items() if v})
    cfg = config.from_env(env, need_role=False)  # fetching needs the bucket and prefix only

    import boto3

    session = boto3.Session(profile_name=cfg.profile, region_name=cfg.region)
    sm, s3 = session.client("sagemaker"), session.client("s3")
    a.out.mkdir(parents=True, exist_ok=True)
    for job in a.jobs:
        status = sm.describe_training_job(TrainingJobName=job)["TrainingJobStatus"]
        print(f"{job}: {status}")
        if status != "Completed" and not a.partial:
            print("  skipped (use --partial to download anyway)")
            continue
        prefix = f"{cfg.prefix}/raw/{job}/"
        n = 0
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=cfg.bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                name = obj["Key"][len(prefix):]
                if name.endswith((".jsonl", ".json")) and "/" not in name:
                    s3.download_file(cfg.bucket, obj["Key"], str(a.out / name))
                    n += 1
        print(f"  downloaded {n} files to {a.out}")


if __name__ == "__main__":
    main()
