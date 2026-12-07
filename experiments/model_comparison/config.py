# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Settings for the AWS route: `.env` file, then environment variables, then command-line flags.

No account-specific default exists anywhere in this repository; everything comes from the user's own
configuration. Only the standard library is used here.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROLE_RE = re.compile(r"^arn:aws[a-z-]*:iam::(\d{12}):role/[\w+=,.@/-]+$")
BUCKET_RE = re.compile(r"^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$")


def load_env(path: Path | None = None) -> dict[str, str]:
    """Values from `path` (default `.env` next to this file or in the working directory), overridden by os.environ."""
    values: dict[str, str] = {}
    for p in ([path] if path else [HERE / ".env", Path.cwd() / ".env"]):
        if p and p.is_file():
            for line in p.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    values[k.strip()] = v.split(" #")[0].strip().strip("'\"")
    values.update({k: v for k, v in os.environ.items() if k.startswith(("AWS_", "SLATE_", "HF_"))})
    return {k: v for k, v in values.items() if v != ""}


@dataclass
class AwsConfig:
    profile: str | None
    region: str
    role_arn: str
    bucket: str
    prefix: str
    instance: str
    volume_gb: int
    max_hours: int
    hf_token: str | None
    image_uri: str | None

    @property
    def role_account(self) -> str:
        m = ROLE_RE.match(self.role_arn)
        return m.group(1) if m else ""


def from_env(env: dict[str, str], need_role: bool = True) -> AwsConfig:
    """Build and validate the configuration from `env` (the .env file, the environment and any flags merged)."""
    get = env.get
    region = get("AWS_REGION") or get("AWS_DEFAULT_REGION") or "us-east-1"
    role, bucket = get("SLATE_SAGEMAKER_ROLE_ARN", ""), get("SLATE_S3_BUCKET")
    if need_role and (not role or "<" in role or not ROLE_RE.match(role)):
        raise SystemExit("SLATE_SAGEMAKER_ROLE_ARN is missing or still a placeholder. Set it in .env "
                         "(arn:aws:iam::<account id>:role/<role name>); see README.")
    if not bucket or "<" in bucket or not BUCKET_RE.match(bucket):
        raise SystemExit("SLATE_S3_BUCKET is missing or still a placeholder. Set it in .env to a private bucket "
                         "in your account; see README.")
    return AwsConfig(
        profile=get("AWS_PROFILE"), region=region, role_arn=role or "", bucket=bucket,
        prefix=(get("SLATE_S3_PREFIX", "slate-model-comparison") or "slate-model-comparison").strip("/"),
        instance=get("SLATE_INSTANCE_TYPE", "ml.g6e.xlarge"), volume_gb=int(get("SLATE_VOLUME_GB", 150)),
        max_hours=int(get("SLATE_MAX_HOURS", 6)), hf_token=get("HF_TOKEN"), image_uri=get("SLATE_IMAGE_URI"),
    )
