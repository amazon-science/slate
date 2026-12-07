#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
# SageMaker container entrypoint: unpack the code, install the pinned dependencies, run one pair's arms.
# Output goes to /opt/ml/checkpoints, which SageMaker syncs to the job's S3 checkpoint location.
set -euo pipefail
PAIR="${PAIR:?PAIR not set}"
ITEMS="${ITEMS:-items.jsonl}"
cd /opt/ml/input/data/code
tar xzf src.tar.gz
pip install --no-cache-dir -q -r requirements.txt
pip install --no-cache-dir -q "flash-linear-attention==0.5.2" || echo "flash-linear-attention not installed; using the torch fallback"
export HF_HOME=/opt/ml/input/hf_cache HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$HF_HOME" /opt/ml/checkpoints
python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__, flush=True)"
python run.py --arms "arms/${PAIR}.json" --items "$ITEMS" --out /opt/ml/checkpoints
