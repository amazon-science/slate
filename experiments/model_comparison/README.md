# Decision models vs backbone LLMs on SLATE (Table 3 of the paper)

Teacher-forced API selection on SLATE. For each substep the model sees the task, the reference history
(earlier tools and their recorded outputs) and **52 candidate tools**: the reference tool, a
`no_tool_needed` option and the 50 library tools most similar to the query and step (Cohere Embed v4).
It chooses one. The choices are scored with the SLATE harness (`src/slate/benchmark.py`):

- **Task success:** the share of tasks where every required outcome is reached, in practice every tool step.
- **Step-wise accuracy:** the share of substeps whose choice is right.

Each is reported as mean ± std over **three option orders** (the same 52 candidates, listed in three fixed
orders). Six pairs, each a decision model and the backbone LLM it was trained from, give the twelve rows.

```
experiments/model_comparison/
  options/options_k52.json   the 52 candidates of every substep, order #0 (fixed input)
  make_items.py              builds the 3 x 1,082 decision items; orders #1 and #2 are seeded shuffles of #0
  arms/<pair>.json           the two models of each pair: repository, pinned revision, readout kind
  run.py                     run the arms of one pair on the items (GPU)
  launch_sagemaker.py        submit a pair's run to SageMaker in your own AWS account (optional)
  fetch_results.py           download a finished job's outputs
  config.py, .env.example    settings for the AWS route: copy .env.example to .env and edit
  sm_entry.sh                the training job's entrypoint
  requirements-aws.txt       boto3, for the AWS route only
  score.py                   task success and step-wise accuracy, mean ± std over orders
  expected/summary.json      the numbers Table 3 reports, to check a rerun against
  requirements.txt           pinned dependencies
```

## How the candidate lists were made

`options/options_k52.json` is the exact input to every run, so nothing needs rebuilding. For each
substep it holds 52 tools: the reference tool, a `no_tool_needed` option and the 50 other library tools
most similar to the query and step text (cosine similarity of Cohere Embed v4 embeddings of
`name: description` and `"{task query} {substep text}"`). For a substep that needs no tool, the 51 most
similar tools plus `no_tool_needed`. The list is shuffled once, with a seed derived from the task and
substep ids, to give option order #0; orders #1 and #2 are further fixed shuffles (`make_items.py`).

## Run: two routes

Both routes use the same code, items and scorer, and give the same numbers. Hardware: **one GPU with
48 GB (an L40S) runs every pair**. The 12B pair needs that much; the other five pairs also fit a 24 GB GPU.

### 1. On your own machine

From the repository root:

```bash
pip install -e . && pip install -r experiments/model_comparison/requirements.txt

python experiments/model_comparison/make_items.py --out items.jsonl          # 3,246 items

# one pair at a time (arms/<pair>.json: smollm3-3b qwen3-4b gemma4-e4b llama31-8b qwen35-9b gemma4-12b)
python experiments/model_comparison/run.py --arms experiments/model_comparison/arms/qwen3-4b.json --items items.jsonl --out out

python experiments/model_comparison/score.py out --check experiments/model_comparison/expected/summary.json
```

### 2. On AWS (SageMaker, in your own account)

`launch_sagemaker.py` submits a SageMaker training job (used only for inference) in **your** account. The
repository contains no account, role, bucket or profile; everything comes from your own configuration.

**Once, in your account:**
1. A private S3 bucket (keep S3 Block Public Access on).
2. A SageMaker execution role that SageMaker can assume, with: `s3:GetObject`, `s3:PutObject` and
   `s3:ListBucket` on that bucket; the AWS-managed `AmazonEC2ContainerRegistryReadOnly` (to pull the
   PyTorch image); and CloudWatch Logs write (`logs:CreateLogGroup`, `logs:CreateLogStream`, `logs:PutLogEvents`).
3. Service quota for the instance type, under *SageMaker > Training job usage* (for example
   `ml.g6e.xlarge for training job usage`). The default is often 0 for GPU types, so request it first.
4. Credentials that can call `sts:GetCallerIdentity`, `s3:PutObject` on the bucket, and
   `sagemaker:CreateTrainingJob`, `sagemaker:DescribeTrainingJob` and `iam:PassRole` on the role.

**Each run:**

```bash
pip install -r experiments/model_comparison/requirements-aws.txt          # boto3
cd experiments/model_comparison
cp .env.example .env                                           # then edit .env (git-ignored)

python launch_sagemaker.py qwen3-4b --smoke 20                 # cheap check: 20 items
python launch_sagemaker.py qwen3-4b                            # the full run, 3,246 items
python fetch_results.py <job-name printed above> --out out     # when the job is Completed
python score.py out --check expected/summary.json
```

Settings are read from `.env`, overridden by environment variables, overridden by command-line flags
(`--region --profile --role-arn --bucket --prefix --instance`). `--dry-run` prints the job without
calling AWS. The launcher refuses to run while the role or bucket is still a placeholder, and when your
credentials belong to a different account than the role.

| Variable | Meaning |
|---|---|
| `AWS_PROFILE`, `AWS_REGION` | your credentials and region (profile empty = default credential chain) |
| `SLATE_SAGEMAKER_ROLE_ARN` | the execution role from step 2 |
| `SLATE_S3_BUCKET`, `SLATE_S3_PREFIX` | where code goes in and outputs come out |
| `SLATE_INSTANCE_TYPE`, `SLATE_VOLUME_GB`, `SLATE_MAX_HOURS` | compute (default `ml.g6e.xlarge`, 150 GB, 6 h) |
| `HF_TOKEN` | Hugging Face token for gated models; use a read-only token, because job environment variables are visible to anyone who can describe the job |
| `SLATE_IMAGE_URI` | optional: a different training image (the default is the AWS PyTorch image for your region) |

Cost: a pair runs on one GPU instance for roughly an hour to a few hours. Check the current SageMaker
price for your instance type, and stop jobs you no longer need
(`aws sagemaker stop-training-job --training-job-name <job>`).

### What a run writes

`run.py` writes one line per item to `out/<pair>.<arm>.jsonl` (`decision` = decision model, `backbone` =
backbone LLM) and resumes if interrupted. `score.py` prints the table and, with `--check`, compares each
arm's per-order numbers with `expected/summary.json`. Models are downloaded from Hugging Face at the
pinned revisions in `arms/`. Gated repositories need you to accept their license and set `HF_TOKEN`.

How the models are read out (`run.py`):

| Arm | Readout |
|---|---|
| Backbone LLM (`backbone`) | the first-token logits over the 52 option labels, thinking off |
| Strands-Decider | the model's own engine (`strands-decider`) |
| Jevify | the model's own readout (`jevify`), which scores two option permutations |
| AgentDecision-4B, OpenJev-Flash-9B | label logits with each model's own prompt |

The prompt for every arm shows the same state, step, instruction and options in the same order.

## Check

- `make_items.py` is deterministic: the 3,246 items are the exact inputs of the paper run (a test pins their hash).
- `score.py` on the original run outputs reproduces `expected/summary.json` exactly (12 arms, 0 differences).
- A rerun is close but not bit-identical. We reran Qwen3-4B and its decision model, AgentDecision-4B, on a
  fresh SageMaker job: 98.8% (decision model) and 98.3% (backbone) of the 3,246 choices were identical to
  the original run, task success matched to within one task in any order, and step-wise accuracy to within
  0.7 points. Differences come from GPU kernels and library versions in bf16, and not only from near-ties.
  `score.py --check` therefore passes when every per-order difference is within 2 points of task success
  and 1.5 points of step-wise accuracy (change with `--tol-task` and `--tol-step`).
