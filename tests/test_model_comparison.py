# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Offline tests for experiments/model_comparison: items, configuration, launcher spec, scoring, anonymity.

Nothing here needs a GPU, network access or AWS credentials.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "experiments" / "model_comparison").is_dir())
DIR = ROOT / "experiments" / "model_comparison"


def load(name: str, folder: Path = DIR):
    """Import a script of the experiment folder by path (the folder is not a package)."""
    sys.path.insert(0, str(folder))
    try:
        spec = importlib.util.spec_from_file_location(f"mc_{name}", folder / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"mc_{name}"] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.remove(str(folder))
        sys.modules.pop("config", None)


@pytest.fixture(scope="module")
def make_items():
    return load("make_items")


@pytest.fixture(scope="module")
def items(make_items):
    return make_items.items()


# ----------------------------------------------------------------------------- items


ITEMS_SHA256 = "f910ea1c3488190b5528e8d52d182df4296a878ebff863318f72ba234b5403bb"


def test_items_match_the_ones_used_for_the_paper(items):
    """Every prompt the models saw is reproduced exactly, so the released data gives the paper's inputs."""
    import hashlib

    blob = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items).encode()
    assert hashlib.sha256(blob).hexdigest() == ITEMS_SHA256


def test_item_count_ids_and_orders(items):
    assert len(items) == 3 * 1082
    assert len({x["id"] for x in items}) == len(items)
    for k in (0, 1, 2):
        assert sum(x["id"].endswith(f"#{k}") for x in items) == 1082


def test_every_item_has_52_options_with_reference_and_no_tool(items):
    for x in items:
        assert len(x["options"]) == len(set(x["options"])) == 52 == len(x["descriptions"])
        assert x["gold"] in x["options"]
        assert "no_tool_needed" in x["options"]


def test_orders_are_permutations_of_order_zero(items):
    by = {x["id"]: x for x in items}
    differing = 0
    for key in [i.rsplit("#", 1)[0] for i in by if i.endswith("#0")]:
        base = by[f"{key}#0"]["options"]
        for k in (1, 2):
            other = by[f"{key}#{k}"]["options"]
            assert sorted(other) == sorted(base)
            differing += other != base
    assert differing > 2 * 1082 * 0.99  # a reshuffle almost never reproduces the same order


def test_order_zero_is_the_saved_options_file(items):
    saved = json.loads((DIR / "options" / "options_k52.json").read_text())
    for x in items:
        if x["id"].endswith("#0"):
            assert x["options"] == saved[x["query_id"]][x["step"]]["options"]


def test_items_are_deterministic(make_items, items):
    assert make_items.items()[::97] == items[::97]
    assert make_items.ordered(["a", "b", "c", "d", "e"], "1", "1.1", 1) == make_items.ordered(["a", "b", "c", "d", "e"], "1", "1.1", 1)


# ----------------------------------------------------------------------------- configuration


@pytest.fixture
def config():
    return load("config")


GOOD = {"SLATE_SAGEMAKER_ROLE_ARN": "arn:aws:iam::123456789012:role/MyRole", "SLATE_S3_BUCKET": "my-private-bucket"}


def test_placeholders_are_rejected(config):
    template = config.load_env(DIR / ".env.example")
    with pytest.raises(SystemExit, match="ROLE_ARN"):
        config.from_env(template)
    with pytest.raises(SystemExit, match="BUCKET"):
        config.from_env({**GOOD, "SLATE_S3_BUCKET": "<your-private-bucket>"})
    with pytest.raises(SystemExit):
        config.from_env({})


def test_valid_settings_and_defaults(config):
    cfg = config.from_env(GOOD)
    assert cfg.role_account == "123456789012"
    assert (cfg.region, cfg.instance, cfg.volume_gb, cfg.max_hours) == ("us-east-1", "ml.g6e.xlarge", 150, 6)
    assert cfg.profile is None and cfg.hf_token is None and cfg.image_uri is None


def test_env_file_parsing_and_precedence(config, tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("# comment\nAWS_REGION=eu-west-1  # inline\nSLATE_S3_BUCKET='file-bucket'\nHF_TOKEN=\n")
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.setenv("SLATE_S3_BUCKET", "env-bucket")
    env = config.load_env(f)
    assert env["AWS_REGION"] == "eu-west-1"
    assert env["SLATE_S3_BUCKET"] == "env-bucket"  # real environment beats the file
    assert "HF_TOKEN" not in env  # empty values are unset


def test_example_env_has_no_real_values(config):
    env = config.load_env(DIR / ".env.example")
    assert "<" in env["SLATE_SAGEMAKER_ROLE_ARN"] and "<" in env["SLATE_S3_BUCKET"]


# ----------------------------------------------------------------------------- launcher


@pytest.fixture
def launcher():
    return load("launch_sagemaker")


def test_job_spec(launcher, config):
    cfg = config.from_env({**GOOD, "AWS_REGION": "eu-west-1", "HF_TOKEN": "hf_x", "SLATE_S3_PREFIX": "/p/"})
    spec = launcher.job_spec(cfg, "qwen3-4b", "job-1")
    assert spec["RoleArn"] == GOOD["SLATE_SAGEMAKER_ROLE_ARN"]
    assert spec["AlgorithmSpecification"]["TrainingImage"].startswith("763104351884.dkr.ecr.eu-west-1.amazonaws.com/")
    assert spec["CheckpointConfig"]["S3Uri"] == "s3://my-private-bucket/p/raw/job-1"
    assert spec["Environment"] == {"PAIR": "qwen3-4b", "ITEMS": "items.jsonl", "HF_TOKEN": "hf_x"}
    assert spec["StoppingCondition"]["MaxRuntimeInSeconds"] == 6 * 3600
    custom = config.from_env({**GOOD, "SLATE_IMAGE_URI": "example.com/img:1"})
    assert launcher.job_spec(custom, "qwen3-4b", "j")["AlgorithmSpecification"]["TrainingImage"] == "example.com/img:1"


def test_dry_run_masks_token_and_calls_nothing(launcher, tmp_path, monkeypatch, capsys):
    env = tmp_path / "env"
    env.write_text("SLATE_SAGEMAKER_ROLE_ARN=arn:aws:iam::123456789012:role/R\nSLATE_S3_BUCKET=b-ucket\nHF_TOKEN=hf_secret\n")
    monkeypatch.setattr(sys, "argv", ["x", "gemma4-12b", "--dry-run", "--env-file", str(env), "--region", "eu-west-1"])
    launcher.main()
    out = capsys.readouterr().out
    assert "hf_secret" not in out and '"HF_TOKEN": "***"' in out
    assert json.loads(out)["TrainingJobName"].startswith("slate-model-comparison-gemma4-12b-")


def test_smoke_subset_spans_all_orders(launcher, monkeypatch):
    monkeypatch.syspath_prepend(str(DIR))  # the launcher imports make_items when run as a script from this folder
    its = [json.loads(line) for line in launcher.build_items(20).decode().splitlines()]
    assert len(its) == 20
    assert {x["id"].rsplit("#", 1)[1] for x in its} == {"0", "1", "2"}


def test_tarball_contents(launcher):
    import io
    import tarfile

    with tarfile.open(fileobj=io.BytesIO(launcher.tarball("qwen3-4b", b'{"id": "1"}\n'))) as tar:
        names = sorted(tar.getnames())
    assert names == ["arms/qwen3-4b.json", "items.jsonl", "requirements.txt", "run.py"]


# ----------------------------------------------------------------------------- arms, scoring


def test_arms_are_pinned_and_paired():
    kinds = {"strands", "jevify", "agentdecision", "openjev", "backbone"}
    files = sorted((DIR / "arms").glob("*.json"))
    assert len(files) == 6
    for f in files:
        arms = json.loads(f.read_text())["arms"]
        assert [a["name"] for a in arms] == [f"{f.stem}.decision", f"{f.stem}.backbone"]
        assert arms[1]["kind"] == "backbone" and arms[0]["kind"] in kinds - {"backbone"}
        for a in arms:
            assert re.fullmatch(r"[0-9a-f]{40}", a["revision"]), a["name"]


def test_expected_summary_covers_twelve_arms():
    exp = json.loads((DIR / "expected" / "summary.json").read_text())["summary"]
    assert len(exp) == 12
    for v in exp.values():
        assert len(v["task_success"]) == len(v["step_accuracy"]) == 3


def test_scoring_oracle_and_all_no_tool(items):
    score = load("score")
    from slate.benchmark import build_task_specs

    specs = {s.query_id: s for s in build_task_specs(json.loads((ROOT / "data/slate/slate_dataset.json").read_text()))}
    oracle = score.score_arm(specs, [{"id": x["id"], "pred": x["gold"]} for x in items])
    assert oracle == {"task_success": [1.0] * 3, "step_accuracy": [1.0] * 3}
    none = score.score_arm(specs, [{"id": x["id"], "pred": "no_tool_needed"} for x in items])
    assert none["task_success"] == [0.0] * 3 and max(none["step_accuracy"]) < 0.05
    with pytest.raises(AssertionError):
        score.score_arm(specs, [{"id": x["id"], "pred": x["gold"]} for x in items if x["id"].endswith("#0")])


def test_check_tolerances():
    score = load("score")
    exp = json.loads((DIR / "expected" / "summary.json").read_text())["summary"]
    assert all(d == 0 for ds in score.deviations(exp, exp).values() for d in ds.values())
    arm = "qwen3-4b.decision"
    shifted = {arm: {"task_success": [x + 0.01 for x in exp[arm]["task_success"]],
                     "step_accuracy": [x - 0.02 for x in exp[arm]["step_accuracy"]]}}
    dev = score.deviations(shifted, exp)[arm]
    assert dev["task_success"] == pytest.approx(0.01) and dev["step_accuracy"] == pytest.approx(0.02)


def test_backbone_prompt_lists_every_option(items):
    run = load("run")
    x = items[0]
    text = run.backbone_user(x)
    for label, name in zip(run.LETTERS52, x["options"]):
        assert f"{label}. {name} --" in text
    assert text.endswith(run.LOGIT_TAIL)


# ----------------------------------------------------------------------------- the folder as shipped


def test_every_script_imports_with_the_harness_alone():
    """A script that needs a module or package the release does not ship fails here, not for a user."""
    for f in sorted(DIR.rglob("*.py")):
        if "__pycache__" not in f.parts:
            load(f.stem, f.parent)


def test_readme_lists_only_files_that_exist():
    readme = (DIR / "README.md").read_text()
    block = readme.split("```")[1]
    listed = [line.split()[0] for line in block.splitlines()[1:] if line.startswith("  ") and line.split()]
    for entry in listed:
        for part in entry.replace(",", " ").split():
            if "<" in part or part.startswith("("):
                continue
            assert (DIR / part).exists() or any(DIR.glob(part)), f"README lists {part}, which is not in the folder"


# ----------------------------------------------------------------------------- data-use notice


def test_dataset_readme_carries_the_not_for_training_notice():
    text = (ROOT / "data" / "README.md").read_text().replace("\n> ", " ")
    assert "generated by Claude models" in text and "Do not use it for model training" in text


# ----------------------------------------------------------------------------- anonymity

BANNED = [r"\b\d{12}\b", r"gegshi", r"s3://sagemaker-", r"\.amazon\.com", r"a2z\.com", r"isengard", r"midway",
          r"AKIA[0-9A-Z]{16}", r"hf_[A-Za-z0-9]{20,}", r"sk-[A-Za-z0-9]{20,}"]


def test_release_folder_has_no_internal_or_secret_strings():
    # a documentation placeholder, and AWS's public Deep Learning Containers registry account
    placeholder = {"123456789012", "763104351884"}
    hits = []
    for f in DIR.rglob("*"):
        if not f.is_file() or f.suffix in {".pyc"} or f.name == "options_k52.json" or "__pycache__" in f.parts:
            continue
        text = f.read_text(errors="ignore")
        for pat in BANNED:
            for m in re.finditer(pat, text):
                if m.group(0) not in placeholder:
                    hits.append((str(f.relative_to(DIR)), pat, m.group(0)))
    assert not hits, hits
