# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Score the model-comparison runs (Table 3 of the paper): task success and step-wise accuracy, mean ± std over the three option orders.

Reads `<dir>/<pair>.<arm>.jsonl` (written by run.py; arm `decision` = decision model, `backbone` = backbone LLM)
and scores each option order with `benchmark.score_selections`: a task succeeds when every required
outcome is reached (in practice, every tool step is chosen correctly), and step-wise accuracy is the
share of substeps whose choice is right. The std is over the three orders (population std).

    python score.py OUT_DIR [--check expected/summary.json [--tol-task 0.02 --tol-step 0.015]]

`--check` compares each arm's per-order task success and step-wise accuracy with the expected values and
passes when every difference is within the tolerances (fractions, so 0.02 = 2 points of task success,
i.e. two tasks, and 0.015 = 1.5 points of step-wise accuracy). A rerun on other hardware or library
versions is not bit-identical; `--tol-task 0 --tol-step 0` demands an exact match (true for the original outputs).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from slate.benchmark import build_task_specs, score_selections  # noqa: E402

NO_TOOL = "no_tool_needed"
PAIRS = [  # (pair, backbone LLM, decision model), in the paper's order
    ("smollm3-3b", "SmolLM3-3B (APO)", "Jevify-SmolLM3-3B"),
    ("qwen3-4b", "Qwen3-4B", "AgentDecision-4B"),
    ("gemma4-e4b", "Gemma-4-E4B-it", "Strands-Decider-E4B"),
    ("llama31-8b", "Tulu-3-8B-DPO", "Jevify-Tulu-3-8B"),
    ("qwen35-9b", "Qwen3.5-9B", "OpenJev-Flash-9B"),
    ("gemma4-12b", "Gemma-4-12B-it", "Strands-Decider-12B"),
]


def score_arm(specs, records: list[dict]) -> dict[str, list[float]]:
    bad = [r for r in records if "error" in r]
    assert not bad, f"{len(bad)} errored items, e.g. {bad[0]['error']}"
    by_order: dict[int, dict[str, dict[str, str]]] = defaultdict(lambda: defaultdict(dict))
    for r in records:
        key, k = r["id"].rsplit("#", 1)
        qid, sid = key.split(":", 1)
        by_order[int(k)][qid][sid] = r["pred"]
    assert sorted(by_order) == [0, 1, 2], sorted(by_order)
    ts, sa = [], []
    for k in sorted(by_order):
        tasks = by_order[k]
        assert set(tasks) == set(specs), (k, len(tasks))
        scores = {q: score_selections(specs[q], {s: (None if p == NO_TOOL else p) for s, p in picks.items()})
                  for q, picks in tasks.items()}
        ts.append(sum(v["success"] for v in scores.values()) / len(scores))
        sa.append(sum(len(v["correct_steps"]) for v in scores.values()) / sum(v["num_steps"] for v in scores.values()))
    return {"task_success": [round(x, 4) for x in ts], "step_accuracy": [round(x, 4) for x in sa]}


def deviations(summary: dict, expected: dict) -> dict[str, dict[str, float]]:
    """Largest per-order absolute difference from the expected values, for each scored arm and metric."""
    return {arm: {m: max(abs(x - y) for x, y in zip(v[m], expected[arm][m])) for m in ("task_success", "step_accuracy")}
            for arm, v in summary.items() if arm in expected}


def fmt(xs: list[float]) -> str:
    return f"{100 * statistics.mean(xs):.1f} ± {100 * statistics.pstdev(xs):.1f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--check", type=Path, default=None, help="expected summary.json to compare against")
    ap.add_argument("--tol-task", type=float, default=0.02, help="allowed per-order task-success difference (fraction)")
    ap.add_argument("--tol-step", type=float, default=0.015, help="allowed per-order step-accuracy difference (fraction)")
    a = ap.parse_args()
    specs = {s.query_id: s for s in build_task_specs(json.load(open(ROOT / "data" / "slate" / "slate_dataset.json")))}
    summary, rows = {}, []
    for pair, backbone, decider in PAIRS:
        for arm, name, kind in (("backbone", backbone, "Backbone LLM"), ("decision", decider, "Decision model")):
            path = a.run_dir / f"{pair}.{arm}.jsonl"
            if not path.exists():
                print(f"missing {path}", file=sys.stderr)
                continue
            r = score_arm(specs, [json.loads(line) for line in path.read_text().splitlines() if line.strip()])
            summary[f"{pair}.{arm}"] = r
            rows.append(f"| {name} | {kind} | {fmt(r['task_success'])} | {fmt(r['step_accuracy'])} |")
    print("| Model | Kind | Task success (%) | Step-wise accuracy (%) |\n|---|---|---|---|")
    print("\n".join(rows))
    if a.check:
        exp = json.loads(a.check.read_text())["summary"]
        dev = deviations(summary, exp)
        bad = [(arm, m, round(d, 4)) for arm, ds in dev.items() for m, d in ds.items()
               if d > (a.tol_task if m == "task_success" else a.tol_step) + 1e-9]
        worst = {m: max((ds[m] for ds in dev.values()), default=0.0) for m in ("task_success", "step_accuracy")}
        print(f"\ncheck against {a.check.name}: {len(dev)} arms; largest per-order difference "
              f"{100 * worst['task_success']:.1f} points task success, {100 * worst['step_accuracy']:.1f} points step-wise accuracy "
              f"(tolerance {100 * a.tol_task:.1f} / {100 * a.tol_step:.1f}): {'FAIL' if bad else 'ok'}")
        if bad:
            print(bad)
            sys.exit(1)

if __name__ == "__main__":
    main()
