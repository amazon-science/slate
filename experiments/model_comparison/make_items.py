# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Teacher-forced decision items for the model comparison: one item per SLATE substep and option order.

Each item has the shared state (task + reference history, each earlier result capped at 400 characters),
the current step, and the 52 candidates in that order. Order #0 is `options/options_k52.json`; orders
#1 and #2 are fixed shuffles of it, seeded by sha1("<task>|<step>|order<k>"). The reference tool is
always among the 52, plus a `no_tool_needed` option.

    python make_items.py [--out items.jsonl]     # 3 x 1,082 = 3,246 items; ids look like "12:3.1#2"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from slate.benchmark import build_task_specs  # noqa: E402

RESULT_CAP = 400
NO_TOOL = "no_tool_needed"
NO_TOOL_DESC = "No tool call is needed for this step."
INSTRUCTION = "Which tool should the agent call for the current step?"
ORDERS = (0, 1, 2)


def clip(s: str) -> str:
    return s if len(s) <= RESULT_CAP else s[:RESULT_CAP] + "…"


def ordered(options: list[str], qid: str, sid: str, k: int) -> list[str]:
    if k == 0:
        return list(options)
    out = list(options)
    random.Random(int(hashlib.sha1(f"{qid}|{sid}|order{k}".encode()).hexdigest()[:12], 16)).shuffle(out)
    return out


def items(options_path: Path = HERE / "options" / "options_k52.json") -> list[dict]:
    data = ROOT / "data" / "slate"
    specs = build_task_specs(json.load(open(data / "slate_dataset.json")))
    lib = {t["name"]: t.get("description", "") for t in json.load(open(data / "slate_tool_library.json"))}
    options = json.load(open(options_path))
    out = []
    for k in ORDERS:
        for sp in specs:
            for i, s in enumerate(sp.substeps):
                hist = []
                for p in sp.substeps[:i]:
                    res = clip(json.dumps(p.output, separators=(",", ":"), ensure_ascii=False)) if p.tool else "-"
                    hist.append(f"{p.text}\n  tool: {p.tool or NO_TOOL}\n  result: {res}")
                o = options[sp.query_id][s.sid]
                opts = ordered(o["options"], sp.query_id, s.sid, k)
                out.append({
                    "id": f"{sp.query_id}:{s.sid}#{k}",
                    "query_id": sp.query_id,
                    "step": s.sid,
                    "state": f"TASK: {sp.question}\n\nHISTORY:\n" + ("\n".join(hist) or "(none)"),
                    "current_step": s.text,
                    "instruction": INSTRUCTION,
                    "options": opts,
                    "descriptions": [NO_TOOL_DESC if n == NO_TOOL else lib.get(n, NO_TOOL_DESC) for n in opts],
                    "gold": o["gold"],
                    "gold_retrieved": o["gold_retrieved"],
                })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "items.jsonl")
    a = ap.parse_args()
    its = items()
    a.out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in its))
    print(f"wrote {len(its)} items to {a.out}")


if __name__ == "__main__":
    main()
