# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""
SLATE benchmark harness — the model- and method-independent part of evaluation.

The harness owns the ground truth. A method only ever sees `TaskSpec.view()`
(the query and the plan's step texts, tools masked) and a `TaskEnvironment`:

    env.call(tool_call, step="2.1")  -> simulated output (grounded or default)
    env.submit()                     -> bool: did this rollout complete the task?

Each `submit()` ends a rollout; a task allows at most `max_rollouts`. Every call
is logged, and `score_task` re-scores the log from scratch, so methods cannot
report their own success.

Ground truth per task:
  - Tool steps: the grounded call of each substep (tool, resolved arguments, output).
  - Required outcomes: the final tool step plus every "sink" — a tool step whose
    output no later step consumes (e.g. "cancel the add-on", "remove the saved card").
    Every other tool step feeds a required outcome, so it is implied by them.

Metrics (per task; `evaluation.py` aggregates):
  - task success:      some rollout within the budget produced every required outcome
                       (any order; extra or failed calls allowed)
  - step-wise accuracy: on the scored rollout, the share of plan substeps whose last
                       call is the grounded call (or, for no-tool steps, that made no call)
  - success@1:         task success of the first rollout
  - exact trajectory:  scored rollout has every substep correct and no wrong calls

Selection-only scoring (`score_selections`): a model only picks a tool (or no tool) per substep,
and the harness supplies the reference arguments for a correctly picked tool whose prerequisite
steps (the steps its arguments come from) were also reached. A wrong pick therefore breaks every
step downstream of it, as it would in execution.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any

from slate.matching import arguments_match, parse_tool_call

NO_TOOL = "No tool required"
_REF_RE = re.compile(r"OUTPUT_FROM_STEP_(\d+(?:\.\d+)*)")


def step_id(step_text: str) -> str:
    """'2.1 Cancel the subscription' -> '2.1'; '1. Verify' -> '1'."""
    return step_text.split()[0].rstrip(".") if step_text.strip() else ""


def is_header(step_text: str) -> bool:
    """High-level goal steps ('1. Verify ...') group substeps and never take a tool."""
    return bool(re.match(r"^\d+\.\s", step_text)) and not re.match(r"^\d+\.\d+", step_text)


@dataclass
class GoldStep:
    sid: str
    text: str
    tool: str | None  # None for a no-tool substep
    arguments: dict[str, Any] = field(default_factory=dict)
    output: Any = None
    call: str = ""  # the reference call string
    depends_on: list[str] = field(default_factory=list)  # tool steps whose outputs its arguments use


@dataclass
class TaskSpec:
    """Ground truth for one task. Built by the harness; never handed to a method."""

    query_id: str
    question: str
    category: str
    plan: list[dict[str, Any]]  # ground-truth plan (step text + tool)
    substeps: list[GoldStep]  # every non-header step, in plan order
    required_outcomes: list[str]
    defaults: dict[str, Any]  # tool name -> default (non-grounded) response

    @property
    def tool_steps(self) -> list[GoldStep]:
        return [s for s in self.substeps if s.tool is not None]

    def view(self, mode: str = "tool_awareness") -> dict[str, Any]:
        """What a method may see: the query and the plan's step texts, tools masked.

        mode="tool_awareness": every step's tool is "null" (the method decides if a tool is needed).
        mode="tool_usage":     no-tool substeps stay marked "No tool required".
        """
        if mode not in ("tool_usage", "tool_awareness"):
            raise ValueError(f"mode must be 'tool_usage' or 'tool_awareness', got '{mode}'")
        steps = []
        for s in self.plan:
            keep = mode == "tool_usage" and s.get("tool") == NO_TOOL
            steps.append({"step": s["step"], "tool": NO_TOOL if keep else "null"})
        return {"query_id": self.query_id, "question": self.question, "plan": steps}

    def match(self, tool_call: str) -> list[str]:
        """Step ids whose grounded call `tool_call` is (usually 0 or 1)."""
        name, args = parse_tool_call(tool_call)
        if name is None:
            return []
        return [s.sid for s in self.tool_steps if s.tool == name and arguments_match(args, s.arguments)]


def build_task_specs(
    dataset: list[dict[str, Any]], tool_responses: dict[str, Any] | None = None
) -> list[TaskSpec]:
    """Derive ground truth (grounded calls, required outcomes) from the released data."""
    defaults = {name: entry.get("default_value") for name, entry in (tool_responses or {}).items()}
    return [_build_spec(ex, defaults) for ex in dataset]


def _build_spec(ex: dict[str, Any], defaults: dict[str, Any]) -> TaskSpec:
    outputs = ex.get("outputs", {})
    tool_sids = [step_id(s["step"]) for s in ex["plan"]
                 if not is_header(s["step"]) and s.get("tool") not in (None, "null", NO_TOOL)]
    refs = step_references(ex, tool_sids)
    substeps: list[GoldStep] = []
    for s in ex["plan"]:
        if is_header(s["step"]):
            continue
        sid = step_id(s["step"])
        tool_call = s.get("tool")
        if tool_call in (None, "null", NO_TOOL):
            substeps.append(GoldStep(sid=sid, text=s["step"], tool=None))
            continue
        name, parsed = parse_tool_call(tool_call)
        out = outputs.get(sid, {})
        substeps.append(GoldStep(
            sid=sid,
            text=s["step"],
            tool=name,
            arguments=out.get("resolved_arguments", parsed),
            output=out.get("output"),
            call=tool_call,
            depends_on=sorted(refs.get(sid, set())),
        ))

    return TaskSpec(
        query_id=str(ex["id"]),
        question=ex["question"],
        category=ex.get("category", ""),
        plan=ex["plan"],
        substeps=substeps,
        required_outcomes=required_outcomes(ex, tool_sids),
        defaults=defaults,
    )


def step_references(ex: dict[str, Any], tool_sids: list[str]) -> dict[str, set[str]]:
    """Step id -> the tool steps whose outputs its call (or condition) references."""
    known = set(tool_sids)
    refs: dict[str, set[str]] = {}
    for s in ex.get("original_plan", ex["plan"]):
        text = f"{s.get('tool') or ''} {s.get('condition') or ''}"
        for ref in _REF_RE.findall(text):
            # 'OUTPUT_FROM_STEP_2.1.0' style paths: trim to the longest known step id
            parts = ref.split(".")
            while parts and ".".join(parts) not in known:
                parts.pop()
            if parts:
                refs.setdefault(step_id(s["step"]), set()).add(".".join(parts))
    return refs


def required_outcomes(ex: dict[str, Any], tool_sids: list[str]) -> list[str]:
    """Final tool step plus every tool step whose output no later step references."""
    if not tool_sids:
        return []
    consumed = set().union(*step_references(ex, tool_sids).values())
    final = tool_sids[-1]
    return [sid for sid in tool_sids if sid == final or sid not in consumed]


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


class TaskEnvironment:
    """Deterministic simulator + binary task feedback for one task.

    Outputs: a call that is the grounded call of a step returns that step's
    recorded output (preferring the step it is tagged with); any other call to a
    known tool returns the tool's default response; anything else an error.
    """

    def __init__(self, spec: TaskSpec, tool_names: set[str] | None = None, max_rollouts: int = 1):
        if max_rollouts < 1:
            raise ValueError("max_rollouts must be >= 1")
        self._spec = spec
        self._tool_names = tool_names
        self._gold = {s.sid: s for s in spec.tool_steps}
        self.max_rollouts = max_rollouts
        self.rollouts: list[dict[str, Any]] = []
        self._current: list[dict[str, Any]] = []

    @property
    def rollouts_left(self) -> int:
        return self.max_rollouts - len(self.rollouts)

    def call(self, tool_call: str, step: str | None = None) -> Any:
        """Execute one tool call within the current rollout."""
        if self.rollouts_left <= 0:
            return {"error": "Rollout budget exhausted"}
        if not tool_call or tool_call in ("null", NO_TOOL):
            return None

        name, _ = parse_tool_call(tool_call)
        hits = self._spec.match(tool_call)
        if name is None:
            output: Any = {"error": f"Invalid tool call format: {tool_call}"}
        elif hits:
            sid = step if step in hits else hits[0]
            output = copy.deepcopy(self._gold[sid].output)
        elif self._tool_names is not None and name not in self._tool_names:
            output = {"error": f"Unknown tool: {name}"}
        else:
            output = copy.deepcopy(self._spec.defaults.get(name) or {"status": "success"})

        self._current.append({"step": step, "tool_call": tool_call, "output": output})
        return output

    def submit(self) -> bool:
        """End the current rollout; return whether it completed the task."""
        if self.rollouts_left <= 0:
            return False
        calls, self._current = self._current, []
        success = score_rollout(self._spec, calls)["success"]
        self.rollouts.append({"calls": calls, "submitted": True})
        return success

    def close(self) -> list[dict[str, Any]]:
        """Record an unsubmitted final rollout (methods that never ask for feedback)."""
        if self._current and self.rollouts_left > 0:
            self.rollouts.append({"calls": self._current, "submitted": False})
        self._current = []
        return self.rollouts


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def score_rollout(spec: TaskSpec, calls: list[dict[str, Any]]) -> dict[str, Any]:
    """Score one rollout (a list of {'step', 'tool_call'}) against the ground truth."""
    hit: set[str] = set()
    wrong_calls = 0
    last_call: dict[str, str] = {}
    for c in calls:
        tool_call = c.get("tool_call") or ""
        if tool_call in ("", "null", NO_TOOL):
            continue
        matched = spec.match(tool_call)
        hit.update(matched)
        if c.get("step") not in matched:
            wrong_calls += 1
        if c.get("step"):
            last_call[c["step"]] = tool_call

    correct_steps = []
    for s in spec.substeps:
        made = last_call.get(s.sid)
        ok = made is None if s.tool is None else made is not None and s.sid in spec.match(made)
        if ok:
            correct_steps.append(s.sid)

    missing = [sid for sid in spec.required_outcomes if sid not in hit]
    n = len(spec.substeps)
    return {
        "success": not missing,
        "missing_outcomes": missing,
        "step_accuracy": len(correct_steps) / n if n else 0.0,
        "correct_steps": correct_steps,
        "num_steps": n,
        "wrong_calls": wrong_calls,
        "num_calls": sum(1 for c in calls if c.get("tool_call") not in (None, "", "null", NO_TOOL)),
        "exact": len(correct_steps) == n and wrong_calls == 0,
    }


def score_task(
    spec: TaskSpec, rollouts: list[dict[str, Any]], max_rollouts: int | None = None
) -> dict[str, Any]:
    """Score a task's logged rollouts within the budget.

    The scored rollout is the first successful one, else the last one in budget.
    """
    in_budget = rollouts[:max_rollouts] if max_rollouts else rollouts
    scores = [score_rollout(spec, r.get("calls", [])) for r in in_budget]
    if not scores:
        empty = score_rollout(spec, [])
        return {**empty, "success_at_1": False, "rollouts_used": 0, "scored_rollout": None,
                "total_calls": 0}
    idx = next((i for i, s in enumerate(scores) if s["success"]), len(scores) - 1)
    return {
        **scores[idx],
        "success_at_1": scores[0]["success"],
        "rollouts_used": idx + 1,
        "scored_rollout": idx,
        "total_calls": sum(s["num_calls"] for s in scores[: idx + 1]),
    }


NO_TOOL_OPTION = "no_tool_needed"


def _as_pick(pick: str | None) -> str | None:
    return None if pick in (None, "", "null", NO_TOOL, NO_TOOL_OPTION) else pick


def selection_trace(spec: TaskSpec, picks: dict[str, str | None]) -> list[dict[str, Any]]:
    """Execute one tool choice per substep, in plan order, under the selection protocol.

    A step is reached when its tool is picked correctly and every prerequisite step was reached
    (the harness then has the reference arguments for it); it returns the recorded output. Any
    other tool pick returns that tool's default response, which does not reveal whether the pick
    was right. Steps without a pick (or with "no tool") return None. Substeps after the last
    picked one are omitted, so a partial `picks` gives the trace so far.
    """
    reached: set[str] = set()
    trace = []
    for s in spec.substeps:
        if s.sid not in picks:
            break
        pick = _as_pick(picks[s.sid])
        if pick is None:
            output = None
        elif pick == s.tool and all(d in reached for d in s.depends_on):
            reached.add(s.sid)
            output = copy.deepcopy(s.output)
        else:
            output = copy.deepcopy(spec.defaults.get(pick) or {"status": "success"})
        trace.append({"step": s.sid, "pick": pick, "output": output, "reached": s.sid in reached,
                      "correct": pick == s.tool})
    return trace


def score_selections(spec: TaskSpec, picks: dict[str, str | None]) -> dict[str, Any]:
    """Score one tool choice per substep (tool name, or None / "no_tool_needed" for no tool).

    A step is reached when its tool is picked correctly and every prerequisite step was
    reached (the harness then has the reference arguments for it). The task succeeds when
    every required outcome is reached. Step-wise accuracy and exact match are over the picks.
    """
    full = {s.sid: picks.get(s.sid) for s in spec.substeps}
    trace = selection_trace(spec, full)
    reached = {t["step"] for t in trace if t["reached"]}
    correct_steps = [t["step"] for t in trace if t["correct"]]
    missing = [sid for sid in spec.required_outcomes if sid not in reached]
    n = len(spec.substeps)
    return {
        "success": not missing,
        "missing_outcomes": missing,
        "step_accuracy": len(correct_steps) / n if n else 0.0,
        "correct_steps": correct_steps,
        "num_steps": n,
        "exact": len(correct_steps) == n,
    }
