# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Tests for the benchmark harness: ground truth, environment, scoring."""

import pytest

from slate.benchmark import (
    TaskEnvironment,
    build_task_specs,
    is_header,
    score_rollout,
    score_selections,
    score_task,
    step_id,
)
from slate.data_loader import DataLoader

# Cancel a subscription (1.1 -> 2.1 -> 3.1), cancel an add-on (2.2, a sink),
# with a no-tool substep (2.3).
TASK = {
    "id": 7,
    "question": "Cancel plan PF-101 and its add-on PF-207.",
    "category": "Subscriptions & Returns",
    "original_plan": [
        {"step": "1. Find the subscription", "tool": "null"},
        {"step": "1.1 Look it up", "tool": "find_subscription(plan_id='PF-101')"},
        {"step": "2. Cancel", "tool": "null"},
        {"step": "2.1 Cancel the plan", "tool": "cancel_subscription(subscription_id=OUTPUT_FROM_STEP_1.1.subscription_id)"},
        {"step": "2.2 Cancel the add-on", "tool": "cancel_subscription(subscription_id='PF-207')"},
        {"step": "2.3 Note the outcome", "tool": "No tool required"},
        {"step": "3. Confirm", "tool": "null"},
        {"step": "3.1 Send confirmation", "tool": "send_confirmation(cancellation_id=OUTPUT_FROM_STEP_2.1.cancellation_id, message='Your plan is cancelled. Thanks for being with us.')"},
    ],
    "plan": [
        {"step": "1. Find the subscription", "tool": "null"},
        {"step": "1.1 Look it up", "tool": "find_subscription(plan_id='PF-101')", "description": "secret"},
        {"step": "2. Cancel", "tool": "null"},
        {"step": "2.1 Cancel the plan", "tool": "cancel_subscription(subscription_id='SUB-1')"},
        {"step": "2.2 Cancel the add-on", "tool": "cancel_subscription(subscription_id='PF-207')"},
        {"step": "2.3 Note the outcome", "tool": "No tool required"},
        {"step": "3. Confirm", "tool": "null"},
        {"step": "3.1 Send confirmation", "tool": "send_confirmation(cancellation_id='CAN-1', message='Your plan is cancelled. Thanks for being with us.')"},
    ],
    "outputs": {
        "1.1": {"tool": "find_subscription", "resolved_arguments": {"plan_id": "PF-101"}, "output": {"subscription_id": "SUB-1"}},
        "2.1": {"tool": "cancel_subscription", "resolved_arguments": {"subscription_id": "SUB-1"}, "output": {"cancellation_id": "CAN-1"}},
        "2.2": {"tool": "cancel_subscription", "resolved_arguments": {"subscription_id": "PF-207"}, "output": {"cancellation_id": "CAN-2"}},
        "3.1": {"tool": "send_confirmation", "resolved_arguments": {"cancellation_id": "CAN-1", "message": "Your plan is cancelled. Thanks for being with us."}, "output": {"sent": True}},
    },
}
RESPONSES = {"cancel_subscription": {"has_target": True, "default_value": {"error": "not found"}}}
GOLD = [
    ("1.1", "find_subscription(plan_id='PF-101')"),
    ("2.1", "cancel_subscription(subscription_id='SUB-1')"),
    ("2.2", "cancel_subscription(subscription_id='PF-207')"),
    ("3.1", "send_confirmation(cancellation_id='CAN-1', message='Done, cancelled.')"),
]


@pytest.fixture
def spec():
    return build_task_specs([TASK], RESPONSES)[0]


def calls(pairs):
    return [{"step": s, "tool_call": c} for s, c in pairs]


class TestTaskSpec:
    def test_step_helpers(self):
        assert step_id("2.1 Cancel the plan") == "2.1"
        assert step_id("1. Find") == "1"
        assert is_header("1. Find") and not is_header("1.1 Look")

    def test_required_outcomes_are_final_step_and_sinks(self, spec):
        assert spec.required_outcomes == ["2.2", "3.1"]

    def test_substeps_exclude_headers(self, spec):
        assert [s.sid for s in spec.substeps] == ["1.1", "2.1", "2.2", "2.3", "3.1"]

    def test_view_hides_ground_truth(self, spec):
        view = spec.view()
        assert all(s["tool"] == "null" for s in view["plan"])
        assert "outputs" not in view and "original_plan" not in view
        assert all(set(s) == {"step", "tool"} for s in view["plan"])

    def test_tool_usage_view_keeps_no_tool_marker(self, spec):
        tools = [s["tool"] for s in spec.view(mode="tool_usage")["plan"]]
        assert tools.count("No tool required") == 1


class TestEnvironment:
    def test_grounded_call_returns_recorded_output(self, spec):
        env = TaskEnvironment(spec)
        assert env.call("find_subscription(plan_id='pf-101')", step="1.1") == {"subscription_id": "SUB-1"}

    def test_ungrounded_call_returns_tool_default(self, spec):
        env = TaskEnvironment(spec)
        assert env.call("cancel_subscription(subscription_id='SUB-9')", step="2.1") == {"error": "not found"}

    def test_unknown_tool_and_invalid_call(self, spec):
        env = TaskEnvironment(spec, tool_names={"find_subscription"})
        assert "Unknown tool" in env.call("nope(x=1)")["error"]
        assert "Invalid" in env.call("not a call")["error"]

    def test_submit_reports_success_and_starts_new_rollout(self, spec):
        env = TaskEnvironment(spec, max_rollouts=2)
        env.call(GOLD[0][1], step="1.1")
        assert env.submit() is False
        for s, c in GOLD:
            env.call(c, step=s)
        assert env.submit() is True
        assert len(env.rollouts) == 2 and env.rollouts_left == 0

    def test_budget_exhausted(self, spec):
        env = TaskEnvironment(spec, max_rollouts=1)
        env.submit()
        assert "budget" in env.call(GOLD[0][1], step="1.1")["error"]
        assert env.submit() is False

    def test_close_records_unsubmitted_rollout(self, spec):
        env = TaskEnvironment(spec)
        env.call(GOLD[0][1], step="1.1")
        assert env.close() == [{"calls": env.rollouts[0]["calls"], "submitted": False}]


class TestScoreRollout:
    def test_gold_trajectory_is_exact(self, spec):
        r = score_rollout(spec, calls(GOLD))
        assert r["success"] and r["exact"] and r["step_accuracy"] == 1.0

    def test_skipping_a_sink_fails_the_task(self, spec):
        r = score_rollout(spec, calls([g for g in GOLD if g[0] != "2.2"]))
        assert not r["success"] and r["missing_outcomes"] == ["2.2"]
        assert r["step_accuracy"] == 4 / 5

    def test_recovered_wrong_call_succeeds_but_is_not_exact(self, spec):
        r = score_rollout(spec, calls([("2.1", "cancel_subscription(subscription_id='PF-101')"), *GOLD]))
        assert r["success"] and r["step_accuracy"] == 1.0
        assert r["wrong_calls"] == 1 and not r["exact"]

    def test_call_on_no_tool_step_costs_step_accuracy_only(self, spec):
        r = score_rollout(spec, calls([*GOLD, ("2.3", "find_subscription(plan_id='PF-101')")]))
        assert r["success"] and r["step_accuracy"] == 4 / 5

    def test_step_judged_by_last_call(self, spec):
        r = score_rollout(spec, calls([*GOLD, ("1.1", "find_subscription(plan_id='PF-999')")]))
        assert r["success"] and "1.1" not in r["correct_steps"]

    def test_outcomes_count_regardless_of_step_tag(self, spec):
        r = score_rollout(spec, [{"step": None, "tool_call": c} for _, c in GOLD])
        assert r["success"] and r["step_accuracy"] == 1 / 5  # only the no-tool step


class TestScoreTask:
    def test_first_successful_rollout_is_scored(self, spec):
        rollouts = [{"calls": calls(GOLD[:1])}, {"calls": calls(GOLD)}, {"calls": []}]
        t = score_task(spec, rollouts)
        assert t["success"] and not t["success_at_1"]
        assert t["rollouts_used"] == 2 and t["total_calls"] == 5

    def test_budget_truncates_rollouts(self, spec):
        rollouts = [{"calls": calls(GOLD[:1])}, {"calls": calls(GOLD)}]
        assert not score_task(spec, rollouts, max_rollouts=1)["success"]

    def test_no_rollouts(self, spec):
        t = score_task(spec, [])
        assert not t["success"] and t["rollouts_used"] == 0


GOLD_PICKS = {"1.1": "find_subscription", "2.1": "cancel_subscription", "2.2": "cancel_subscription",
              "2.3": None, "3.1": "send_confirmation"}


class TestScoreSelections:
    def test_dependencies_are_derived(self, spec):
        assert {s.sid: s.depends_on for s in spec.tool_steps} == {"1.1": [], "2.1": ["1.1"], "2.2": [], "3.1": ["2.1"]}

    def test_gold_picks_succeed(self, spec):
        r = score_selections(spec, GOLD_PICKS)
        assert r["success"] and r["exact"] and r["step_accuracy"] == 1.0

    def test_wrong_prerequisite_breaks_downstream_outcome(self, spec):
        r = score_selections(spec, {**GOLD_PICKS, "1.1": "search_orders"})
        assert not r["success"] and r["missing_outcomes"] == ["3.1"]
        assert r["step_accuracy"] == 4 / 5  # 2.1 and 3.1 were still picked correctly

    def test_wrong_sink_fails_task(self, spec):
        r = score_selections(spec, {**GOLD_PICKS, "2.2": "send_confirmation"})
        assert not r["success"] and r["missing_outcomes"] == ["2.2"]

    def test_tool_on_no_tool_step_costs_accuracy_only(self, spec):
        r = score_selections(spec, {**GOLD_PICKS, "2.3": "find_subscription"})
        assert r["success"] and not r["exact"] and r["step_accuracy"] == 4 / 5

    def test_no_tool_aliases(self, spec):
        assert score_selections(spec, {**GOLD_PICKS, "2.3": "no_tool_needed"})["exact"]


class TestReleasedData:
    def test_gold_plans_score_perfectly(self):
        loader = DataLoader()
        dataset = loader.load_dataset()
        specs = build_task_specs(dataset, loader.load_tool_responses())
        for ex, spec in zip(dataset, specs):
            gold = [
                {"step": step_id(s["step"]), "tool_call": s["tool"]}
                for s in ex["plan"]
                if not is_header(s["step"]) and s["tool"] not in ("null", "No tool required")
            ]
            r = score_rollout(spec, gold)
            assert r["exact"], (spec.query_id, r["missing_outcomes"], r["wrong_calls"])
            assert spec.required_outcomes[-1] == spec.tool_steps[-1].sid
            assert score_selections(spec, {s.sid: s.tool for s in spec.substeps})["success"]

    def test_any_wrong_tool_pick_fails_its_task(self):
        loader = DataLoader()
        for spec in build_task_specs(loader.load_dataset()):
            gold = {s.sid: s.tool for s in spec.substeps}
            for t in spec.tool_steps:
                assert not score_selections(spec, {**gold, t.sid: "wrong_tool"})["success"], (spec.query_id, t.sid)
