"""Synthetic contract tests for the pre-review candidate filter."""
from copy import deepcopy

import pytest

from memory_lab.retrieval.review_filter import plan


QUESTION = "Where and when is the pottery workshop?"
A = ("a.0", 3, "May user: The workshop is at Cedar Library.")
B = ("b.0", 1, "May user: The workshop includes glazing.")
C = ("c.0", 12, "May user: The pottery workshop starts at noon.")


def label(mid, *fields):
    return {"fields": list(fields), "group": mid}


def inputs():
    return dict(question=QUESTION, pool=[A, B, C], anchors=["a.0"],
                labels={"a.0": label("a.0", "venue")},
                order=["c.0", "a.0", "b.0"], budget=1000, count=len)


@pytest.mark.parametrize("changes", [
    {"pool": [A, B, C, ("a.0", 4, "May user: Another version.")]},
    {"order": ["a.0", "b.0"]},
    {"order": ["a.0", "b.0", "b.0"]},
    {"order": ["a.0", "b.0", "c.0", "c.0"]},
    {"order": ["a.0", "b.0", "outside.0"]},
    {"anchors": ["a.0", "a.0"]},
    {"anchors": ["outside.0"], "labels": {"outside.0": label("outside.0")}},
    {"labels": {}},
])
def test_invalid_scope_is_rejected(changes):
    with pytest.raises(ValueError):
        plan(**(inputs() | changes))


@pytest.mark.parametrize("mode", ["legacy", "fit", "diverse", "gated"])
def test_limit_scope_and_input_preservation(mode):
    args = inputs()
    before = deepcopy(args)
    result = plan(**args, mode=mode, limit=1)
    assert args == before
    assert isinstance(result["review"], bool)
    assert isinstance(result["reason"], str)
    assert isinstance(result["shortlist"], list)
    assert len(result["shortlist"]) == 1
    mid = result["shortlist"][0]
    assert mid in {"b.0", "c.0"}
    if mode in ("legacy", "fit"):
        assert mid == "c.0"
    if mode != "legacy":
        assert result["options"][mid] == [None]


def test_default_limit_excludes_anchors_and_never_repeats_ids():
    extras = [(f"s{i}.0", 1, f"May user: Workshop room {i}.") for i in range(15)]
    args = inputs()
    args["pool"].extend(extras)
    args["order"].extend(mid for mid, _, _ in extras)
    ids = plan(**args)["shortlist"]
    assert len(ids) == len(set(ids)) == 12
    assert set(ids) <= set(args["order"]) - set(args["anchors"])


def test_whole_context_cost_filters_before_limit():
    # Each message fits alone. Only the second append fits, exactly at budget.
    base = "[a.0@v3] May user: The workshop is at Cedar Library."
    first = "[c.0@v12] May user: The pottery workshop starts at noon."
    second = "[b.0@v1] May user: The workshop includes glazing."
    prices = {base: 3, first: 3, second: 3,
              base + "\n" + first: 8, base + "\n" + second: 7}
    args = inputs() | {"count": prices.__getitem__, "budget": 7, "limit": 1}
    assert plan(**args, mode="legacy")["shortlist"] == ["c.0"]
    result = plan(**args, mode="fit")
    assert result["shortlist"] == ["b.0"]
    assert result["options"]["b.0"] == [None]


def test_full_context_only_allows_dropping_redundant_support():
    args = inputs() | {"anchors": ["a.0", "b.0"], "k": 2,
                       "labels": {"a.0": label("a.0", "event", "venue"),
                                  "b.0": label("b.0", "event")}}
    result = plan(**args, mode="fit")
    assert result["shortlist"] == ["c.0"]
    assert result["options"]["c.0"] == ["b.0"]


def test_individually_affordable_candidate_cannot_replace_a_unique_fact():
    args = inputs() | {"k": 1}
    assert plan(**args, mode="legacy")["shortlist"] == ["c.0", "b.0"]
    for mode in ("fit", "diverse", "gated"):
        result = plan(**args, mode=mode)
        assert result["shortlist"] == []
        assert result["options"] == {}
        if mode == "gated":
            assert result["review"] is False


@pytest.mark.parametrize("text", [
    "原话：“请从图书馆南门进入。”",
    "活动不在体育馆举行。",
    "更正：地点改为河畔图书馆。",
])
def test_protected_text_cannot_be_evicted_even_without_fields(text):
    args = inputs() | {"pool": [("a.0", 1, text), B, C],
                       "labels": {"a.0": label("a.0")}}
    assert plan(**args, mode="fit", k=1)["shortlist"] == []


def test_diversity_expands_sessions_and_gate_preserves_shortlist():
    extra = ("b.1", 2, "May user: Bring an apron to the studio.")
    args = inputs() | {"pool": [A, B, extra, C], "limit": 2,
                       "order": ["a.0", "b.0", "b.1", "c.0"]}
    assert plan(**args, mode="fit")["shortlist"] == ["b.0", "b.1"]
    ids = plan(**args, mode="diverse")["shortlist"]
    assert len(ids) == 2
    assert {mid.split(".")[0] for mid in ids} == {"b", "c"}
    assert plan(**args, mode="gated")["shortlist"] == ids


def test_only_anchors_skips_review():
    result = plan(**(inputs() | {"pool": [A], "order": ["a.0"]}))
    assert result["shortlist"] == []
    assert result["options"] == {}
    assert result["review"] is False
