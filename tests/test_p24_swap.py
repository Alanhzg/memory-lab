"""Synthetic regression cases for evidence-preserving reselection."""

import pytest

from memory_lab.retrieval.reselect import decide


TIME = "The riverside workshop starts at five in the afternoon."
PLACE = "The workshop will take place inside the riverside library."
VENUE = ("venue", 3, PLACE)
COPY = ("copy", 2, PLACE)
HOST = ("host", 7, "The local pottery club is hosting the workshop this year.")
NEW = ("time", 12, TIME)
OFFER = ("time", TIME)


def label(*fields, group=""):
    return {"fields": list(fields), "group": group}


def render(pool, ids):
    lines = {mid: f"[{mid}@v{version}] {text}" for mid, version, text in pool}
    return "\n".join(lines[mid] for mid in ids)


def check(result, pool, ids, action="keep", *, removed=None, count=len):
    assert result["ids"] == ids
    assert result["action"] == action
    assert result["added"] == (None if action == "keep" else ids[-1])
    assert result["removed"] == removed
    assert result["tokens"] == count(render(pool, ids))


@pytest.mark.parametrize("offers", [
    [],
    [("outside", TIME)],
    [("time", "The riverside workshop starts at six in the afternoon.")],
    [("venue", PLACE)],
])
def test_no_usable_offer_keeps_original_order(offers):
    pool = [VENUE, NEW, HOST]
    labels = {"venue": label(), "host": label()}
    result = decide(pool, ["host", "venue"], labels, offers, 1000, len)
    check(result, pool, ["host", "venue"])


def test_quote_already_present_in_retained_message():
    pool = [VENUE, ("copy", 2, "Workshop details: " + PLACE)]
    result = decide(pool, ["venue"], {"venue": label("place")},
                    [("copy", PLACE)], 1000, len)
    check(result, pool, ["venue"])


@pytest.mark.parametrize("allow_swap", [True, False])
def test_append_at_exact_budget_before_considering_swap(allow_swap):
    pool = [VENUE, NEW, HOST]
    labels = {"venue": label(), "host": label()}
    expected = ["host", "venue", "time"]
    budget = len(render(pool, expected))
    result = decide(pool, ["host", "venue"], labels, [OFFER], budget, len,
                    k=3, allow_swap=allow_swap)
    check(result, pool, expected, "append")


def test_multiple_valid_offers_add_only_one():
    pool = [HOST, VENUE, NEW]
    result = decide(pool, ["host"], {"host": label()},
                    [OFFER, ("venue", PLACE)], 1000, len)
    assert result["added"] in ("venue", "time")
    check(result, pool, ["host", result["added"]], "append")


def test_full_selection_can_drop_either_duplicate_but_not_unique_field():
    pool = [VENUE, COPY, NEW, HOST]
    labels = {"venue": label("place"), "copy": label("place"),
              "host": label("organizer"), "time": label("start")}
    result = decide(pool, ["copy", "host", "venue"], labels, [OFFER], 1000, len, k=3)
    removed = result["removed"]
    assert removed in ("copy", "venue")
    retained = [mid for mid in ("copy", "host", "venue") if mid != removed]
    check(result, pool, retained + ["time"], "swap", removed=removed)


def test_unique_field_protected_even_with_another_shared_field():
    pool = [HOST, VENUE, NEW]
    labels = {"host": label("event", "organizer"), "venue": label("event", "place")}
    result = decide(pool, ["host", "venue"], labels, [OFFER], 1000, len, k=2)
    check(result, pool, ["host", "venue"])


@pytest.mark.parametrize("group,text,pinned", [
    ("", PLACE, ("key",)),
    ("更正", "更正：活动地点改为河畔图书馆。", ()),
    ("否定", "否定：活动不在市中心的体育馆举行。", ()),
    ("原话", "原话：“请把陶艺工具放在入口旁边。”", ()),
])
def test_protected_anchor_cannot_be_swapped_even_without_fields(group, text, pinned):
    pool = [("key", 1, text), NEW]
    result = decide(pool, ["key"], {"key": label(group=group)}, [OFFER],
                    1000, len, k=1, pinned=pinned)
    check(result, pool, ["key"])


def joined_count(text):
    return len(text) + 19 * text.count("\n")


@pytest.mark.parametrize("allow_swap", [True, False])
def test_nonadditive_count_blocks_append_with_free_slot(allow_swap):
    pool = [VENUE, COPY, NEW]
    labels = {"venue": label("place"), "copy": label("place")}
    budget = joined_count(render(pool, ["venue", "copy", "time"])) - 1
    result = decide(pool, ["venue", "copy"], labels, [OFFER], budget, joined_count,
                    k=3, pinned=("venue",), allow_swap=allow_swap)
    if allow_swap:
        check(result, pool, ["venue", "time"], "swap", removed="copy", count=joined_count)
    else:
        check(result, pool, ["venue", "copy"], count=joined_count)


def test_cannot_remove_two_anchors_to_fit():
    pool = [("a", 1, "Garden chairs."), ("b", 1, "Paper plates."), NEW]
    budget = len(render(pool, ["time"]))
    assert len(render(pool, ["a", "b"])) <= budget
    result = decide(pool, ["a", "b"], {"a": label(), "b": label()}, [OFFER], budget, len)
    check(result, pool, ["a", "b"])


@pytest.mark.parametrize("pool,anchors,budget", [
    ([VENUE, NEW, ("time", 13, TIME)], ["venue"], 1000),
    ([VENUE], ["venue", "venue"], 1000),
    ([VENUE], ["outside"], 1000),
    ([VENUE], ["venue"], len(render([VENUE], ["venue"])) - 1),
])
def test_invalid_inputs_raise_even_without_offers(pool, anchors, budget):
    with pytest.raises(ValueError):
        decide(pool, anchors, {mid: label() for mid in anchors}, [], budget, len)
