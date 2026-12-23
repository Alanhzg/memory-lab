"""Synthetic contract tests for protected ordering and context supplementation."""

import pytest

from memory_lab.retrieval.preserve import protected_order, supplement


QUESTION = "amber spindle"
SOURCES = {
    "a": (1, "May user: ", "amber spindle A"),
    "b": (2, "June user: ", "amber spindle B"),
    "c": (3, "July user: ", "amber spindle C"),
    "d": (4, "April user: ", "amber spindle D"),
}


def _whole(mid, sources=SOURCES):
    version, header, body = sources[mid]
    return f"[{mid}@v{version}] {header}{body}"


def _check_whole(result, expected):
    text = "\n".join(_whole(mid) for mid in expected)
    assert result["ids"] == expected
    assert result["offsets"] == []
    assert result["context"] == text
    assert result["tokens"] == len(text)


@pytest.mark.parametrize("kwargs", [{"keep": -1}, {"limit": -1}])
def test_protected_order_rejects_negative_bounds(kwargs):
    with pytest.raises(ValueError):
        protected_order([], [], **kwargs)


def test_protection_slices_before_authorization_and_deduplication():
    direct = ["denied", "d", "d", "c", "b"]
    ranked = ["a", "a", "b", "c", "d", "b"]
    assert protected_order(direct, ranked) == ["d", "c", "a", "b"]
    assert protected_order(direct, []) == []


def test_protected_order_respects_limit_even_inside_protected_prefix():
    direct = ["c", "b", "a"]
    ranked = ["a", "b", "c"]
    assert protected_order(direct, ranked, keep=0) == ["a", "b", "c"]
    assert protected_order(direct, ranked, limit=1) == ["c"]
    assert protected_order(direct, ranked, limit=0) == []
    assert protected_order([], list("abcdefghijkl")) == list("abcdefghij")


@pytest.mark.parametrize("kwargs", [{"max_parts": -1}, {"k": -1}])
def test_supplement_rejects_negative_bounds(kwargs):
    with pytest.raises(ValueError):
        supplement(QUESTION, SOURCES, [], 1000, len, **kwargs)


def test_supplement_rejects_negative_budget():
    with pytest.raises(ValueError):
        supplement(QUESTION, SOURCES, [], -1, len)


def test_duplicate_selected_ids_are_invalid():
    with pytest.raises(ValueError):
        supplement(QUESTION, SOURCES, ["c", "c"], 1000, len)


def test_initial_context_over_budget_is_not_trimmed():
    budget = len(_whole("c") + "\n" + _whole("a")) - 1
    with pytest.raises(ValueError):
        supplement(QUESTION, SOURCES, ["c", "a"], budget, len)


@pytest.mark.parametrize("k", [0, 1, 2])
def test_at_or_above_k_preserves_all_originals_in_selected_order(k):
    result = supplement(QUESTION, SOURCES, ["c", "a"], 1000, len, k=k)
    _check_whole(result, ["c", "a"])


def test_only_one_remaining_source_slot():
    result = supplement(QUESTION, SOURCES, ["c", "a"], 1000, len, k=3)
    ids = result["ids"]
    assert len(ids) == 3
    assert ids[:2] == ["c", "a"]
    assert ids[2] in {"b", "d"}
    _check_whole(result, ids)


def test_zero_budget_adds_nothing():
    _check_whole(supplement(QUESTION, SOURCES, [], 0, len), [])


def test_no_remaining_budget_never_displaces_originals():
    budget = len(_whole("c") + "\n" + _whole("a"))
    result = supplement(QUESTION, SOURCES, ["c", "a"], budget, len)
    _check_whole(result, ["c", "a"])


def test_exact_fit_uses_whole_message_with_nonadditive_counter():
    def count(text):
        return len(text) + (17 if text else 0)

    body = "plain cotton. " * 80 + QUESTION + ". " + "blue linen. " * 80
    sources = {"a": (5, "May user: ", body), "c": SOURCES["c"]}
    text = _whole("c") + "\n" + _whole("a", sources)
    result = supplement(QUESTION, sources, ["c"], count(text), count)
    assert result["ids"] == ["c", "a"]
    assert result["offsets"] == []
    assert result["context"] == text
    assert result["tokens"] == count(text)


@pytest.mark.parametrize("max_parts", [0, 1, 3])
def test_each_fragment_has_its_own_exact_python_slice_citation(max_parts):
    def count(text):
        return len(text) + 13 * text.count("\n")

    body = "".join(
        f"序号{i} 🧵 " + ("amber spindle" if i in (20, 100, 180) else "plain cotton") + ". "
        for i in range(200)
    )
    sources = {"long": (7, "March user: ", body), "c": SOURCES["c"]}
    budget = 900
    original = _whole("c")
    assert count(original + "\n" + _whole("long", sources)) > budget
    result = supplement(
        QUESTION, sources, ["c"], budget, count, max_parts=max_parts, k=2
    )
    offsets = result["offsets"]
    assert len(offsets) <= max_parts
    if max_parts:
        assert offsets
        assert result["ids"] == ["c", "long"]
    else:
        assert result["ids"] == ["c"]

    lines = [original]
    for part in offsets:
        assert part["id"] == "long"
        assert part["version"] == 7
        assert isinstance(part["length"], int) and part["length"] > 0
        lo, hi = part["start"], part["end"]
        assert 0 <= lo < hi <= len(body)
        lines.append(f"March user: [long@v7:{lo}-{hi}] {body[lo:hi]}")
    assert result["context"] == "\n".join(lines)
    assert result["tokens"] == count(result["context"]) <= budget
