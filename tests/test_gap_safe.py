from memory_lab.retrieval.budget import select


def test_gap_safe_with_empty_labels_matches_fixed_order():
    pool = (("a", 1, "甲"), ("b", 1, "乙"), ("c", 1, "丙"))
    labels = {rid: dict(fields=[], group=rid) for rid, _, _ in pool}

    assert select(pool, labels, "gap_safe", 3, 100, len) == select(
        pool, labels, "fixed", 3, 100, len
    )


def test_gap_safe_falls_back_to_fixed_order_after_gains_are_exhausted():
    pool = (("a", 1, "无增益"), ("b", 1, "甲"), ("c", 1, "重复"))
    labels = {
        "a": dict(fields=[], group="a"),
        "b": dict(fields=["甲"], group="b"),
        "c": dict(fields=["甲"], group="c"),
    }

    assert select(pool, labels, "fixed", 3, 100, len)[0] == ["a", "b", "c"]
    assert select(pool, labels, "gap_safe", 3, 100, len)[0] == ["b", "a", "c"]


def test_gain_has_no_k_cap_and_backfill_stops_at_k():
    pool = [(key, 1, key) for key in 'abcdef']
    labels = {key: dict(fields=[key] if key != 'f' else [], group=key) for key, _, _ in pool}
    for strategy in ('gap', 'gap_safe'):
        assert select(pool, labels, strategy, 2, 200, len)[0] == list('abcde')
    assert select(pool, labels, 'fixed', 2, 200, len)[0] == list('ab')
    for info in labels.values():
        info['fields'] = ['one']
    assert select(pool, labels, 'gap', 2, 200, len)[0] == ['a']
    assert select(pool, labels, 'gap_safe', 2, 200, len)[0] == ['a', 'b']


def test_backfill_skips_too_large_and_measures_whole_context(tmp_path):
    from memory_lab.telemetry.events import Recorder
    from memory_lab.telemetry.files import read_rows
    pool = [('a', 3, 'a'), ('b', 1, 'b' * 80), ('c', 2, 'c'), ('d', 4, 'd')]
    labels = {key: dict(fields=[key] if key in 'ab' else [], group=key) for key, _, _ in pool}
    def count(text):
        return len(text) + 3 * text.count('\n')
    limit = count('[a@v3] a\n[c@v2] c')
    with Recorder(tmp_path):
        result = select(pool, labels, 'gap_safe', 4, limit, count)
    assert result == (['a', 'c'], limit)
    events = {e['operation']: e['data'] for e in read_rows(tmp_path / 'events.jsonl')}
    assert events['selection.fallback']['reason'] == 'no_fit'
    assert events['selection.backfill']['ids'] == ['c']
    assert select(pool, labels, 'gap_safe', 4, 0, count) == ([], 0)
    assert select([], {}, 'gap_safe', 4, limit, count) == ([], 0)
