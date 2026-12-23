"""Capacity is a post-hoc feasibility check, never an online score."""
import pytest

from evaluation.p23_capacity import fit


def row(*ids, budget=6):
    return dict(task_id='t', method='whole', ids=list(ids), whole=list(ids), offsets=[],
                budget=budget, tokens=len('\n'.join(TEXT[k] for k in ids)))


TEXT = {'a':'AA', 'b':'B', 'c':'CC', 'd':'DDDD', 'e':'EE'}


@pytest.mark.parametrize('need,cap,reason', [
    ({'a'}, 1, 'complete'), ({'a','b'}, 2, 'fits'), ({'c'}, 1, 'slots'),
    ({'d'}, 2, 'budget'), ({'d'}, 1, 'slots_and_budget'), ({'e'}, 4, 'outside_coarse')])
def test_capacity_reasons_are_distinct(need, cap, reason):
    result = fit(row('a'), ['a','b','c','d'], need, TEXT, len, cap)
    assert result['reason'] == reason
    if reason == 'outside_coarse':
        assert result['append_tokens'] is None and result['replacement_tokens'] is None
    if reason == 'budget':
        assert result['append_tokens'] == 7 and result['replacement_tokens'] == 4


def test_counts_assembled_context_in_each_order_without_moving_anchor():
    def count(s):
        return len(s) + (10 if 'B\nCC' in s else 0)
    result = fit(row('a',budget=7), TEXT, {'b','c'}, TEXT, count, 3)
    assert result['append_tokens'] == 7 and result['replacement_tokens'] == 4
    assert result['reason'] == 'fits'


def test_reject_inconsistent_or_clipped_anchors():
    for change in (dict(tokens=0),dict(ids=[]),dict(offsets=[{}]),dict(method='multi')):
        with pytest.raises(ValueError):
            fit(dict(row('a'), **change), TEXT, {'c'}, TEXT, len, 2)
    with pytest.raises(ValueError):
        fit(row('a'), ['b'], {'b'}, TEXT, len, 2)
