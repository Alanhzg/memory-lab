"""In-memory audit cases; no run, dataset or review files are needed."""
from hashlib import sha256
import json
from unittest.mock import Mock

import pytest

from evaluation.p23 import SHA, aggregate, assess, read_decisions, reconstruct


SOURCES = {'a': (1, 'A: ', 'red'), 'b': (2, 'B: ', 'sunredrise')}
ANCHORS = ['a']
CFG = {'k': 2, 'max_parts': {'parts': 2}}
CITATIONS = 'B: [b@v2:0-3] sun\nB: [b@v2:6-10] rise'
CONTEXT = '[a@v1] A: red\n' + CITATIONS


def fingerprint(text):
    return sha256(text.encode()).hexdigest()


@pytest.fixture
def row():
    return dict(task_id='t', method='parts', tokens=12, budget=20,
                ids=['a', 'b'], pool=['a', 'b'], whole=['a'], overflow=['b'],
                offsets=[dict(id='b', version=2, length=10, start=0, end=3),
                         dict(id='b', version=2, length=10, start=6, end=10)],
                context_sha256=fingerprint(CONTEXT))


def test_independent_citations_for_one_source(row):
    visible, ranges, text = reconstruct(row, SOURCES, ANCHORS, 2, 2)
    assert text == CONTEXT
    assert visible == {'a': ['red'], 'b': ['sun', 'rise']}
    assert ranges == {'b': [(0, 3), (6, 10)]}
    result = assess(row, SOURCES, {'b': ['sun', 'rise']}, ANCHORS, CFG)
    assert result['verified'] and result['multipart'] and result['supplemented']
    assert result['hits'] == result['total'] == 2


def test_gap_cannot_create_a_quote(row):
    # The genuine quote exists later in the body, outside both displayed slices.
    sources = {**SOURCES, 'b': (2, 'B: ', 'sunredrise sunrise')}
    for offset in row['offsets']:
        offset['length'] = len(sources['b'][2])
    result = assess(row, sources, {'b': ['sunrise']}, ANCHORS, CFG)
    assert not result['verified'] and result['hits'] == 0
    assert result['missing'] == [['b', 0]]


def test_same_quote_in_wrong_source(row):
    result = assess(row, SOURCES, {'a': ['red'], 'b': ['red']}, ANCHORS, CFG)
    assert result['id_complete'] and not result['verified']
    assert result['hits'] == 1 and result['missing'] == [['b', 0]]


@pytest.mark.parametrize('change', [dict(start=-1), dict(end=0), dict(end=11),
                                    dict(end=7), dict(version=1), dict(length=9)])
def test_invalid_or_overlapping_offsets(row, change):
    row['offsets'][0].update(change)
    with pytest.raises(ValueError, match='Invalid citation'):
        reconstruct(row, SOURCES, ANCHORS, 2, 2)


@pytest.mark.parametrize('tamper', ['offset', 'body', 'hash'])
def test_context_fingerprint(row, tamper):
    sources = SOURCES.copy()
    if tamper == 'offset':
        row['offsets'][0]['start'] = 1
    elif tamper == 'body':
        sources['b'] = (2, 'B: ', 'runredrise')
    else:
        row['context_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='Context fingerprint mismatch'):
        reconstruct(row, sources, ANCHORS, 2, 2)


def test_removed_anchor_even_with_recomputed_hash(row):
    row.update(ids=['b'], whole=[], context_sha256=fingerprint(CITATIONS))
    with pytest.raises(ValueError, match='Invalid anchors'):
        reconstruct(row, SOURCES, ANCHORS, 2, 2)


def decisions(rows, digest=SHA):
    path = Mock()
    path.read_bytes.return_value = json.dumps(dict(data_sha256=digest, rows=rows)).encode()
    return read_decisions(path)


def review(retained=True):
    return ['t', 'b', 2, 10, [[0, 3], [6, 10]], retained, 'checked']


@pytest.mark.parametrize('retained', [True, False])
def test_source_labels_count_reviewed_group_once(row, retained):
    checks = decisions([review(retained)])
    key = ('t', 'b', 2, 10, ((0, 3), (6, 10)))
    assert checks == {key: retained}
    result = assess(row, SOURCES, {'a', 'b'}, ANCHORS, CFG, checks)
    assert result['reviewed'] == [key]
    assert result['verified'] is retained
    assert result['total'] == 2 and result['hits'] == 1 + int(retained)
    assert result['missing'] == ([] if retained else ['b'])


@pytest.mark.parametrize('ranges', [None, [[0, 3]], [[0, 3], [5, 10]]])
def test_missing_or_unrelated_review(row, ranges):
    entry = review()
    entry[4] = ranges
    checks = decisions([] if ranges is None else [entry])
    with pytest.raises(ValueError, match='Unreviewed necessary excerpt'):
        assess(row, SOURCES, {'b'}, ANCHORS, CFG, checks)


def test_review_provenance_and_duplicates():
    with pytest.raises(ValueError, match='different data'):
        decisions([review()], digest='other')
    with pytest.raises(ValueError, match='Invalid span review'):
        decisions([review(), review(False)])


@pytest.mark.parametrize('index,value', [(4, []), (5, 1), (6, '')])
def test_invalid_review(index, value):
    entry = review()
    entry[index] = value
    with pytest.raises(ValueError, match='Invalid span review'):
        decisions([entry])


def test_aggregate_task_and_item_denominators(row):
    full = assess(row, SOURCES, {'a': ['red']}, ANCHORS, CFG)
    partial = assess(dict(row, task_id='u', tokens=16), SOURCES,
                     {'b': ['sun', 'red', 'rise']}, ANCHORS, CFG)
    other = assess(dict(row, budget=30), SOURCES, {'a': ['red']}, ANCHORS, CFG)
    group, separate = aggregate([other, full, partial])
    assert separate['budget'] == 30 and separate['n'] == 1
    assert group['budget'] == 20 and group['mean_tokens'] == 14
    assert (group['verified'], group['n']) == (1, 2)
    assert (group['hits'], group['total']) == (3, 4)
    assert group['mean_coverage'] == pytest.approx((1 + 2 / 3) / 2)
