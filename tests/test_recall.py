import sqlite3
from contextlib import closing

import pytest

from experiments.longmemeval import rank
from memory_lab.memory.store import revoke
from memory_lab.retrieval.recall import rerank_messages


def history():
    return [dict(id='A', date='yesterday', messages=[
        dict(id='A.1', role='user', content='I picked seven.'),
        dict(id='A.2', role='assistant', content='Seven for the pottery workshop, got it.')]),
        dict(id='B', date='yesterday', messages=[
        dict(id='B.1', role='user', content='No connection.'),
        dict(id='B.2', role='assistant', content='Other pottery workshop locations.')])]


def test_neighbor_recall_without_crossing_sessions_or_scopes():
    sessions = history()
    hits = [('unavailable', 9), ('A.2', 2), ('A.2', 1)]
    context = [('A', 3), ('B', 1)]
    args = ('What time did I pick for the pottery workshop?', sessions, context, hits)
    assert set(rerank_messages(*args)) == {'A.1', 'A.2'}
    assert rerank_messages(*args, limit=1) == rerank_messages(*args)[:1]
    assert rerank_messages(*args, limit=0) == []
    assert rerank_messages('pottery', sessions, context, []) == []
    assert rerank_messages(' ', sessions, context, hits) == []
    assert rerank_messages('pottery', [], context, hits) == []
    with pytest.raises(ValueError):
        rerank_messages('pottery', sessions*2, context, hits)


def test_direct_match_not_gated_by_top_sessions():
    ranked = rerank_messages('What did you suggest?', history(), [('B', 1)], [('A.2', 1)])
    assert ranked == ['A.2']


def test_hybrid_uses_authorized_storage_and_is_repeatable():
    with closing(sqlite3.connect(':memory:')) as db:
        task = dict(task_id='scope', query='What pottery workshop did I choose?', sessions=history())
        first = rank(db, task, hybrid=True)
        assert first[1] and first[1] == rank(db, task, hybrid=True)[1]
        assert first[0][1]['ids'] == rank(db, task)[0][1]['ids']
        revoke(db, dict(user='scope', project='longmemeval'), 'A')
        with pytest.raises(ValueError, match='Incomplete history'):
            rank(db, task, hybrid=True)
