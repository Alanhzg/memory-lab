from contextlib import closing
import sqlite3

import pytest

from experiments.longmemeval import bm25, rank, terms
from memory_lab.memory.store import revoke
from memory_lab.retrieval.session_recall import second_pass


def session(sid, *rows):
    return dict(id=sid, date='March', messages=[dict(id=f'{sid}.{i}', role=role, content=text)
                                               for i, (role, text) in enumerate(rows)])


def test_pair_search_finds_a_short_answer_without_changing_direct_prefix():
    history = [session('a', ('user', 'Seven.'), ('assistant', 'Pottery class confirmed.')),
               session('b', *(('user', f'unrelated {i}') for i in range(10)))]
    original = [f'b.{i}' for i in range(10)]
    question = 'When is my pottery class?'
    with closing(sqlite3.connect(':memory:')) as db:
        def search(rows):
            assert all(k.startswith('a.') for k, _ in rows)
            return bm25(db, rows, terms(question))
        result = second_pass(question, history, [('a', 1)], original, search)
        assert result[:4] == original[:4] and 'a.0' in result
        assert len(set(result)) == len(result) == 10
        assert second_pass(question, history, [('a', 1)], original, search) == result
        assert second_pass(question, history, [('a', 1)], original, search, limit=2) == original[:2]
        assert second_pass(question, history, [('a', 1)], [], search, limit=0) == []
        assert not db.execute("SELECT name FROM sqlite_temp_master WHERE name='idx'").fetchall()


def test_no_cross_session_pair_no_unauthorized_or_blank_turn():
    history = [session('x', ('user', 'Short reply.')), session('y', ('assistant', 'Coffee advice.'),
                                                              ('user', ' '))]
    def search(rows):
        assert all(not ('reply' in v and 'Coffee' in v) for _, v in rows)
        return [('outside', 50), ('y.1', 7), ('y.0', 3), ('y.0', 1)]
    got = second_pass('coffee', history, [('bad', 5), ('x', 3), ('y', 2)], ['outside'], search)
    assert got == ['y.0']
    with pytest.raises(ValueError, match='Duplicate'):
        second_pass('coffee', history * 2, [], [], search)


def test_empty_recall_and_scope_limits():
    history = [session(str(i), ('user', str(i))) for i in range(12)]
    def none(rows):
        assert len(rows) == 10 and all(int(body) < 10 for _, body in rows)
        return []
    direct = ['11.0', '10.0']
    hits = [(str(i), 1) for i in range(12)]
    assert second_pass('item', history, hits, direct, none) == direct
    assert second_pass('item', history, [], direct, none) == direct
    assert second_pass('item', history, hits, [], none) == []


@pytest.mark.parametrize('mode', ['session', 'session_guarded'])
def test_integration_storage_and_direct_path_unchanged(mode):
    task = dict(task_id='local', query='How is my kiln?', sessions=[
        session('a', ('user', 'It cracked.'), ('assistant', 'Sorry about the kiln.')),
        session('b', ('user', 'I bought a kiln yesterday.'))])
    with closing(sqlite3.connect(':memory:')) as db:
        before = rank(db, task, hybrid=True)
        got = rank(db, task, session_search=mode)
        assert got[1][:len(before[1])] == before[1]
        assert got[0][1]['ids'] == before[0][1]['ids']
        assert rank(db, task, hybrid=True)[1] == before[1]
        assert all('Sorry' not in text for k, _, text in got[1] if k == 'a.0')
        revoke(db, dict(user='local', project='longmemeval'), 'a')
        with pytest.raises(ValueError, match='Incomplete history'):
            rank(db, task, session_search=mode)


def test_guarded_weak_alternative_keeps_direct_ranking():
    history = [session('s', *(('user', f'item {i}') for i in range(8)))]
    direct = [f's.{i}' for i in range(6)]
    def search(rows):
        return [(mid, 1) for mid, _ in rows]
    assert second_pass('item', history, [('s', 1)], direct, search, limit=6, guarded=True) == direct


def test_guarded_replaces_only_weaker_in_scope_tail_and_keeps_order():
    history = [session('s', *(('user', f'item {i}') for i in range(8))),
               session('out', ('user', 'wholly independent direct signal'))]
    direct = [f's.{i}' for i in range(6)] + ['out.0']
    def search(rows):
        return [('s.6', 3), ('s.4', 1)]
    got = second_pass('item', history, [('s', 1)], direct, search, limit=7, guarded=True)
    assert got == direct[:5] + ['s.6', 'out.0']
    assert second_pass('item', history, [('s', 1)], direct, search, limit=8, guarded=True) == direct + ['s.6']
