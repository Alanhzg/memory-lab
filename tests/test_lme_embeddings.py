from contextlib import closing
from copy import deepcopy
import sqlite3
from unittest.mock import Mock

import pytest

from evaluation.longmemeval import SHA
from experiments.lme_embeddings import SETTINGS, checked_order, load_orders, scope_input
from experiments.longmemeval import rank, run
from memory_lab.adapters.bge import DIM, Encoder, offline_bge
from memory_lab.memory.store import revoke
from memory_lab.retrieval.semantic import dense_rank
from memory_lab.telemetry.files import digest, write_json, write_rows


def case():
    task = dict(task_id='scope', query='Automobile repair?', date='May', sessions=[
        dict(id='s', date='April', messages=[
            dict(id='s.0', role='user', content='Automobile insurance.'),
            dict(id='s.1', role='user', content='A mechanic on Oak Lane.'),
            dict(id='s.2', role='assistant', content='   ')])])
    key, _ = scope_input(task)
    return task, dict(task_id='scope', scope_sha256=key, ids=['s.1', 's.0'])


def test_local_order_only_applies_to_its_own_content_and_scope():
    task, row = case()
    assert checked_order(task, row) == ['s.1', 's.0']
    changed = deepcopy(task)
    changed['sessions'][0]['messages'][0]['content'] = 'Changed'
    for other in (dict(task, task_id='other'), dict(task, query='Which insurer?'), changed):
        with pytest.raises(ValueError):
            checked_order(other, row)
    for ids in (['s.1'], ['s.1', 's.1'], ['s.1', 'outside']):
        with pytest.raises(ValueError):
            checked_order(task, dict(row, ids=ids))


@pytest.mark.parametrize('mode', ['dense', 'bm25_dense', 'hybrid_dense', 'bm25_dense_layers', 'hybrid_interleave'])
def test_retrieval_after_authorization_does_not_reuse_revoked_rankings(mode):
    task, row = case()
    with closing(sqlite3.connect(':memory:')) as db:
        def retrieve():
            return rank(db, task, vector_mode=mode, vector_row=row)[1]
        pool = retrieve()
        assert pool == retrieve()
        assert {x[0] for x in pool} == {'s.0', 's.1'}
        if mode == 'dense':
            assert pool[0] == ('s.1', 1, 'April user: A mechanic on Oak Lane.')
        revoke(db, dict(user='scope', project='longmemeval'), 's')
        with pytest.raises(ValueError, match='Incomplete history'):
            retrieve()


def test_chunking_retains_tail_and_max_score_once_per_message():
    text = 'first ' * 190 + 'mechanic'
    encoder = Encoder(Mock(count=len))
    pieces = list(encoder.chunks(text))
    assert len(pieces) > 1 and ''.join(pieces) == text and all(len(t) <= 500 for t in pieces)
    def embed(texts):
        return [[1., 0.] if t.endswith(('mechanic', 'repair?')) else [0., 1.] for t in texts]
    assert dense_rank('repair?', {'a': 'other', 'b': text}, embed, chunks=encoder.chunks) == ['b', 'a']


def test_batch_reorders_index_and_rejects_missing_invalid_or_duplicate_vectors():
    api = Mock()
    encoder = Encoder(api)
    one = dict(index=0, embedding=[1.0]*DIM)
    two = dict(index=1, embedding=[2.0]*DIM)
    api.post.return_value = dict(data=[two, one], usage=dict(prompt_tokens=7))
    assert encoder.encode(['a', 'b']) == [one['embedding'], two['embedding']]
    for data in ([one], [one, one], [one, dict(two, embedding=[1])]):
        api.post.return_value['data'] = data
        with pytest.raises(ValueError):
            encoder.encode(['a', 'b'])


def test_snapshot_rejects_changed_trace_split_and_wrong_weights(tmp_path):
    task, row = case()
    split = [dict(task_id=task['task_id'])]
    trace = tmp_path/'trace.jsonl'
    write_rows(trace, [row]); write_json(tmp_path/'split.json', split)
    meta = dict(config=SETTINGS, status='complete', data_sha256=SHA,
                trace_sha256=digest(trace), split_sha256=digest(tmp_path/'split.json'))
    write_json(tmp_path/'manifest.json', meta)
    assert load_orders(tmp_path, split)[0]['scope'] == row
    with pytest.raises(ValueError):
        load_orders(tmp_path, [])
    write_rows(trace, [])
    with pytest.raises(ValueError):
        load_orders(tmp_path, split)
    with pytest.raises(ValueError, match='weights'):
        with offline_bge(trace):
            pytest.fail('Must not run an unverified model')


def test_cli_refuses_missing_or_unused_rank_snapshot(tmp_path):
    with pytest.raises(ValueError, match='snapshot'):
        run(tmp_path, recall='dense')
    with pytest.raises(ValueError, match='snapshot'):
        run(tmp_path, recall='hybrid', embeddings=tmp_path)


def test_alternation_preserves_order_skips_duplicates_and_drains_shorter_route():
    from memory_lab.retrieval.semantic import interleave
    assert interleave([], ['a', 'b', 'c'], limit=2) == ['a', 'b']
    assert interleave(['a', 'b', 'c'], ['a', 'x', 'b', 'z']) == ['a', 'x', 'b', 'z', 'c']
    assert interleave(['a'], ['a'], limit=1) == ['a']
    assert interleave(['a'], ['b'], limit=0) == []
    assert interleave([], []) == []
