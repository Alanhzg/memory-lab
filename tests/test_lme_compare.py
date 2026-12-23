import json

import pytest

from evaluation.lme_compare import compare, compare_runs
from memory_lab.telemetry.files import digest, write_json, write_rows


def row(task, pool, ids, budget=256):
    return dict(task_id=task, stage='message', method='fixed', budget=budget,
                pool=pool, ids=ids, tokens=len(ids))


def gold(task, turns):
    return dict(task_id=task, question_id='item-' + task, turns=turns, category='example')


def test_reused_ids_across_tasks_and_budgets_are_not_collapsed_or_counted_twice():
    answers = [gold('a', ['v']), gold('b', ['v']), gold('c', [])]
    a = [row(t, p, p, b) for t, p in [('a', ['v']), ('b', []), ('c', [])] for b in [256, 512]]
    b = [row(t, p, [], n) for t, p in [('c', []), ('b', ['v']), ('a', [])] for n in [512, 256]]
    result = compare(a, b, answers)
    assert json.loads(json.dumps(result)) == result
    pool = result['pool']
    assert pool['n'] == pool['total'] == 2
    assert pool['wins'] == ['b'] and pool['losses'] == ['a']
    assert pool['recovered'] == pool['displaced'] == 1
    assert pool['before'] == pool['after'] == dict(complete=1, hits=1)
    assert len(result['selections']) == 2
    for group in result['selections']:
        assert group['wins'] == [] and group['losses'] == ['a']
        assert group['details'][0]['displaced'] == ['v']
        assert group['details'][1]['missing_after'] == ['v']


@pytest.mark.parametrize('bad', [dict(ids=['outside']), dict(tokens=257), dict(tokens=-1),
                                  dict(ids=['v', 'v']), dict(pool=['v', 'v']), dict(budget=512),
                                  dict(method='gap'), dict(task_id='z'), dict(pool=list('abcdefghijkl'))])
def test_compare_rejects_mismatched_or_invalid_inputs(bad):
    good = row('a', ['v'], ['v'])
    with pytest.raises(ValueError):
        compare([good], [dict(good, **bad)], [gold('a', ['v'])])


def test_compare_rejects_incomplete_or_inconsistent_matrices():
    a, b = row('a', ['v'], []), row('b', ['v'], [])
    for rows in ([a], [a, a, b], [a, b, dict(a, method='gap')],
                 [a, b, dict(a, method='gap', pool=['x']), dict(b, method='gap')]):
        with pytest.raises(ValueError):
            compare(rows, rows, [gold('a', ['v']), gold('b', ['v'])])


def test_compare_runs_checks_inputs_before_computing_pairs(tmp_path):
    base, change = tmp_path / 'base', tmp_path / 'change'
    for folder, route in ((base, 'hybrid'), (change, 'session_guarded')):
        folder.mkdir()
        answer = gold('a', ['v'])
        write_rows(folder/'gold.jsonl', [answer])
        write_rows(folder/'trace.jsonl', [row('a', ['v'], ['v'])])
        write_json(folder/'split.json', [{k:v for k,v in answer.items() if k != 'turns'}])
        meta = dict(status='complete', data_sha256='same', model_digest='same',
                    trace_sha256=digest(folder/'trace.jsonl'), split_sha256=digest(folder/'split.json'),
                    config=dict(recall=route, strategies=['fixed'], budgets=[256], k=4))
        write_json(folder/'manifest.json', meta)
    assert compare_runs(base, change)['pool']['recovered'] == 0
    write_json(change/'manifest.json', dict(meta, model_digest='other'))
    with pytest.raises(ValueError, match='matching'):
        compare_runs(base, change)
    write_json(change/'manifest.json', meta)
    write_rows(change/'trace.jsonl', [])
    with pytest.raises(ValueError, match='Changed'):
        compare_runs(base, change)


def test_paired_vector_runs_must_use_the_same_snapshot(tmp_path):
    before, after = tmp_path/'a', tmp_path/'b'
    for path, mode in [(before, 'dense'), (after, 'hybrid_interleave')]:
        path.mkdir()
        item = gold('q', ['a'])
        write_rows(path/'gold.jsonl', [item])
        write_rows(path/'trace.jsonl', [row('q', ['a'], ['a'])])
        write_json(path/'split.json', [{k:v for k,v in item.items() if k != 'turns'}])
        data = dict(status='complete', data_sha256='data', model_digest='labeler',
                    trace_sha256=digest(path/'trace.jsonl'), split_sha256=digest(path/'split.json'),
                    config=dict(recall=mode, strategies=['fixed'], budgets=[256]),
                    embedding_index=dict(config={'model': 'test'}, trace_sha256='shared'))
        write_json(path/'manifest.json', data)
    assert compare_runs(before, after)['pool']['after']['complete'] == 1
    data['embedding_index']['trace_sha256'] = 'different'
    write_json(after/'manifest.json', data)
    with pytest.raises(ValueError, match='Different embedding snapshots'):
        compare_runs(before, after)
    del data['embedding_index']
    write_json(after/'manifest.json', data)
    with pytest.raises(ValueError, match='Missing embedding provenance'):
        compare_runs(before, after)
