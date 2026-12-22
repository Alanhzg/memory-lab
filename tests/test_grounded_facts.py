import json
from unittest.mock import Mock

import pytest

from experiments.longmemeval import annotate, label_pool, TruncatedResponse
from memory_lab.adapters.local import Local
from memory_lab.retrieval.budget import select
from memory_lab.retrieval.facts import grounded_groups, inputs, preview


TASK = dict(task_id='check', query='Which hall for the pottery class?', date='May')
POOL = [('a', 1, 'April user: Meet at Falcon Hall.'), ('b', 1, 'April user: Funding: 112.')]


def reply(content, stop='stop'):
    return dict(content=content, tokens_evaluated=100, tokens_predicted=20, stop_type=stop)


def test_preview_keeps_late_evidence_and_role_without_inventing_text():
    body = 'begin ' * 200 + 'The pottery class moved to Falcon Hall.'
    msg = inputs(TASK, [('id', 1, 'April user: ' + body)], {'pottery', 'class'}, 100)['messages']['1']
    assert msg['source'] == 'April user'
    assert 'Falcon Hall' in msg['body'] and len(msg['body']) == 100 and msg['body'] in body
    assert preview(body, set(), 60) == body[:60]
    assert preview('verylongword x', {'verylongword', 'x'}, 4) == 'rd x'


def test_filter_cannot_invent_quote_or_use_header_and_preserves_distinct_groups():
    messages = inputs(TASK, POOL, set(), 600)['messages']
    groups, stats = grounded_groups({'facts': [
        dict(quote='Falcon Hall', ids=['2', '1']), dict(quote='Falcon Hall', ids=['1', '2']),
        dict(quote='April user', ids=['2']), dict(quote='12', ids=['2']),
        dict(quote='112', ids=['2']), dict(quote='unsaid', ids=['123']),
        dict(quote='  ', ids=['1'])]}, messages)
    assert groups == [['1'], ['2']]
    # Before quote validation the pair repeats once, and the singleton {2} twice.
    assert stats['repeated_raw'] == 3
    assert stats['merged_groups'] == stats['malformed_groups'] == 1
    assert stats['unsupported_refs'] == 5
    assert grounded_groups({'facts': []}, messages)[0] == []
    with pytest.raises(ValueError):
        grounded_groups({'facts': 'not a list'}, messages)


@pytest.mark.parametrize('failure', [reply('not json'), reply('{}'), TimeoutError(), reply('{}', 'limit')])
def test_invalid_model_never_blocks_fallback(failure):
    api = Local(0, 'stub')
    api.post = Mock(side_effect=[failure, failure])
    meta = {}
    labels, fields = label_pool(api, TASK, POOL, len, meta, optimized=True)
    assert not fields and meta['annotation_errors']
    assert select(POOL, labels, 'gap_safe', 4, 120, len) == select(POOL, labels, 'fixed', 4, 120, len)
    assert api.calls == (2 if meta.get('retries') else 1)


def test_real_shape_retry_and_legacy_mode():
    api = Local(0, 'stub')
    valid = json.dumps({'facts': [dict(quote='Falcon Hall', ids=['1'])]})
    api.post = Mock(side_effect=[reply('cut', 'limit'), reply(valid), reply('{"facts":[["1"]]}')])
    meta = {}
    labels, fields = label_pool(api, TASK, POOL, len, meta, optimized=True)
    assert api.calls == 2 and meta['retries'][0]['outcome'] == 'ok'
    assert labels['a']['fields'] == fields == ['0'] and labels['b']['fields'] == []
    assert annotate(api, TASK, POOL, count=len) == [['1']]
    assert 'VERBATIM' not in api.post.call_args.args[1]['prompt']
    api.post = Mock(return_value=reply('cut', 'length'))
    with pytest.raises(TruncatedResponse):
        label_pool(api, TASK, POOL, len, {}, optimized=False)


def test_count_failure_is_not_mistaken_for_an_annotation_failure():
    with pytest.raises(RuntimeError, match='tokenizer'):
        label_pool(Local(0, 'stub'), TASK, POOL, Mock(side_effect=RuntimeError('tokenizer')), {}, optimized=True)
