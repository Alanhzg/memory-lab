import json
from unittest.mock import Mock

import pytest

from experiments.p24 import parse_proposal, propose
from memory_lab.retrieval.reselect import coverage_decision, context, weak_replacements


OLD = 'The library sent several notices about parking.'
NEW = 'The pottery workshop starts at the plaza at noon.'
POOL = [('notice',1,OLD),('map',1,'The workshop is about pottery.'),('time',2,NEW)]
LABELS = {'notice':dict(fields=[]), 'map':dict(fields=['topic'])}
Q = 'When does the pottery workshop start at the plaza?'


def test_verified_quote_only_from_displayed_choice_and_not_the_header():
    a = {'A1':dict(key='notice')}
    b = {'B1':dict(key='time',body=NEW,source='May user: ')}
    data = dict(drop='A1',offers=[dict(id='B1',quote='at the plaza at noon')])
    assert parse_proposal(json.dumps(data),a,b) == ([('time','at the plaza at noon')], 'notice')
    for invalid in (dict(data,drop='B1'),dict(data,offers=[dict(id='B1',quote='May user')]),
                    dict(data,offers=[dict(id='B3',quote=NEW)]),dict(data,offers=data['offers']*3),
                    dict(data,unexpected=True),[],None):
        with pytest.raises(ValueError):
            parse_proposal(json.dumps(invalid),a,b)


def test_reviewer_failure_cannot_authorize_edit():
    task = dict(query=Q,date='May')
    for response in (TimeoutError(), {'content':'not JSON','tokens_evaluated':5,'tokens_predicted':9},
                     {'content':'{}','tokens_evaluated':5,'tokens_predicted':9,'stop_type':'limit'}):
        api = Mock(calls=0, usage=[], count=lambda text: 10)
        if isinstance(response, Exception):
            api.post.side_effect = response
        else:
            api.post.return_value = response
        offers,drop,reason = propose(api,task,POOL,['notice'],['time'],dict(review_calls=0))
        assert not offers and drop is None and reason != 'proposed'
        assert api.calls == 1
    api = Mock(calls=0, count=lambda text: 5000)
    assert propose(api,task,POOL,['notice'],['time'],{}) == ([],None,'input_limit')
    api.post.assert_not_called()


def test_coverage_swap_requires_positive_gain_and_budget():
    anchors = ['notice','map']
    result = coverage_decision(Q,POOL,anchors,LABELS,[('time',NEW)],500,len,k=2)
    assert result['ids'] == ['map','time'] and result['action']=='swap'
    assert result['tokens'] == len(context(POOL, result['ids']))
    assert result['basis']['new_query_terms'] > 0
    assert coverage_decision(Q,POOL,anchors,LABELS,[('time',NEW)],500,len,k=2,
                             pinned=['notice'])['action']=='keep'
    exact = len(context(POOL, ['map','time']))
    assert len(context(POOL, anchors)) <= exact
    assert coverage_decision(Q,POOL,anchors,LABELS,[('time',NEW)],exact,len,k=2)['action']=='swap'
    larger = [*POOL[:-1], ('time',12,NEW+' Extra detail.')]
    assert len(context(larger, ['map','time'])) > exact
    assert coverage_decision(Q,larger,anchors,LABELS,[('time',NEW)],exact,len,k=2)['action']=='keep'


@pytest.mark.parametrize('old', ['Not the pottery workshop.', 'The workshop is confirmed.',
                                'I saw the workshop. “Leave it here.”', 'Parking costs 12 kg.',
                                'The workshop starts at 08:00.', 'South entrance only.'])
def test_pair_gate_preserves_locked_claims_and_numbers(old):
    pool = [('notice',1,old),*POOL[1:]]
    assert coverage_decision(Q,pool,['notice','map'],LABELS,[('time',NEW)],500,len,k=2)['action']=='keep'


def test_unrelated_names_and_single_supported_fact_cannot_be_lost():
    labels = dict(LABELS, notice=dict(fields=['place']))
    assert coverage_decision(Q,POOL,['notice','map'],labels,[('time',NEW)],500,len,k=2)['action']=='keep'
    assert coverage_decision('Library and plaza?',POOL,['notice','map'],LABELS,[('time',NEW)],500,len,k=2)['action']=='keep'
    assert weak_replacements(Q,POOL,['notice','map'],LABELS,[('time',NEW)])[0]==[]
