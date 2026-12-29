"""Offline checks that a gate really avoids review and that the cost audit is paired."""
from unittest.mock import Mock

import pytest

from evaluation.p25 import observed, check_pair
from experiments.p25 import review_trial
from memory_lab.retrieval.review_filter import plan


def fixture():
    pool = [('a.0',1,'May user: Studio time is six.'), ('b.0',1,'May user: Travel by bus.'),
            ('c.0',1,'May user: Studio visitors need an apron.')]
    return dict(question='What time is the studio opening?', pool=pool,
                anchors=['a.0'], labels={'a.0':dict(fields=['time'])},
                order=[m for m,_,_ in pool], budget=512, count=len)


def test_no_signal_no_model_no_mutation():
    case = fixture()
    task = dict(task_id='trial', query='Where is the pier?',date='May')
    api = Mock(calls=0, count=len)
    row = review_trial(api,task,case['pool'][:1],case['pool'],case['order'],
                       case['anchors'],case['labels'],dict(review_calls=0),'gated')
    assert row['reason']=='no_gain_signal' and row['status']=='skipped'
    assert row['review_calls']==0 and row['ids']==case['anchors'] and row['action']=='keep'
    api.post.assert_not_called()


def test_gate_uses_same_alternatives_as_matched_control():
    case = fixture()
    for gate, parent in [('legacy_gated','legacy'),('gated','diverse')]:
        result = plan(**case, mode=gate)
        assert result['review'] and result['triggers']==['c.0']
        assert result['shortlist']==plan(**case,mode=parent)['shortlist']
        assert not plan(**case,mode=gate,k=1)['review']
        assert not plan(**case,mode=gate,limit=0)['review']


def test_duplicate_text_not_preferred_over_new_sources():
    case = fixture()
    case['pool'].insert(2, ('d.1',1,'June user: Travel by bus.'))
    case['order'].insert(2, 'd.1')
    assert plan(**case,mode='diverse',limit=2)['shortlist']==['b.0','c.0']


def test_legacy_gated_veto_does_not_change_primary_ranking():
    case = fixture()
    case['labels']['a.0']['fields'] = []
    case['pool'][0]=('a.0',1,'May user: The studio must not open before six.')
    result=plan(**case,mode='legacy_gated',k=1)
    assert result['shortlist']==['b.0','c.0'] and not result['options']
    assert result['reason']=='no_feasible_edit' and not result['review']


def test_event_costs_are_physical_and_scoped():
    meta=dict(run_id='u',trace_id='t',annotation_calls=0,review_calls=1,model_calls={'query':1})
    def event(op,sid,parent='',**data):
        return dict(operation=op,task_id='q',run_id='u',trace_id='t',span_id=sid,parent_span_id=parent,data=data)
    events=[event('policy.start','x',mode='legacy'),event('reselect.call.start','y','x'),
            event('model.http','y',code=200),event('reselect.response','y',usage=dict(prompt_tokens=45,completion_tokens=9)),
            event('policy.start','z',mode='gated')]
    usage=observed(events,meta)
    assert usage['q','legacy']['calls']==1 and usage['q','legacy']['prompt']==45
    assert usage['q','gated']['calls']==0 and usage['q','gated']['output']==0
    with pytest.raises(ValueError):
        observed(events[:3],meta)
    with pytest.raises(ValueError):
        observed(events+[dict(events[0],run_id='other')],meta)


def test_gate_skip_cannot_be_claimed_after_call_or_different_shortlist():
    row=dict(method='gated', anchors=['a'],primary=['a'],pool=['a','b'],support={},budget=512,
             before_tokens=10,shortlist=['b'], review=False,review_calls=0,status='skipped',
             action='keep',offered=[],options={'b':[None]},added=None)
    cfg={'shortlist':12}
    check_pair(row,row,row,{'calls':0},cfg)
    with pytest.raises(ValueError):
        check_pair(row,row,row,{'calls':1},cfg)
    with pytest.raises(ValueError):
        check_pair(row,row,dict(row,shortlist=[]),{'calls':0},cfg)
