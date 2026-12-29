import json
from unittest.mock import Mock

import pytest

from evaluation.p24 import achieved, audit_edit, feasible, fingerprint, score_row, summarize
from experiments.p24 import MODES, replay_rows, restore
from memory_lab.telemetry.files import write_json, write_rows, digest


SOURCES = {'a':('May user: ', 'Old topic.'), 'b':('May user: ', 'Room one.'),
           'c':('May user: ', 'Meet at noon.'), 'd':('May user: ', 'Another day.')}
REQ = [['b','d'],['c']]


def formatted(ids):
    return '\n'.join(f'[{key}@v1] '+''.join(SOURCES[key]) for key in ids)


def example():
    return dict(task_id='sample', budget=200, method='swap', anchors=['a','b'], primary=['a','b'],
                pool=list(SOURCES),shortlist=['c','d'],offered=['c'],evidence=[['c',0,13]],
                quote_hashes=[fingerprint('Meet at noon.')],proposed_drop='a',weak=[],status='proposed',
                support={'a':[],'b':['time']},ids=['b','c'],added='c',removed='a',action='swap',
                locks={'b':'unique_support'},before_tokens=len(formatted('ab')),tokens=len(formatted('bc')),
                context_sha256=fingerprint(formatted('bc')))


def test_alternative_sources_are_one_field_not_two():
    assert achieved(REQ, ['d','b']) == {0}
    good = example()
    audit_edit(good, SOURCES, len, 2)
    row = score_row(good, REQ)
    assert row['won'] and row['complete'] and row['hits']==row['total']==2
    lost = score_row(dict(good,task_id='second'), [['a'],['b']])
    assert lost['lost'] and not lost['complete']
    group = summarize([row,lost])[0]
    assert group['wins']==['sample'] and group['losses']==['second']
    assert group['displaced']==group['recovered']==1


@pytest.mark.parametrize('change', [dict(ids=['c','b']), dict(ids=['c']),dict(action='append'),
    dict(ids=['b','c','d']),dict(method='append'),dict(proposed_drop=None),dict(status='abstain'),
    dict(locks={'a':'pinned'}),dict(support={'a':['only'],'b':['time']}),dict(quote_hashes=['wrong']),
    dict(evidence=[['d',0,13]]),dict(budget=3),dict(tokens=5),dict(context_sha256='wrong')])
def test_bad_edit_cannot_pass_audit(change):
    with pytest.raises(ValueError):
        audit_edit(dict(example(),**change),SOURCES,len,2)


def test_diagnostic_never_counts_two_changes_or_ignores_size():
    row = example()
    assert feasible(row,SOURCES,REQ,len,2)==dict(pool=True,shortlist=True,offered=True)
    assert not any(feasible(row,SOURCES,[['c'],['d']],len,2).values())
    assert not any(feasible(dict(row,budget=3),SOURCES,REQ,len,2).values())
    assert feasible(dict(row,offered=[]),SOURCES,REQ,len,2)==dict(pool=True,shortlist=True,offered=False)


def test_replay_verifies_citation_even_if_original_anchors_identical():
    r=example()
    r.update(method='keep',ids=r['anchors'],action='keep',added=None,removed=None,
             tokens=r['before_tokens'],context_sha256=fingerprint(formatted('ab')))
    pool=[(mid,1,head+text) for mid,(head,text) in SOURCES.items()]
    api=Mock(count=len)
    run=lambda row:restore(row,dict(task_id='sample',query='What time?'),pool[:2],pool,list(SOURCES),api)
    assert [x['method'] for x in run(r)]==list(MODES)
    for bad in (dict(quote_hashes=['bad']),dict(anchors=['b','a']),dict(evidence=[['c',1,13]]),
                dict(task_id='not-sample'),dict(shortlist=['c'])):
        with pytest.raises(ValueError):run(dict(r,**bad))
    api.post.assert_not_called()


def test_frozen_review_rejects_different_prompts_and_budgets(tmp_path):
    config=dict(modes=list(MODES),coverage='x',review='fixed',budgets=[512])
    meta=dict(config=config,data_sha256='a',model_digest='model')
    rows=[dict(task_id='a',budget=512,method=mode) for mode in MODES[:-1]]
    write_rows(tmp_path/'trace.jsonl',rows)
    saved=dict(meta,status='complete',config=dict(modes=list(MODES[:-1]),review='fixed',budgets=[512]),
               trace_sha256=digest(tmp_path/'trace.jsonl'),model_calls=dict(query=2))
    write_json(tmp_path/'manifest.json',saved)
    assert len(replay_rows(tmp_path,dict(meta),[dict(task_id='a')]))==4
    for edit in (dict(review='other'),dict(budgets=[256])):
        with pytest.raises(ValueError,match='Incompatible'):
            replay_rows(tmp_path,dict(meta,config=dict(config,**edit)),[dict(task_id='a')])
