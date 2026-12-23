from unittest.mock import Mock

import pytest

from experiments.lme_embeddings import scope_input
from experiments.p22_rank import finalists, sources_for
from memory_lab.adapters.rerank import Reranker, offline_reranker
from memory_lab.retrieval.budget import select
from memory_lab.retrieval.passages import rank_passages, view


def test_batch_order_and_nonfinite_scores():
    api = Mock()
    api.post.return_value = dict(results=[dict(index=1, relevance_score=0.9), dict(index=0, relevance_score=0.1)],
                                 usage={'prompt_tokens': 23})
    model = Reranker(api)
    assert model.score('query', ['foo', 'bar']) == [0.1, 0.9]
    assert model.pairs == 2 and model.calls == 1 and model.tokens == 23
    for bad in ([], [dict(index=0, relevance_score=0.2)]*2,
                [dict(index=0, relevance_score=float('nan')), dict(index=1, relevance_score=0.5)]):
        api.post.return_value['results'] = bad
        with pytest.raises(ValueError):
            model.score('query', ['foo', 'bar'])


def test_unpinned_weights_cannot_start(tmp_path):
    f = tmp_path/'not-a-model'
    f.write_bytes(b'wrong')
    with pytest.raises(ValueError, match='weights'):
        with offline_reranker(f):
            pytest.fail('unverified model')


def test_version_offset_and_visible_body_guard():
    body = 'A private prefix. ' + 'not April; the final booking is in June.'
    src = {'x': (3, '12 May user: ', body)}
    refs = [dict(id='x', version=3, start=body.index('not'), end=len(body))]
    pool, fmt = view(src, refs, excerpt=True)
    key, v, text = pool[0]
    line = fmt(key, v, text)
    assert 'prefix' not in line and 'prefix' not in text and 'not April;' in line
    assert line == f'12 May user: [x@v3:{body.index("not")}-{len(body)}] ' + body[body.index('not'):]
    with pytest.raises(ValueError):
        fmt(key, v, text+'!')
    with pytest.raises(ValueError):
        view(src,[dict(refs[0],version=2)],excerpt=True)
    with pytest.raises(ValueError):
        view(src,refs*2,excerpt=True)
    labels = {'x':dict(group='a',fields=[])}
    assert select(pool,labels,'fixed',4,len(line)-1,len,format_line=fmt)==([],0)
    assert select(pool,labels,'fixed',4,len(line),len,format_line=fmt)==(['x'],len(line))


def test_intermediate_and_last_window_max_do_not_duplicate_or_truncate_source():
    text = 'cold wind. '*90 + 'Revised: the campsite is now Cedar, not Pine.'
    src = {'a':(1,'user: ',text), 'b':(1,'assistant: ','Pine was suggested.')}
    ranks,n = rank_passages('Where?',src,lambda q,parts:[int('Cedar' in x) for x in parts])
    assert n>2 and [r['id'] for r in ranks]==['a','b']
    pool,line=view(src,ranks,excerpt=True)
    assert 'Revised: the campsite is now Cedar, not Pine.' in line(*pool[0])
    full,fmt=view(src,ranks,excerpt=False)
    assert fmt(*full[0])=='[a@v1] user: '+text


def test_depth_filter_before_top_ten_and_snapshot_isolation():
    task=dict(task_id='x',query='Where?',date='May',sessions=[dict(id='s',date='May',messages=[
        dict(id=str(i),role='user',content='abc') for i in range(50)])])
    pool=[(str(i),1,'May user: abc') for i in range(50)]
    src=sources_for(task,pool)
    records=[dict(id=str(i),version=1,score=float(i),start=0,end=3) for i in reversed(range(50))]
    row=dict(task_id='x',scope=scope_input(task)[0],order=list(src),ranked=records)
    for k in (10,20,50):
        assert [r['id'] for r in finalists(task,src,row,k)] == [str(i) for i in range(k-1,k-11,-1)]
    for bad in (dict(row,scope='changed'),dict(row,order=list(reversed(row['order']))),
                dict(row,ranked=[dict(records[0],end=4)]+records[1:]),
                dict(row,ranked=[dict(records[0],version=2)]+records[1:])):
        with pytest.raises(ValueError):
            finalists(task,src,bad,50)
    with pytest.raises(ValueError):
        sources_for(task,[('0',1,'incorrect source')])
