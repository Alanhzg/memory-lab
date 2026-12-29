"""Paired review policies: frozen evidence scope, real optional calls, no gold at runtime."""
import argparse
from functools import lru_cache
from pathlib import Path
from time import perf_counter_ns

from experiments.p24 import (K, SHORTLIST, PROMPT, REVIEW, MODEL, SEED, SHA, candidate_pool,
                             dev_tasks, label_pool, load_orders, load_snapshot, new_run, propose)
from memory_lab.adapters.local import offline_model
from memory_lab.retrieval.budget import select
from memory_lab.retrieval.reselect import body, context, coverage_decision, decide
from memory_lab.retrieval.review_filter import MODES, plan
from memory_lab.telemetry.events import Recorder, protected, span
from memory_lab.telemetry.files import digest, read_rows, source_digest, write_json, write_rows

BUDGET = 512


def review_trial(api, task, primary, pool, order, anchors, labels, meta, mode):
    # Intentionally no request reuse across arms, including identical shortlists.
    count = lru_cache(maxsize=1024)(api.count)
    calls, start = api.calls, perf_counter_ns()
    info = plan(task['query'], pool, anchors, labels, order, BUDGET, count, mode=mode,
                k=K, limit=SHORTLIST)
    ready = perf_counter_ns()
    if info['review']:
        offers, drop, status = propose(api,task,pool,anchors,info['shortlist'],meta)
    else:
        offers, drop, status = [], None, 'skipped'
    after = perf_counter_ns()
    # Same policy as the P2.4 coverage arm. A failed review never authorizes an edit.
    if drop is None:
        edit = coverage_decision(task['query'], pool, anchors, labels, offers, BUDGET, count, k=K)
    else:
        edit = decide(pool, anchors, labels, offers, BUDGET, count, k=K, pinned=set(anchors)-{drop})
    elapsed = perf_counter_ns()-start
    if mode != 'legacy' and edit['added'] is not None:
        if edit['removed'] not in info['options'].get(edit['added'], []):
            raise ValueError('Planner and selection costs disagree')
    final = context(pool, edit['ids'])
    if (api.count(final) if final else 0) != edit['tokens'] or edit['tokens'] > BUDGET:
        raise ValueError('Context budget mismatch')
    raw = {mid:body(text) for mid,_,text in pool}
    return dict(task_id=task['task_id'], method=mode, budget=BUDGET,
                primary=[mid for mid,_,_ in primary], pool=[mid for mid,_,_ in pool],
                anchors=anchors, support={mid:labels[mid]['fields'] for mid in anchors},
                offered=[mid for mid,_ in offers], proposed_drop=drop,
                evidence=[(mid, raw[mid].index(q), len(q)) for mid,q in offers],
                quote_hashes=[protected(q)['sha256'] for _,q in offers], status=status,
                context_sha256=protected(final)['sha256'], review_calls=api.calls-calls,
                filter_ns=ready-start, review_ns=after-ready if info['review'] else 0,
                total_ns=elapsed, count_misses=count.cache_info().misses, **info, **edit)


def run(path, index=None, snapshot=None, *, mode=None):
    if mode is not None and mode not in MODES:
        raise ValueError('Unknown review mode')
    modes = (mode,) if mode is not None else MODES
    synthetic = path.is_dir()
    if not synthetic and not (index and snapshot):
        raise ValueError('Missing frozen rankings')
    out = new_run()
    cfg = dict(synthetic=synthetic, modes=list(modes), seed=SEED, temperature=0, model=MODEL,
               tokenizer=MODEL, k=K, budgets=[BUDGET], shortlist=SHORTLIST, annotation=PROMPT,
               review=REVIEW, initial='first_four' if synthetic else 'hybrid_gap_safe',
               selector='p24_coverage', preview_chars=[480,280,160,80], output_limit=512)
    meta = dict(run_id=out.name,status='started',source_sha256=source_digest(),config=cfg,
                model_calls=dict(write=0,query=0,background=0,retries=0),review_calls=0)
    write_json(out/'manifest.json',meta)
    api, trace = None, []
    try:
        if synthetic:
            tasks = read_rows(path/'cases.jsonl')
            meta['data_sha256'] = digest(path/'cases.jsonl')
        else:
            tasks, split = dev_tasks(path,out)
            vectors, em = load_orders(index,split)
            ranks, rm = load_snapshot(snapshot,split,em['trace_sha256'])
            meta.update(data_sha256=SHA,split_sha256=digest(out/'split.json'),
                        vector_trace=em['trace_sha256'],reranker_trace=rm['trace_sha256'],
                        vector_run=index.name,reranker_run=snapshot.name)
        if not tasks or len(set(t['task_id'] for t in tasks)) != len(tasks):
            raise ValueError('Invalid survey')
        with Recorder(out) as rec, offline_model(MODEL) as (api,sha):
            meta.update(trace_id=rec.trace_id, model_digest=sha,runtime=api.runtime)
            print(meta['runtime'],flush=True)
            for i, task in enumerate(tasks):
                tid = task['task_id']
                with span('query',task_id=tid):
                    if synthetic:
                        pool = [(mid,1,'May user: '+text) for mid,text in task['messages']]
                        primary, order = pool[:K], [mid for mid,_,_ in pool]
                        task = dict(task_id=tid,query=task['query'],date='May')
                    else:
                        primary,pool,order = candidate_pool(task,vectors[tid],ranks[tid])
                    labels, fields = label_pool(api, task, primary, api.count, meta, optimized=True)
                    if meta.get('annotation_errors'):
                        raise ValueError('Cannot compare without initial labels')
                    if synthetic:
                        anchors = order[:K]
                    else:
                        anchors, _ = select(primary,labels,'gap_safe',K,BUDGET,
                                            lru_cache(maxsize=512)(api.count),fields=fields)
                    # Rotate treatment order to distribute warm-up and prefix-cache effects.
                    offset = i % len(modes)
                    for arm in modes[offset:]+modes[:offset]:
                        with span('policy', mode=arm):
                            trace.append(review_trial(api,task,primary,pool,order,anchors,labels,meta,arm))
                    print(tid,[(x['method'],x['review_calls'],x['action']) for x in trace[-len(modes):]],flush=True)
                write_rows(out/'trace.jsonl',trace)
        meta.update(status='complete',trace_sha256=digest(out/'trace.jsonl'))
    except Exception as exc:
        meta.update(status='failed',error=type(exc).__name__)
        raise
    finally:
        if api is not None:
            meta['model_calls'].update(query=api.calls,retries=len(meta.get('retries',[])))
            meta.update(usage=api.usage,annotation_calls=api.calls-meta['review_calls'])
        write_json(out/'manifest.json',meta)
    return out


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path',type=Path)
    parser.add_argument('--index',type=Path)
    parser.add_argument('--snapshot',type=Path)
    parser.add_argument('--mode',choices=MODES,help='Run just this policy; omit for five-arm paired validation')
    args=parser.parse_args()
    run(args.path,args.index,args.snapshot,mode=args.mode)
