"""P2.3: independently runnable, whole-first paired experiments. No gold during selection."""
import argparse
from contextlib import closing
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
from time import perf_counter_ns

from experiments.lme_embeddings import load_orders
from experiments.longmemeval import MODEL, SEED, SHA, BUDGETS, rank, label_pool
from experiments.p22_rank import new_run, dev_tasks, sources_for, finalists, load_snapshot
from experiments.p22_quotes import expand, FILL
from memory_lab.adapters.local import offline_model
from memory_lab.retrieval.budget import select
from memory_lab.retrieval.facts import PROMPT, PREVIEW
from memory_lab.retrieval.preserve import protected_order, supplement
from memory_lab.telemetry.events import Recorder, protected, span
from memory_lab.telemetry.files import digest, read_rows, write_rows, write_json, source_digest

KEEP = 4
K = 4
PARTS = {'whole': 0, 'one': 1, 'multi': 3}
ROUTES = ('hybrid', 'interleave', 'rerank', 'protected')


def public_pool(task, route, order, frozen):
    # Re-run authorization and binding before consuming either cached order.
    with closing(sqlite3.connect(':memory:')) as db:
        _, coarse = rank(db, task, vector_mode='hybrid_interleave', vector_row=order, limit=50)
        _, direct = rank(db, task, hybrid=True)
    sources = sources_for(task, coarse)
    top = finalists(task, sources, frozen, 50)
    direct_ids = [mid for mid, _, _ in direct]
    if route == 'hybrid':
        # May include a direct-only message outside the dual-route pool.
        pool = sources_for(task, direct)
    else:
        if route == 'interleave':
            ids = list(sources)[:10]
        elif route == 'rerank':
            ids = [r['id'] for r in top]
        elif route == 'protected':
            ids = protected_order(direct_ids, [r['id'] for r in frozen['ranked']], keep=KEEP)
        else:
            raise ValueError('Invalid arm')
        pool = {mid:sources[mid] for mid in ids}
    if len(pool) != 10:
        raise ValueError('Unexpected pool size')
    return pool, dict(direct=direct_ids, coarse=list(sources), reranked=[r['id'] for r in top])


def paired(api, task, sources, meta):
    pool = [(mid, v, header+body) for mid,(v,header,body) in sources.items()]
    labels, fields = label_pool(api, task, pool, api.count, meta, optimized=True)
    count = lru_cache(maxsize=1024)(api.count)
    for budget in meta['config']['budgets']:
        with span('selection', strategy='gap_safe', budget=budget):
            anchors, used = select(pool, labels, 'gap_safe', K, budget, count, fields=fields)
        for mode, parts in PARTS.items():
            start = perf_counter_ns()
            out = supplement(task['query'], sources, anchors, budget, count, max_parts=parts, k=K)
            elapsed = perf_counter_ns() - start
            context = out.pop('context')
            if (out['whole'] != anchors or out['ids'][:len(anchors)] != anchors
                    or (not parts and (out['tokens'] != used or out['ids'] != anchors))
                    or out['tokens'] > budget or (api.count(context) if context else 0) != out['tokens']):
                raise ValueError('Anchor or budget mismatch')
            yield dict(task_id=task['task_id'], method=mode, budget=budget, pool=list(sources),
                       context_sha256=protected(context)['sha256'], supplement_ns=elapsed, **out)


def run(path, *, route, index=None, snapshot=None):
    synthetic = route == 'synthetic'
    if route not in (*ROUTES, 'synthetic') or (not synthetic and (not index or not snapshot)):
        raise ValueError('Missing or incompatible P2.3 inputs')
    out = new_run()
    config = dict(seed=SEED, temperature=0, model=MODEL, tokenizer=MODEL, k=K, protected_prefix=KEEP,
                  budgets=[512] if synthetic else BUDGETS, route=route, strategy='gap_safe',
                  max_parts=PARTS, prompt=PROMPT, preview_chars=PREVIEW)
    meta = dict(run_id=out.name, status='started', source_sha256=source_digest(), config=config,
                model_calls=dict(write=0, query=0, retries=0, background=0))
    write_json(out/'manifest.json',meta)
    api, traces, pools = None, [], []
    try:
        if synthetic:
            cases = path/'cases.jsonl'
            tasks = read_rows(cases)
            meta.update(data_sha256=digest(cases), filler_sha256=protected(FILL)['sha256'])
        else:
            tasks, split = dev_tasks(path, out)
            embeddings, em = load_orders(index, split)
            ranks, rm = load_snapshot(snapshot, split, em['trace_sha256'])
            meta.update(data_sha256=SHA, split_sha256=digest(out/'split.json'),
                        vector_trace=em['trace_sha256'], reranker_trace=rm['trace_sha256'],
                        vector_run=index.name, reranker_run=snapshot.name)
        if not tasks or len({t['task_id'] for t in tasks}) != len(tasks):
            raise ValueError('Invalid task list')
        with Recorder(out) as recorder, offline_model(MODEL) as (api, sha):
            meta.update(trace_id=recorder.trace_id, model_digest=sha, runtime=api.runtime)
            print(route, api.runtime, flush=True)
            for task in tasks:
                tid = task['task_id']
                with span('query',task_id=tid):
                    if synthetic:
                        sources, info = expand(task), {}
                        task = dict(task_id=tid, query=task['query'], date='May')
                    else:
                        sources, info = public_pool(task, route, embeddings[tid], ranks[tid])
                    pools.append(dict(task_id=tid, pool=list(sources), **info))
                    traces.extend(paired(api, task, sources, meta))
                    print(tid,len(sources),flush=True)
        write_rows(out/'pools.jsonl', pools)
        write_rows(out/'trace.jsonl', traces)
        meta.update(trace_sha256=digest(out/'trace.jsonl'), pools_sha256=digest(out/'pools.jsonl'),
                    status='complete')
    except Exception as exc:
        meta.update(status='failed',error=type(exc).__name__)
        raise
    finally:
        if api is not None:
            meta['model_calls'].update(query=api.calls, retries=len(meta.get('retries', [])))
            meta['usage'] = api.usage
        write_json(out/'manifest.json', meta)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('--route', choices=(*ROUTES, 'synthetic'), required=True)
    parser.add_argument('--index', type=Path)
    parser.add_argument('--snapshot', type=Path)
    args = parser.parse_args()
    run(args.path, route=args.route, index=args.index, snapshot=args.snapshot)
