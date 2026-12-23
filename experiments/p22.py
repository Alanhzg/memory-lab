"""Controlled P2.2 arms: coarse depth, cross-encoder order, and cited contiguous snippets."""
import argparse
from contextlib import closing
from functools import lru_cache
from pathlib import Path
import json
import sqlite3

from evaluation.longmemeval import SHA, SEED, evaluate
from experiments.lme_embeddings import load_orders
from experiments.longmemeval import MODEL, BUDGETS, STRATEGIES, rank, label_pool
from experiments.p22_rank import new_run, dev_tasks, load_snapshot, sources_for, finalists, DEPTHS
from memory_lab.adapters.local import offline_model
from memory_lab.retrieval.budget import select
from memory_lab.retrieval.facts import PROMPT, PREVIEW
from memory_lab.retrieval.passages import view
from memory_lab.telemetry.events import Recorder, span, protected
from memory_lab.telemetry.files import digest, read_rows, write_rows, write_json, source_digest


def choose(api, task, sources, refs, excerpt, meta):
    pool, line = view(sources, refs, excerpt=excerpt)
    labels, fields = label_pool(api, task, pool, api.count, meta, optimized=True)
    count = lru_cache(maxsize=512)(api.count)
    lookup = {i: (v, t) for i, v, t in pool}
    for budget in meta['config']['budgets']:
        for method in meta['config']['strategies']:
            with span('selection', strategy=method, budget=budget):
                ids, used = select(pool, labels, method, 4, budget, count,
                                   fields=fields, format_line=line)
                context = '\n'.join(line(k, *lookup[k]) for k in ids)
                if (len(set(ids)) != len(ids) or used > budget
                        or (api.count(context) if context else 0) != used):
                    raise ValueError('Inconsistent final context')
                picked = {r['id']:r for r in refs}
                offsets = []
                for mid in ids:
                    v, _, body = sources[mid]
                    lo, hi = ((picked[mid]['start'], picked[mid]['end']) if excerpt else (0, len(body)))
                    offsets.append(dict(id=mid, version=v, start=lo, end=hi, length=len(body)))
                yield dict(stage='message', task_id=task['task_id'], method=method, ids=ids,
                           pool=list(lookup), budget=budget, tokens=used, offsets=offsets,
                           context_sha256=protected(context)['sha256'])


def run(path, index, snapshot, *, depth, excerpt=False, reorder=True):
    if depth not in DEPTHS or (not reorder and depth != 10):
        raise ValueError('Invalid depth or control')
    out = new_run()
    method = 'rerank' if reorder else 'interleave'
    variant = f"{method}_{depth}_{'span' if excerpt else 'whole'}"
    config = dict(seed=SEED, model=MODEL, tokenizer=MODEL, backend='llama.cpp', budgets=BUDGETS,
                  strategies=STRATEGIES+['gap_safe'], k=4, recall=variant, annotation='grounded',
                  prompt=PROMPT, temperature=0, preview_chars=PREVIEW, pool=10)
    meta = dict(run_id=out.name, status='started', config=config, source_sha256=source_digest(),
                data_sha256=SHA, model_calls=dict(write=0, query=0, background=0, retries=0))
    write_json(out/'manifest.json', meta)
    api, traces = None, []
    try:
        tasks, split = dev_tasks(path, out)
        orders, embedding = load_orders(index, split)
        frozen, score_meta = load_snapshot(snapshot, split, embedding['trace_sha256'])
        meta.update(split_sha256=digest(out/'split.json'),
                    embedding_index=dict(run_id=index.name, config=embedding['config'],
                                         trace_sha256=embedding['trace_sha256']),
                    passages=dict(run_id=snapshot.name, config=score_meta['config'],
                                  trace_sha256=score_meta['trace_sha256'], depth=depth,
                                  reorder=reorder, excerpt=excerpt))
        with Recorder(out) as recorder, offline_model(MODEL) as (api, model_hash):
            meta.update(trace_id=recorder.trace_id, runtime=api.runtime, model_digest=model_hash)
            print(variant, api.runtime, flush=True)
            for task in tasks:
                tid = task['task_id']
                with closing(sqlite3.connect(':memory:')) as db, span('query', task_id=tid):
                    rankings, coarse = rank(db, task, vector_mode='hybrid_interleave',
                                            vector_row=orders[tid], limit=max(DEPTHS))
                    sources = sources_for(task, coarse)
                    refs = finalists(task, sources, frozen[tid], depth)
                    if not reorder:
                        refs.sort(key=lambda r: frozen[tid]['order'].index(r['id']))
                    traces.extend(rankings)
                    rows = list(choose(api, task, sources, refs, excerpt, meta))
                    for row in rows:
                        row['coarse'] = frozen[tid]['order'][:depth]
                    traces.extend(rows)
                    print(tid, len(refs), flush=True)
        write_rows(out/'trace.jsonl', traces)
        # The public benchmark marks messages, not spans. Never call the ID score
        # a verified answer or silently count truncated messages as full evidence.
        results, metrics = evaluate(read_rows(out/'trace.jsonl'), read_rows(out/'gold.jsonl'))
        write_rows(out/'scores.jsonl', results)
        write_json(out/'metrics.json', metrics)
        write_rows(out/'failures.jsonl', [r for r in results if r['all'] is False])
        meta.update(status='complete', trace_sha256=digest(out/'trace.jsonl'),
                    metric='source_id_coverage' if excerpt else 'whole_message_coverage')
    except Exception as error:
        meta.update(status='failed', error=type(error).__name__)
        raise
    finally:
        if api is not None:
            meta['model_calls'].update(query=api.calls, retries=len(meta.get('retries', [])))
            meta['usage'] = api.usage
        write_json(out/'manifest.json', meta)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('data','index','snapshot'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--depth', type=int, choices=DEPTHS, required=True)
    parser.add_argument('--excerpt', action='store_true')
    parser.add_argument('--no-reorder', action='store_true')
    args = parser.parse_args()
    run(args.data, args.index, args.snapshot, depth=args.depth, excerpt=args.excerpt, reorder=not args.no_reorder)
