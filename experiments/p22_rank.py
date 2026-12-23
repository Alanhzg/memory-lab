"""Freeze one set of query-passage scores for all nested pool sizes on dev30."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
from time import perf_counter_ns
from uuid import uuid4

from evaluation.longmemeval import SHA, SEED, prepare
from experiments.lme_embeddings import load_orders, scope_input
from experiments.longmemeval import rank
from memory_lab.adapters.rerank import BATCH, MODEL, WEIGHTS_SHA, offline_reranker
from memory_lab.retrieval.passages import CAP, OVERLAP, rank_passages
from memory_lab.telemetry.events import Recorder, span
from memory_lab.telemetry.files import digest, read_rows, source_digest, write_json, write_rows

DEPTHS = (10, 20, 50)
CONFIG = dict(seed=SEED, model=MODEL, weights=WEIGHTS_SHA, batch=BATCH, coarse='hybrid_interleave',
              depths=list(DEPTHS), cap_chars=CAP, overlap_chars=OVERLAP, aggregate='max', finalists=10)


def new_run():
    path = Path('runs') / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-') + uuid4().hex[:8])
    path.mkdir(parents=True)
    print(path, flush=True)
    return path


def dev_tasks(path, out):
    tasks = prepare(path, out)
    split = json.loads((out/'split.json').read_bytes())
    if split != json.loads(Path('data/splits/longmemeval_s_dev30.json').read_bytes()):
        raise ValueError('Not the frozen development questions')
    return tasks, split


def sources_for(task, pool):
    # Use the date/speaker from the sanitized message, not a parser on arbitrary text.
    raw = {m['id']: (f"{s['date']} {m['role']}: ", m['content'])
           for s in task['sessions'] for m in s['messages']}
    result = {}
    for key, version, text in pool:
        header, body = raw[key]
        if key in result or version != 1 or text != header + body or not body.strip():
            raise ValueError('Stale, blank or ambiguous message')
        result[key] = version, header, body
    return result


def load_snapshot(folder, split, embedding_trace):
    meta = json.loads((folder/'manifest.json').read_bytes())
    if (meta['status'] != 'complete' or meta['data_sha256'] != SHA or meta['config'] != CONFIG
            or meta['trace_sha256'] != digest(folder/'trace.jsonl')
            or meta['split_sha256'] != digest(folder/'split.json')
            or meta['embedding_trace'] != embedding_trace
            or json.loads((folder/'split.json').read_bytes()) != split):
        raise ValueError('Incompatible reranking snapshot')
    rows = read_rows(folder/'trace.jsonl')
    if [r['task_id'] for r in rows] != [g['task_id'] for g in split]:
        raise ValueError('Task assignment mismatch')
    return {r['task_id']:r for r in rows}, meta


def finalists(task, sources, row, depth):
    from memory_lab.retrieval.passages import passages
    ranked = row['ranked']
    if (depth not in DEPTHS or row['task_id'] != task['task_id'] or row['scope'] != scope_input(task)[0]
            or row['order'] != list(sources) or len(ranked) != len(sources)
            or {r['id'] for r in ranked} != set(sources)):
        raise ValueError('Changed history or candidates')
    previous = math.inf
    for ref in ranked:
        version, _, text = sources[ref['id']]
        if (not math.isfinite(ref['score']) or ref['score'] > previous or ref['version'] != version
                or (ref['start'], ref['end']) not in passages(text)):
            raise ValueError('Invalid ranking or source offset')
        previous = ref['score']
    allowed = set(row['order'][:depth])
    return [r for r in ranked if r['id'] in allowed][:CONFIG['finalists']]


def freeze(path, index, weights):
    out = new_run()
    meta = dict(run_id=out.name, status='started', config=CONFIG, source_sha256=source_digest(),
                data_sha256=SHA, model_calls=dict(write=0, query=0, background=0, retries=0))
    write_json(out/'manifest.json', meta)
    rows, model = [], None
    try:
        tasks, split = dev_tasks(path, out)
        orders, index_meta = load_orders(index, split)
        meta.update(split_sha256=digest(out/'split.json'), embedding_trace=index_meta['trace_sha256'],
                    embedding_run=index.name)
        with Recorder(out) as recorder, offline_reranker(weights) as model:
            meta.update(trace_id=recorder.trace_id, runtime=model.api.runtime)
            print(meta['runtime'], flush=True)
            for task in tasks:
                tid = task['task_id']
                with closing(sqlite3.connect(':memory:')) as db, span('passage.rank', task_id=tid):
                    start = perf_counter_ns()
                    _, pool = rank(db, task, vector_mode='hybrid_interleave',
                                   vector_row=orders[tid], limit=max(DEPTHS))
                    sources = sources_for(task, pool)
                    if len(sources) != max(DEPTHS):
                        raise ValueError('Insufficient authorized candidates')
                    before = model.stats()
                    ranked, windows = rank_passages(task['query'], sources, model.score)
                    cost = {k: v - before[k] for k, v in model.stats().items()}
                    assert cost['pairs'] == windows
                    rows.append(dict(task_id=tid, scope=scope_input(task)[0], order=list(sources),
                                     ranked=ranked, elapsed_ns=perf_counter_ns()-start, **cost))
                    print(tid, len(sources), windows, cost['requests'], flush=True)
                write_rows(out/'trace.jsonl', rows)
        meta.update(status='complete', trace_sha256=digest(out/'trace.jsonl'))
    except Exception as exc:
        meta.update(status='failed', error=type(exc).__name__)
        raise
    finally:
        if model is not None:
            meta['usage'] = model.stats()
            meta['model_calls']['query'] = model.calls
        write_json(out/'manifest.json', meta)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('index', type=Path)
    parser.add_argument('weights', type=Path)
    args = parser.parse_args()
    freeze(args.data, args.index, args.weights)
