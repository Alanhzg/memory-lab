"""Freeze BGE rankings on authorized dev histories; no evidence labels or persisted vectors."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from time import perf_counter_ns
from uuid import uuid4

from evaluation.longmemeval import SHA, SEED, prepare
from memory_lab.adapters.bge import BATCH, DIM, MAX_TOKENS, MODEL, WEIGHTS_SHA, offline_bge
from memory_lab.retrieval.semantic import QUERY_PREFIX, dense_rank
from memory_lab.telemetry.events import Recorder, span
from memory_lab.telemetry.files import digest, read_rows, source_digest, write_json, write_rows

SETTINGS = dict(model=MODEL, weights_sha256=WEIGHTS_SHA, dim=DIM, pooling='cls',
                query_prefix=QUERY_PREFIX, max_tokens=MAX_TOKENS, chunk_score='max',
                input='message body', distance='cosine', batch=BATCH, seed=SEED)


def scope_input(task):
    # Bind the order to scope, question, dates, speakers, IDs and bodies, not just IDs.
    source = [task[k] for k in ('task_id', 'query', 'date', 'sessions')]
    key = sha256(json.dumps(source, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    texts = {m['id']: m['content'] for s in task['sessions'] for m in s['messages']
             if m['content'].strip()}
    return key, texts


def checked_order(task, row):
    fingerprint, texts = scope_input(task)
    ids = row['ids']
    if (row['task_id'] != task['task_id'] or fingerprint != row['scope_sha256']
            or len(ids) != len(texts) or set(ids) != set(texts)):
        raise ValueError('Embedding scope, content or IDs changed')
    return ids


def load_orders(folder, split):
    meta = json.loads((folder / 'manifest.json').read_bytes())
    if (meta['status'] != 'complete' or meta['data_sha256'] != SHA or meta['config'] != SETTINGS
            or meta['trace_sha256'] != digest(folder / 'trace.jsonl')
            or meta['split_sha256'] != digest(folder / 'split.json')
            or json.loads((folder / 'split.json').read_bytes()) != split):
        raise ValueError('Unverified or incompatible embedding run')
    rows = read_rows(folder / 'trace.jsonl')
    if [r['task_id'] for r in rows] != [r['task_id'] for r in split]:
        raise ValueError('Incomplete embedding history')
    return {row['task_id']: row for row in rows}, meta


def freeze(path, weights):
    from experiments.longmemeval import authorized_history
    out = Path('runs') / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-') + uuid4().hex[:8])
    out.mkdir(parents=True)
    print(out, flush=True)
    calls = dict(write=0, query=0, background=0, retries=0)
    meta = dict(run_id=out.name, status='started', source_sha256=source_digest(), data_sha256=SHA,
                config=SETTINGS, embedding_calls=calls, model_calls=dict.fromkeys(calls, 0))
    write_json(out/'manifest.json', meta)
    rows = []
    encoder = None
    try:
        tasks = prepare(path, out)
        frozen = json.loads(Path('data/splits/longmemeval_s_dev30.json').read_bytes())
        if json.loads((out/'split.json').read_bytes()) != frozen:
            raise ValueError('Unexpected task split')
        meta['split_sha256'] = digest(out/'split.json')
        with Recorder(out) as recorder, offline_bge(weights) as encoder:
            meta.update(trace_id=recorder.trace_id, runtime=encoder.api.runtime)
            print(meta['runtime'], flush=True)
            for task in tasks:
                tid = task['task_id']
                with span('index', task_id=tid), closing(sqlite3.connect(':memory:')) as db:
                    authorized_history(db, task)
                    key, texts = scope_input(task)
                    start = perf_counter_ns()
                    previous = encoder.stats()
                    def query_encode(batch):
                        calls['query'] += 1
                        return encoder.encode(batch)
                    ids = dense_rank(task['query'], texts, encoder.encode, chunks=encoder.chunks,
                                     query_encode=query_encode)
                    stats = {k: v - previous[k] for k, v in encoder.stats().items()}
                    rows.append(dict(task_id=tid, scope_sha256=key, ids=ids,
                                     elapsed_ns=perf_counter_ns()-start, **stats))
                    print(tid, len(ids), stats['vectors'], flush=True)
        write_rows(out/'trace.jsonl', rows)
        meta.update(status='complete', trace_sha256=digest(out/'trace.jsonl'))
    except Exception as exc:
        meta.update(status='failed', error=type(exc).__name__)
        raise
    finally:
        if encoder is not None:
            calls['write'] = encoder.calls - calls['query']
            meta['usage'] = encoder.stats()
        write_json(out/'manifest.json', meta)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('weights', type=Path)
    options = parser.parse_args()
    freeze(options.path, options.weights)
