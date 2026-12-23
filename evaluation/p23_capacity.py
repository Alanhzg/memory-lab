"""Offline diagnostic only. No output of this module is used by retrieval or selection."""
import argparse
from collections import Counter
from functools import lru_cache
from itertools import permutations
import json
from pathlib import Path

from evaluation.longmemeval import SHA, sample, split_row
from memory_lab.adapters.local import offline_model
from memory_lab.telemetry.files import digest, read_rows, write_json


def fit(row, coarse, required, lines, count, k):
    """Test complete messages, including references and newlines, never sum token estimates."""
    anchors = tuple(row['ids'])
    if (row['method'] != 'whole' or anchors != tuple(row['whole']) or row['offsets']
            or len(set(anchors)) != len(anchors) or not set(anchors) <= set(coarse)):
        raise ValueError('Expected unmodified whole anchors within the coarse pool')
    prefix = '\n'.join(lines[mid] for mid in anchors)
    if (count(prefix) if prefix else 0) != row['tokens'] or row['tokens'] > row['budget']:
        raise ValueError('Incorrect anchor cost')
    missing = sorted(required - set(anchors))
    result = dict(task_id=row['task_id'], budget=row['budget'], anchor_tokens=row['tokens'],
                  anchor_count=len(anchors), missing_count=len(missing),
                  already_complete=not missing, coarse_complete=required <= set(coarse),
                  slots_ok=not missing or len(anchors) + len(missing) <= k)
    if not required or len(required) > 6:
        raise ValueError('Diagnostic supports 1 to 6 required messages only')
    if not result['coarse_complete']:
        return dict(result, append_tokens=None, replacement_tokens=None, reason='outside_coarse')

    def best(fixed, extra):
        return min(count('\n'.join(lines[x] for x in fixed + suffix))
                   for suffix in permutations(extra))

    result['append_tokens'] = best(anchors, missing)
    result['replacement_tokens'] = best((), sorted(required))
    if not missing:
        reason = 'complete'
    elif not result['slots_ok']:
        reason = 'slots_and_budget' if result['append_tokens'] > row['budget'] else 'slots'
    else:
        reason = 'budget' if result['append_tokens'] > row['budget'] else 'fits'
    return dict(result, reason=reason)


def capacity(folder, data, snapshot, budget=512):
    meta = json.loads((folder/'manifest.json').read_bytes())
    if (meta['status'] != 'complete' or digest(data) != SHA or meta['data_sha256'] != SHA
            or meta['trace_sha256'] != digest(folder/'trace.jsonl')
            or meta['reranker_trace'] != digest(snapshot/'trace.jsonl')):
        raise ValueError('Changed input or experiment')
    cfg = meta['config']
    samples = [split_row(r,f'D{i:02}') for i,r in enumerate(sample(json.loads(data.read_bytes())),1)]
    if [g for _,g in samples] != read_rows(folder/'gold.jsonl'):
        raise ValueError('Changed evaluation labels')
    pool = {r['task_id']:r['order'] for r in read_rows(snapshot/'trace.jsonl')}
    rows = [r for r in read_rows(folder/'trace.jsonl') if r['budget']==budget and r['method']=='whole']
    if sorted(r['task_id'] for r in rows) != sorted(g['task_id'] for _,g in samples):
        raise ValueError('Incomplete run')
    by_id = {r['task_id']:r for r in rows}
    details = []
    with offline_model(cfg['tokenizer']) as (api, sha):
        if sha != meta['model_digest']:
            raise ValueError('Different tokenizer')
        count = lru_cache(maxsize=2048)(api.count)
        for task, gold in samples:
            tid = task['task_id']
            lines = {m['id']:f"[{m['id']}@v1] {s['date']} {m['role']}: {m['content']}"
                     for s in task['sessions'] for m in s['messages']}
            details.append(fit(by_id[tid],pool[tid],set(gold['turns']),lines,count,cfg['k']))
        calls = count.cache_info().misses
    def fits(r, field):
        return r[field] is not None and r[field] <= budget
    summary = dict(reasons=dict(Counter(r['reason'] for r in details)),
                   append_at_k=sum(fits(r,'append_tokens') and r['slots_ok'] for r in details),
                   append_unlimited=sum(fits(r,'append_tokens') for r in details),
                   necessary_only=sum(fits(r,'replacement_tokens') for r in details),
                   necessary_only_at_k=sum(fits(r,'replacement_tokens') and len(g['turns'])<=cfg['k']
                                           for r,(_,g) in zip(details,samples,strict=True)))
    write_json(folder/f'capacity-{budget}.json',dict(summary=summary,details=details,
               trace_sha256=meta['trace_sha256'],budget=budget,k=cfg['k'],tokenizer_calls=calls,
               snapshot_sha256=meta['reranker_trace'],diagnostic_only=True,scorer_sha256=digest(Path(__file__))))
    return summary


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('data',type=Path)
    p.add_argument('snapshot',type=Path)
    p.add_argument('--budget',type=int,default=512)
    args=p.parse_args()
    print(capacity(args.folder,args.data,args.snapshot,args.budget))
