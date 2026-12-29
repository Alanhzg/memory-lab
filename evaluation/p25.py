"""Offline paired scoring and observed-call audit for P2.5. Not imported by the selector."""
import argparse
from collections import Counter
from functools import lru_cache
import json
from math import ceil
from pathlib import Path
from statistics import mean

from evaluation.p24 import inputs, audit_edit, score_row, feasible, summarize
from memory_lab.adapters.local import offline_model
from memory_lab.telemetry.files import digest, read_rows, write_json, write_rows


PAIRS = {'legacy_gated':'legacy', 'gated':'diverse'}


def observed(events, meta):
    """Attribute actual completion requests, not would-call decisions, to their policy spans."""
    policies = {}
    requests = {}
    usage = {}
    initial, http = 0, 0
    for e in events:
        if e['run_id'] != meta['run_id'] or e['trace_id'] != meta['trace_id']:
            raise ValueError('Unrelated event')
        op, sid = e['operation'], e['span_id']
        if op == 'policy.start':
            key = (e['task_id'], e['data']['mode'])
            if sid in policies or key in usage:
                raise ValueError('Duplicate policy')
            policies[sid] = key
            usage[key] = dict(calls=0, prompt=0, output=0, responses=0)
        elif op == 'reselect.call.start':
            key = policies[e['parent_span_id']]
            if key[0] != e['task_id'] or sid in requests:
                raise ValueError('Mismatched review scope')
            requests[sid] = key
            usage[key]['calls'] += 1
        elif op == 'reselect.response':
            key = requests[sid]
            usage[key]['responses'] += 1
            usage[key]['prompt'] += e['data']['usage']['prompt_tokens']
            usage[key]['output'] += e['data']['usage']['completion_tokens']
        elif op == 'model.call.start':
            initial += 1
        elif op == 'model.http':
            http += 1
    if (initial != meta['annotation_calls'] or len(requests) != meta['review_calls']
            or http != initial + len(requests) or http != meta['model_calls']['query']
            or any(u['responses'] != u['calls'] or u['calls']>1 for u in usage.values())):
        raise ValueError('Incomplete request accounting')
    return usage


def check_pair(row, initial, control, request, cfg):
    if any(row[k] != initial[k] for k in ('anchors','primary','pool','support','budget','before_tokens')):
        raise ValueError('Different starting conditions')
    ids = row['shortlist']
    if len(ids) > cfg['shortlist'] or (control and control['shortlist'] != ids):
        raise ValueError('Shortlist or paired gate mismatch')
    if row['review_calls'] != request['calls'] or (not row['review'] and
            (row['review_calls'] or row['status']!='skipped' or row['action']!='keep' or row['offered'])):
        raise ValueError('Decision does not match real calls')
    if row['method'] in ('fit','diverse','gated') and (set(ids)!=set(row['options'])
            or any(not row['options'][mid] for mid in ids)):
        raise ValueError('Infeasible shortlist')
    if row['method']!='legacy' and row['added'] is not None:
        if row['removed'] not in row['options'].get(row['added'], []):
            raise ValueError('Unauthorized replacement')


def audit(folder, path):
    meta = json.loads((folder/'manifest.json').read_bytes())
    cfg = meta['config']
    if (meta['status']!='complete' or digest(folder/'trace.jsonl')!=meta['trace_sha256']
            or cfg['budgets'] != [512] or cfg['shortlist'] != 12 or cfg['k'] != 4):
        raise ValueError('Incomplete or incompatible trial')
    sources, required, gold_hash = inputs(path,folder,meta)
    trace = read_rows(folder/'trace.jsonl')
    table = {(r['task_id'], r['method']):r for r in trace}
    usage = observed(read_rows(folder/'events.jsonl'),meta)
    expected = {(tid,mode) for tid in sources for mode in cfg['modes']}
    modes = cfg['modes']
    if (not modes or len(set(modes)) != len(modes) or (len(modes)>1 and 'legacy' not in modes)
            or len(table)!=len(trace) or table.keys()!=expected or usage.keys()!=expected):
        raise ValueError('Incomplete trial matrix')
    results = []
    with offline_model(cfg['tokenizer']) as (api,sha):
        if sha!=meta['model_digest']:
            raise ValueError('Tokenizer mismatch')
        @lru_cache(maxsize=4096)
        def count(text):
            return api.count(text) if text else 0
        for (tid,mode), row in table.items():
            before = table[tid,'legacy'] if len(modes)>1 else row
            check_pair(row,before,table.get((tid,PAIRS.get(mode))),usage[tid,mode],cfg)
            if row['budget']!=512 or (cfg['synthetic'] and row['anchors']!=list(sources[tid])[:4]):
                raise ValueError('Changed initial budget or scope')
            audit_edit(row,sources[tid],count,4)
            # Independently reconstruct every declared append or swap and measure the final string.
            for mid, moves in row['options'].items():
                if mid not in row['shortlist'] or not moves or len(set(moves))!=len(moves):
                    raise ValueError('Invalid feasibility list')
                for drop in moves:
                    if drop is not None and drop not in row['anchors']:
                        raise ValueError('Unknown drop ID')
                    choice = [a for a in row['anchors'] if a != drop]+[mid]
                    text = '\n'.join(f'[{m}@v1] {sources[tid][m][0]}{sources[tid][m][1]}' for m in choice)
                    if len(choice)>4 or count(text)>512:
                        raise ValueError('Infeasible edit')
            scored = score_row(row, required[tid])
            scored.update(feasible=feasible(row,sources[tid],required[tid],count,4),
                          reason=row['reason'], calls=usage[tid,mode]['calls'])
            results.append(scored)
    stats = summarize(results)
    look = {(r['task_id'],r['method']):r for r in results}
    for summary in stats:
        mode = summary['method']
        rows = [table[t,mode] for t in sources]
        window = [usage[t,mode] for t in sources]
        elapsed = sorted(r['total_ns']/1e6 for r in rows)
        calls = sum(w['calls'] for w in window)
        summary.update(review_calls=calls, total_calls=meta['annotation_calls']+calls,
            review_in=sum(u['prompt'] for u in window), review_out=sum(u['output'] for u in window),
            average_stage_ms=mean(elapsed),p95_stage_ms=elapsed[ceil(.95*len(elapsed))-1],
            average_filter_ms=mean(r['filter_ns']/1e6 for r in rows),
            average_review_ms=mean(r['review_ns']/1e6 for r in rows),
            submitted=sum(len(r['shortlist']) for r in rows if r['review_calls']),
            shortlist_size=mean(len(r['shortlist']) for r in rows),
            sessions=mean(r['sessions'] for r in rows),
            reasons=dict(Counter(r['reason'] for r in rows)),status=dict(Counter(r['status'] for r in rows)),
            diagnostic_only={s:sum(look[t,mode]['feasible'][s] for t in sources)
                             for s in ('pool','shortlist','offered')})
        if mode in PAIRS and PAIRS[mode] in modes:
            parent=PAIRS[mode]
            summary['gate_pair']=dict(parent=parent,
                losses=[t for t in sources if look[t,parent]['complete'] and not look[t,mode]['complete']],
                wins=[t for t in sources if not look[t,parent]['complete'] and look[t,mode]['complete']],
                changed=[t for t in sources if table[t,parent]['ids']!=table[t,mode]['ids']])
    write_rows(folder/'scores.jsonl',results)
    write_rows(folder/'failures.jsonl',[r for r in results if not r['complete']])
    write_json(folder/'metrics.json',stats)
    write_json(folder/'audit.json',dict(gold_sha256=gold_hash,scorer_sha256=digest(Path(__file__)),
               trace_sha256=meta['trace_sha256'],events_sha256=digest(folder/'events.jsonl'),
               metrics_sha256=digest(folder/'metrics.json'),token_checks=len(trace),
               token_requests=count.cache_info().misses,review_calls=meta['review_calls']))
    return stats


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path',type=Path)
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    for r in audit(args.folder,args.path):
        print(r['method'],r['complete'],r['hits'],r['review_calls'],r['total_calls'],
              round(r['average_stage_ms'],1),r['wins'],r['losses'],r['diagnostic_only'])
