"""Post-selection audit for paired edits. Gold is used here only, never by the selector."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from evaluation.longmemeval import SHA, sample, split_row
from memory_lab.adapters.local import offline_model
from memory_lab.telemetry.files import digest, read_rows, write_json, write_rows


def fingerprint(s):
    return sha256(s.encode()).hexdigest()


def achieved(requirements, ids):
    chosen = set(ids)
    return {i for i, alternatives in enumerate(requirements) if chosen.intersection(alternatives)}


def audit_edit(row, sources, count, k):
    """Reconstruct the serialized context without invoking the selection policy."""
    original, final = row['anchors'], row['ids']
    pool, offered, allowed = row['pool'], row['offered'], row['shortlist']
    add, drop = row['added'], row['removed']
    if (any(len(ids) != len(set(ids)) for ids in (pool, original, final, allowed, row['primary']))
            or not set(original) <= set(row['primary']) <= set(pool) <= sources.keys()
            or not set(offered) <= set(allowed) <= set(pool)-set(original)
            or set(row['support']) != set(original) or len(final)>max(k, len(original))):
        raise ValueError('Invalid candidate or selection scope')
    if row['proposed_drop'] not in (None, *original) or (add is not None and row['status'] != 'proposed'):
        raise ValueError('Invalid proposal binding')
    if add is None:
        if drop is not None or row['action']!='keep' or final != original:
            raise ValueError('Unexpected removal')
    else:
        if (row['method']=='keep' or add not in offered or add in original
                or final != [mid for mid in original if mid!=drop]+[add]):
            raise ValueError('Unexpected substitution or order')
        if drop is None:
            if row['action']!='append' or len(original)>=k:
                raise ValueError('Invalid append')
        else:
            if (row['method']=='append' or drop not in original or row['action']!='swap'
                    or drop in row['locks'] or len(original)>k):
                raise ValueError('Protected or excessive change')
            target = row['proposed_drop']
            if ((row['method']=='swap' or target is not None) and drop!=target
                    or row['method']=='fallback' and target is None and drop not in row['weak']):
                raise ValueError('Unapproved swap target')
            remaining = set().union(*(row['support'][m] for m in original if m!=drop))
            if not set(row['support'][drop]) <= remaining:
                raise ValueError('Loss of unique labelled support')
    for mid, ref, quote_hash in zip(offered, row['evidence'], row['quote_hashes'], strict=True):
        key, start, size = ref
        body = sources[mid][1]
        if (key != mid or not 0<=start<start+size<=len(body)
                or fingerprint(body[start:start+size])!=quote_hash):
            raise ValueError('Invalid quotation provenance')
    def text(ids):
        return '\n'.join(f'[{mid}@v1] {sources[mid][0]}{sources[mid][1]}' for mid in ids)
    before, after = text(original), text(final)
    if (fingerprint(after)!=row['context_sha256'] or count(before)!=row['before_tokens']
            or count(after)!=row['tokens'] or max(row['before_tokens'],row['tokens'])>row['budget']):
        raise ValueError('Unexpected context cost or hash')


def feasible(row, sources, requirements, count, k):
    """Gold-assisted diagnostic, not a selection policy. Keep order; add at most one."""
    anchors = row['anchors']
    missing = set(range(len(requirements))) - achieved(requirements, anchors)
    stages = ('pool', 'shortlist', 'offered')
    if not missing:
        return dict.fromkeys(stages, True)
    if len(anchors) > k:
        return dict.fromkeys(stages, False)
    eligible = set(row['pool']) - set(anchors)
    for i in missing:
        eligible.intersection_update(requirements[i])
    fits = set()
    for add in sorted(eligible):
        for drop in [None, *anchors]:
            trial = [mid for mid in anchors if mid != drop] + [add]
            if len(trial) > k or len(achieved(requirements,trial)) != len(requirements):
                continue
            text = chr(10).join(f'[{mid}@v1] {sources[mid][0]}{sources[mid][1]}' for mid in trial)
            if count(text) <= row['budget']:
                fits.add(add)
                break
    return {stage:bool(fits.intersection(row[stage])) for stage in stages}


def score_row(row, requirements):
    if not requirements or any(not ids for ids in requirements):
        raise ValueError('Empty requirement')
    before = achieved(requirements, row['anchors'])
    after = achieved(requirements, row['ids'])
    n = len(requirements)
    stages = dict(pool=row['pool'], shortlist=row['anchors']+row['shortlist'],
                  proposed=row['anchors']+row['offered'])
    return dict(task_id=row['task_id'], method=row['method'], budget=row['budget'],
                before=len(before), hits=len(after), total=n, complete=len(after)==n,
                won=len(before)<n==len(after), lost=len(after)<n==len(before),
                recovered=sorted(after-before), displaced=sorted(before-after),
                missing=sorted(set(range(n))-after), action=row['action'], tokens=row['tokens'],
                added=row['added'],removed=row['removed'],status=row['status'],
                ceilings={key:len(achieved(requirements,ids))==n for key,ids in stages.items()})


def summarize(rows):
    result = []
    for budget, mode in sorted({(r['budget'],r['method']) for r in rows}):
        group=[r for r in rows if r['budget']==budget and r['method']==mode]
        result.append(dict(budget=budget, method=mode, n=len(group),
            complete=sum(r['complete'] for r in group), total=sum(r['total'] for r in group),
            hits=sum(r['hits'] for r in group), mean_coverage=mean(r['hits']/r['total'] for r in group),
            mean_tokens=mean(r['tokens'] for r in group), actions=dict(Counter(r['action'] for r in group)),
            recovered=sum(len(r['recovered']) for r in group), displaced=sum(len(r['displaced']) for r in group),
            wins=[r['task_id'] for r in group if r['won']], losses=[r['task_id'] for r in group if r['lost']],
            ceilings={s:sum(r['ceilings'][s] for r in group) for s in ('pool','shortlist','proposed')}))
    return result


def inputs(path, folder, meta):
    if meta['config']['synthetic']:
        if digest(path/'cases.jsonl')!=meta['data_sha256']:
            raise ValueError('Different cases')
        cases, gold = read_rows(path/'cases.jsonl'), read_rows(path/'gold.jsonl')
        sources={r['task_id']:{mid:('May user: ',text) for mid,text in r['messages']} for r in cases}
        required={r['task_id']:r['requirements'] for r in gold}
        if (not cases or len(sources)!=len(cases) or len(gold)!=len(required) or required.keys()!=sources.keys()
                or any(not set(ids)<=sources[t].keys() for t,groups in required.items() for ids in groups)):
            raise ValueError('Invalid synthetic sources or gold')
        return sources, required, digest(path/'gold.jsonl')
    if digest(path)!=SHA or meta['data_sha256']!=SHA or digest(folder/'split.json')!=meta['split_sha256']:
        raise ValueError('Different public task set')
    pairs=[split_row(r, f'D{i:02}') for i,r in enumerate(sample(json.loads(path.read_bytes())),1)]
    if [g for _,g in pairs]!=read_rows(folder/'gold.jsonl'):
        raise ValueError('Changed evidence labels')
    sources={t['task_id']:{m['id']:(f"{s['date']} {m['role']}: ",m['content']) for s in t['sessions']
                          for m in s['messages']} for t,_ in pairs}
    return sources, {g['task_id']:[[m] for m in g['turns']] for _,g in pairs}, digest(folder/'gold.jsonl')


def audit(folder, path):
    meta=json.loads((folder/'manifest.json').read_bytes())
    if meta['status']!='complete' or digest(folder/'trace.jsonl')!=meta['trace_sha256']:
        raise ValueError('Changed or incomplete run')
    config=meta['config']
    sources, required, gold_hash=inputs(path,folder,meta)
    trace=read_rows(folder/'trace.jsonl')
    expected={(t,b,m) for t in sources for b in config['budgets'] for m in config['modes']}
    by_key={(r['task_id'],r['budget'],r['method']):r for r in trace}
    if set(by_key)!=expected or len(by_key)!=len(trace):
        raise ValueError('Unpaired results')
    results, capacity_rows = [], []
    with offline_model(config['tokenizer']) as (api,sha):
        if sha!=meta['model_digest']:
            raise ValueError('Tokenizer mismatch')
        @lru_cache(maxsize=1024)
        def count(s):
            return api.count(s) if s else 0
        for row in trace:
            t,b=row['task_id'],row['budget']
            control=by_key[t,b,'keep']
            if any(row[key]!=control[key] for key in ('anchors','pool','primary','support','shortlist',
                    'proposed_drop','offered','evidence','quote_hashes','status','before_tokens')):
                raise ValueError('Non-paired selection or proposal')
            if config['synthetic'] and row['anchors']!=list(sources[t])[:config['k']]:
                raise ValueError('Changed synthetic selection')
            audit_edit(row,sources[t],count,config['k'])
            results.append(score_row(row,required[t]))
            if row['method'] == 'keep':
                capacity_rows.append(dict(task_id=t, budget=b,
                    **feasible(row, sources[t], required[t], count, config['k'])))
    write_json(folder/'capacity.json',dict(diagnostic_only=True,trace_sha256=meta['trace_sha256'],
               by_budget={str(b):{stage:sum(r[stage] for r in capacity_rows if r['budget']==b)
                                   for stage in ('pool','shortlist','offered')} for b in config['budgets']},
               rows=capacity_rows))
    metrics=summarize(results)
    write_rows(folder/'scores.jsonl',results)
    write_rows(folder/'failures.jsonl',[r for r in results if not r['complete']])
    write_json(folder/'metrics.json',metrics)
    write_json(folder/'audit.json',dict(gold_sha256=gold_hash, trace_sha256=meta['trace_sha256'],
               scorer_sha256=digest(Path(__file__)),metrics_sha256=digest(folder/'metrics.json'),
               token_checks=len(trace),calls=count.cache_info().misses))
    return metrics


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path',type=Path)
    parser.add_argument('folders',type=Path,nargs='+')
    args=parser.parse_args()
    for folder in args.folders:
        for r in audit(folder,args.path):
            print(folder.name,r['method'],r['budget'],r['complete'],r['hits'],r['total'],
                  r['actions'],r['wins'],r['losses'],round(r['mean_tokens'],2),r['ceilings'])
