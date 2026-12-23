"""Post-run verification. A citation, a literal quote and a supported fact are not equivalent."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from evaluation.longmemeval import SHA, sample, split_row
from memory_lab.telemetry.files import digest, read_rows, write_json, write_rows


def read_decisions(path):
    record = json.loads(path.read_bytes())
    if record['data_sha256'] != SHA:
        raise ValueError('Review belongs to different data')
    result = {}
    for tid, mid, version, length, ranges, retained, reason in record['rows']:
        key = (tid, mid, version, length, tuple(map(tuple, ranges)))
        if key in result or type(retained) is not bool or not reason or not ranges:
            raise ValueError('Invalid span review')
        result[key] = retained
    return result


def reconstruct(row, sources, anchors, cap, k):
    """Rebuild each exact, independent source slice; do not concatenate evidence across gaps."""
    ids, whole, pool = row['ids'], row['whole'], row['pool']
    if (whole != anchors or ids[:len(anchors)] != anchors or len(set(ids)) != len(ids)
            or not set(ids) <= set(pool) <= sources.keys() or len(pool) != len(set(pool))
            or len(ids) > max(k, len(anchors)) or not 0 <= row['tokens'] <= row['budget']):
        raise ValueError('Invalid anchors, pool or budget')
    by_id = defaultdict(list)
    for o in row['offsets']:
        mid, lo, hi = o['id'], o['start'], o['end']
        if mid in whole or mid not in row['overflow'] or mid not in ids:
            raise ValueError('Not an overflow source')
        version, _, body = sources[mid]
        if (o['version'] != version or o['length'] != len(body) or not 0 <= lo < hi <= len(body)
                or (lo == 0 and hi == len(body)) or len(by_id[mid]) >= cap
                or (by_id[mid] and lo < by_id[mid][-1][1])):
            raise ValueError('Invalid citation version, order or range')
        by_id[mid].append((lo, hi))
    if list(by_id) != ids[len(whole):]:
        raise ValueError('Missing citation')
    lines, visible = [], {}
    for mid in ids:
        v, header, body = sources[mid]
        if mid in whole:
            lines.append(f'[{mid}@v{v}] {header}{body}')
            visible[mid] = [body]
        else:
            visible[mid] = []
            for lo, hi in by_id[mid]:
                piece = body[lo:hi]
                lines.append(f'{header}[{mid}@v{v}:{lo}-{hi}] {piece}')
                visible[mid].append(piece)
    text = '\n'.join(lines)
    if sha256(text.encode()).hexdigest() != row['context_sha256']:
        raise ValueError('Context fingerprint mismatch')
    return visible, by_id, text


def assess(row, sources, required, anchors, cfg, reviews=None):
    cap = cfg['max_parts'][row['method']]
    visible, ranges, _ = reconstruct(row, sources, anchors, cap, cfg['k'])
    lost, reviewed = [], []
    if reviews is None:  # synthetic: every reference must fit inside one displayed part
        total = sum(len(qs) for qs in required.values())
        for mid, quotes in required.items():
            for n, quote in enumerate(quotes):
                if not quote or quote not in sources[mid][2]:
                    raise ValueError('Bad reference quotation')
                if not any(quote in piece for piece in visible.get(mid, [])):
                    lost.append([mid, n])
    else:  # public: full marked body or an explicitly reviewed group of exact spans
        total = len(required)
        for mid in sorted(required):
            if mid not in visible:
                lost.append(mid)
            elif mid in ranges:
                v, _, body = sources[mid]
                key = (row['task_id'], mid, v, len(body), tuple(ranges[mid]))
                if key not in reviews:
                    raise ValueError(f'Unreviewed necessary excerpt {key}')
                reviewed.append(key)
                if not reviews[key]:
                    lost.append(mid)
    if total == 0:
        raise ValueError('Unscorable task')
    return dict(task_id=row['task_id'], method=row['method'], budget=row['budget'], tokens=row['tokens'],
                pool_complete=set(required) <= set(row['pool']), id_complete=set(required) <= set(visible),
                verified=not lost, total=total, hits=total-len(lost), missing=lost, reviewed=reviewed,
                supplemented=bool(ranges), multipart=any(len(v)>1 for v in ranges.values()))


def aggregate(results):
    groups = defaultdict(list)
    for result in results:
        groups[result['budget'], result['method']].append(result)
    return [dict(budget=b, method=m, n=len(rows), mean_tokens=mean(r['tokens'] for r in rows),
                 mean_coverage=mean(r['hits']/r['total'] for r in rows),
                 **{key:sum(r[key] for r in rows) for key in ('pool_complete', 'id_complete',
                    'verified', 'total', 'hits', 'supplemented', 'multipart')})
            for (b,m),rows in sorted(groups.items())]


def score(folder, path, *, review=None, snapshot=None):
    meta = json.loads((folder/'manifest.json').read_bytes())
    cfg, checks = meta['config'], None
    if (meta['status'] != 'complete' or meta['trace_sha256'] != digest(folder/'trace.jsonl')
            or meta['pools_sha256'] != digest(folder/'pools.jsonl')):
        raise ValueError('Incomplete or altered run')
    provenance = dict(trace_sha256=meta['trace_sha256'], scorer_sha256=digest(Path(__file__)))
    if cfg['route'] == 'synthetic':
        from experiments.p22_quotes import expand, FILL
        if (digest(path/'cases.jsonl') != meta['data_sha256'] or
                sha256(FILL.encode()).hexdigest() != meta['filler_sha256']):
            raise ValueError('Changed synthetic inputs')
        cases = read_rows(path/'cases.jsonl')
        gold = read_rows(path/'gold.jsonl')
        provenance.update(gold_sha256=digest(path/'gold.jsonl'))
        sources = {r['task_id']:expand(r) for r in cases}
        required = {g['task_id']:g['required'] for g in gold}
        if len(cases) != len(sources) or len(gold) != len(required):
            raise ValueError('Duplicate task')
    else:
        if (not review or not snapshot or digest(path) != SHA or meta['data_sha256'] != SHA
                or digest(folder/'split.json') != meta['split_sha256']
                or digest(snapshot/'trace.jsonl') != meta['reranker_trace']):
            raise ValueError('Incompatible snapshot or release')
        pairs = [split_row(row, f'D{i:02}') for i,row in enumerate(sample(json.loads(path.read_bytes())),1)]
        if [g for _,g in pairs] != read_rows(folder/'gold.jsonl'):
            raise ValueError('Modified scoring labels')
        sources = {t['task_id']:{m['id']:(1, f"{s['date']} {m['role']}: ", m['content'])
                                for s in t['sessions'] for m in s['messages']} for t,_ in pairs}
        required = {g['task_id']:set(g['turns']) for _,g in pairs}
        checks = read_decisions(review)
        rank = {r['task_id']:r for r in read_rows(snapshot/'trace.jsonl')}
        provenance.update(gold_sha256=digest(folder/'gold.jsonl'), review_sha256=digest(review))
    pool_rows = read_rows(folder/'pools.jsonl')
    pools = {r['task_id']:r for r in pool_rows}
    if not sources or sources.keys()!=required.keys() or pools.keys()!=sources.keys() or len(pool_rows)!=len(pools):
        raise ValueError('Inconsistent task scope')
    for tid, item in pools.items():
        if checks is None:
            expected = list(sources[tid])
        else:
            coarse = rank[tid]['order']
            ordered = [r['id'] for r in rank[tid]['ranked']]
            if item['coarse'] != coarse or item['reranked'] != ordered[:10] or set(ordered) != set(coarse):
                raise ValueError('Invalid coarse order')
            prefix = [m for m in item['direct'][:cfg['protected_prefix']] if m in coarse]
            expected = {'hybrid':item['direct'], 'interleave':coarse[:10], 'rerank':ordered[:10],
                        'protected':(prefix + [m for m in ordered if m not in prefix])[:10]}[cfg['route']]
        if item['pool'] != expected:
            raise ValueError('Unexpected candidate selection')
    trace = read_rows(folder/'trace.jsonl')
    rows = {(r['task_id'],r['budget'],r['method']):r for r in trace}
    keys = {(tid,b,m) for tid in sources for b in cfg['budgets'] for m in cfg['max_parts']}
    if rows.keys() != keys or len(rows)!=len(trace):
        raise ValueError('Missing or duplicate trials')
    results = []
    for r in trace:
        tid = r['task_id']
        if r['pool'] != pools[tid]['pool']:
            raise ValueError('Different candidate set in paired arms')
        anchors = rows[tid,r['budget'],'whole']['ids']
        results.append(assess(r, sources[tid], required[tid], anchors, cfg, checks))
    metrics = aggregate(results)
    write_json(folder/'audit.json', dict(**provenance, metrics=metrics))
    write_rows(folder/'scores.jsonl',results)
    write_rows(folder/'failures.jsonl',[r for r in results if not r['verified']])
    write_json(folder/'metrics.json', metrics)
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('folders', nargs='+', type=Path)
    parser.add_argument('--snapshot', type=Path)
    parser.add_argument('--review', type=Path)
    args = parser.parse_args()
    for folder in args.folders:
        rows = score(folder,args.path,review=args.review,snapshot=args.snapshot)
        print(folder.name, 'budget / mode / source / verified / hits / total / mean tokens')
        for r in rows:
            print(r['budget'],r['method'],r['id_complete'],r['verified'],r['hits'],r['total'],round(r['mean_tokens'],1))
