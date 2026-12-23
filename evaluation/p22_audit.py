"""Post-run audit: verify exact source, context and offsets; never serve review data to retrieval."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from evaluation.longmemeval import SHA, sample, split_row, evaluate
from memory_lab.telemetry.files import digest, read_rows, write_json


def decisions(path, snapshot):
    data = json.loads(path.read_bytes())
    if data['rank_trace_sha256'] != digest(snapshot/'trace.jsonl'):
        raise ValueError('Review belongs to a different reranking snapshot')
    checks = {}
    for *coords, ok, note in data['rows']:
        if len(coords) != 6 or tuple(coords) in checks or type(ok) is not bool or not note:
            raise ValueError('Invalid review record')
        checks[tuple(coords)] = ok
    return checks


def verify_row(row, sources, required, checks, *, partial):
    tid, ids, pool = row['task_id'], row['ids'], row['pool']
    if (len(set(pool)) != len(pool) or not set(ids) <= set(pool) or len(set(ids)) != len(ids)
            or [o['id'] for o in row['offsets']] != ids or not 0 <= row['tokens'] <= row['budget']):
        raise ValueError('Invalid selection')
    lines, lost, full, reviewed = [], set(), set(), []
    for o in row['offsets']:
        mid, version, start, end = (o[k] for k in ('id', 'version', 'start', 'end'))
        date, role, body = sources[mid]
        if version != 1 or len(body) != o['length'] or not 0 <= start < end <= len(body):
            raise ValueError('Invalid evidence provenance')
        if start == 0 and end == len(body):
            lines.append(f'[{mid}@v{version}] {date} {role}: {body}')
            full.add(mid)
        else:
            if not partial:
                raise ValueError('Truncated whole-message control')
            lines.append(f'{date} {role}: [{mid}@v{version}:{start}-{end}] {body[start:end]}')
            if mid in required:
                coord = (tid, mid, version, start, end, len(body))
                if coord not in checks:
                    raise ValueError('Unreviewed required span')
                reviewed.append(coord)
                if not checks[coord]:
                    lost.add(mid)
    if sha256('\n'.join(lines).encode()).hexdigest() != row['context_sha256']:
        raise ValueError('Source reconstruction differs from budgeted context')
    found = set(ids) & required
    return dict(task_id=tid, source_complete=required <= found, whole_complete=required <= full,
                verified_complete=required <= (found-lost), hit_count=len(found-lost),
                missing=sorted(required-(found-lost)), lost_in_slice=sorted(lost), reviewed=reviewed,
                coarse_complete=required <= set(row['coarse']), pool_complete=required <= set(pool),
                coarse_hits=len(required.intersection(row['coarse'])), pool_hits=len(required.intersection(pool)),
                tokens=row['tokens'])


def audit(folder, snapshot, pairs, checks):
    meta = json.loads((folder/'manifest.json').read_bytes())
    cfg = meta['passages']
    if (meta['status'] != 'complete' or meta['data_sha256'] != SHA
            or meta['trace_sha256'] != digest(folder/'trace.jsonl')
            or meta['split_sha256'] != digest(folder/'split.json')
            or cfg['trace_sha256'] != digest(snapshot/'trace.jsonl')
            or [g for _, g in pairs] != read_rows(folder/'gold.jsonl')):
        raise ValueError('Incompatible inputs or changed run')
    ranks = {r['task_id']: r for r in read_rows(snapshot/'trace.jsonl')}
    raw = {t['task_id']:{m['id']:(s['date'],m['role'],m['content'])
                        for s in t['sessions'] for m in s['messages']} for t,_ in pairs}
    required = {g['task_id']:set(g['turns']) for _,g in pairs}
    trace = read_rows(folder/'trace.jsonl')
    scores, metrics = evaluate(trace, [g for _,g in pairs])
    if scores != read_rows(folder/'scores.jsonl') or metrics != json.loads((folder/'metrics.json').read_bytes()):
        raise ValueError('Source-ID scores do not reproduce')
    groups = defaultdict(list)
    for r in trace:
        if r['stage'] == 'session':
            continue
        tid = r['task_id']
        ranking = ranks[tid]
        coarse = ranking['order'][:cfg['depth']]
        refs = {x['id']:x for x in ranking['ranked'] if x['id'] in coarse}
        pool = list(refs)[:10] if cfg['reorder'] else coarse[:10]
        if r['coarse'] != coarse or r['pool'] != pool:
            raise ValueError('Inconsistent rerank pool')
        if cfg['excerpt'] and any(any(o[k] != refs[o['id']][k] for k in ('version','start','end'))
                                  for o in r['offsets']):
            raise ValueError('Snippet differs from frozen span')
        if required[tid]:
            check = verify_row(r, raw[tid], required[tid], checks, partial=cfg['excerpt'])
            groups[r['method'],r['budget']].append(check)
    expected = {(m, b) for m in meta['config']['strategies'] for b in meta['config']['budgets']}
    if groups.keys() != expected:
        raise ValueError('Incomplete experiment matrix')
    result = []
    for (method, budget), rows in sorted(groups.items()):
        if sorted(x['task_id'] for x in rows) != sorted(k for k, v in required.items() if v):
            raise ValueError('Missing or repeated question')
        counts = {name:sum(r[name] for r in rows) for name in (
            'coarse_complete', 'coarse_hits', 'pool_complete', 'pool_hits', 'source_complete',
            'whole_complete', 'verified_complete', 'hit_count')}
        result.append(dict(method=method, budget=budget, n=len(rows), **counts,
                           mean_tokens=sum(r['tokens'] for r in rows)/len(rows), details=rows))
    return result


def reviewed_losses(folder, meta, traces, gold):
    """Return dropped source IDs by trace; do not let a span masquerade as a whole hit."""
    if not meta.get('passages', {}).get('excerpt'):
        return {}
    report = folder/'audit.json'
    if not report.is_file():
        raise ValueError('Run evaluation.p22_audit before comparing or displaying excerpts')
    saved = json.loads(report.read_bytes())
    if saved['trace_sha256'] != meta['trace_sha256'] or not saved.get('decisions_sha256'):
        raise ValueError('Audit does not match trace')
    needs = {g['task_id']: set(g['turns']) for g in gold}
    expected = {(r['task_id'], r['method'], r['budget']): r for r in traces
                if r['stage'] == 'message' and needs[r['task_id']]}
    losses = {}
    for group in saved['results']:
        for detail in group['details']:
            tid = detail['task_id']
            key = tid, group['method'], group['budget']
            if key not in expected or key in losses:
                raise ValueError('Unknown or duplicate audit result')
            row = expected[key]
            clipped = {(tid, o['id'], o['version'], o['start'], o['end'], o['length'])
                       for o in row['offsets'] if o['id'] in needs[tid]
                       and (o['start'] != 0 or o['end'] != o['length'])}
            lost = set(detail['lost_in_slice'])
            missing = (needs[tid] - set(row['ids'])) | lost
            if (clipped != {tuple(ref) for ref in detail['reviewed']}
                    or not lost <= {ref[1] for ref in clipped}
                    or sorted(missing) != detail['missing']
                    or detail['verified_complete'] != (not missing)):
                raise ValueError('Audit content or offsets do not match trace')
            losses[key] = lost
    if losses.keys() != expected.keys():
        raise ValueError('Missing audit result')
    return losses


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('review', type=Path)
    parser.add_argument('folders', type=Path, nargs='+')
    args = parser.parse_args()
    if digest(args.data) != SHA:
        raise ValueError('Unexpected evaluation data')
    pairs = [split_row(r, f'D{i:02}') for i,r in enumerate(sample(json.loads(args.data.read_bytes())),1)]
    checks = decisions(args.review, args.snapshot)
    for folder in args.folders:
        result = audit(folder, args.snapshot, pairs, checks)
        write_json(folder/'audit.json', dict(decisions_sha256=digest(args.review),
                   trace_sha256=digest(folder/'trace.jsonl'), results=result))
        print(folder.name, 'coarse/pool',result[0]['coarse_complete'],result[0]['pool_complete'],
              'budget, whole, source ID, reviewed, hits, mean tokens:',
              [(r['budget'],r['whole_complete'],r['source_complete'],r['verified_complete'],r['hit_count'],
                round(r['mean_tokens'],1)) for r in result if r['method']=='gap_safe'])
