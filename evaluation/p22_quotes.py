"""Offline scoring for synthetic quotation stress cases. No gold access by the ranker."""
from memory_lab.telemetry.files import read_rows


def score(traces, sources, gold_path):
    gold = read_rows(gold_path)
    expected = {r['task_id']: r['required'] for r in gold}
    if not expected or len(expected) != len(gold) or set(expected) != set(sources):
        raise ValueError('Synthetic task mismatch')
    results = []
    for row in traces:
        tid = row['task_id']
        required = expected[tid]
        chosen = {}
        if (row['budget'] != 512 or not 0 <= row['tokens'] <= row['budget']
                or [s['id'] for s in row['offsets']] != row['ids']):
            raise ValueError('Invalid budget or source sequence')
        for span in row['offsets']:
            key = span['id']
            version, _, body = sources[tid][key]
            a, b = span['start'], span['end']
            if (key in chosen or span['version'] != version or span['length'] != len(body)
                    or not 0 <= a < b <= len(body)
                    or (row['mode'] == 'whole' and (a, b) != (0, len(body)))):
                raise ValueError('Stale or invalid quotation source')
            chosen[key] = body[a:b]
        missing = []
        total = 0
        for key, quotes in required.items():
            for index, quote in enumerate(quotes):
                if not quote or quote not in sources[tid][key][2]:
                    raise ValueError('Invalid reference quotation')
                total += 1
                if quote not in chosen.get(key, ''):
                    missing.append([key, index])
        results.append(dict(task_id=tid, mode=row['mode'], source_complete=set(required) <= chosen.keys(),
                            quote_complete=not missing, found=total-len(missing), total=total,
                            missing=missing, tokens=row['tokens']))
    metrics = []
    for mode in ('whole', 'span'):
        group = [r for r in results if r['mode'] == mode]
        if sorted(r['task_id'] for r in group) != sorted(expected):
            raise ValueError('Incomplete or duplicated synthetic results')
        metrics.append(dict(mode=mode, n=len(group), source_complete=sum(r['source_complete'] for r in group),
                            quote_complete=sum(r['quote_complete'] for r in group),
                            found=sum(r['found'] for r in group), total=sum(r['total'] for r in group),
                            mean_tokens=sum(r['tokens'] for r in group)/len(group)))
    if len(results) != 2 * len(expected):
        raise ValueError('Unexpected synthetic arm')
    return results, metrics
