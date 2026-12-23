"""Offline comparison of finished LongMemEval runs. Never called by retrieval."""
import argparse
import json
from pathlib import Path

from memory_lab.telemetry.files import digest, read_rows, write_json
from memory_lab.retrieval.semantic import MODES as VECTOR_MODES
from evaluation.p22_audit import reviewed_losses


def _index(traces, tasks):
    pools, selections, combinations = {}, {}, set()
    for row in traces:
        if row['stage'] == 'session':
            continue
        tid, budget = row['task_id'], row['budget']
        key = row['method'], budget
        ids, pool = row['ids'], row['pool']
        if (row['stage'] != 'message' or tid not in tasks or not 0 <= row['tokens'] <= budget
                or len(ids) != len(set(ids)) or len(pool) != len(set(pool)) or len(pool) > 10
                or not set(ids) <= set(pool) or pools.setdefault(tid, pool) != pool):
            raise ValueError('Invalid candidate pool, selection or budget')
        if (tid, key) in combinations:
            raise ValueError('Duplicated result')
        combinations.add((tid, key))
        selections.setdefault(key, {})[tid] = ids
    if not selections or any(set(group) != tasks for group in selections.values()):
        raise ValueError('Missing task results')
    return pools, selections


def _delta(before, after, answers):
    rows = []
    for tid, row in answers.items():
        required = set(row['turns'])
        if not required:
            continue
        missing_a = required - set(before[tid])
        missing_b = required - set(after[tid])
        rows.append(dict(task_id=tid, category=row['category'], required=len(required),
                         missing_before=sorted(missing_a), missing_after=sorted(missing_b),
                         recovered=sorted(missing_a - missing_b), displaced=sorted(missing_b - missing_a)))
    # Count per task: positional message identifiers are reused across histories.
    total = sum(r['required'] for r in rows)
    result = dict(n=len(rows), total=total, details=rows)
    for side in ('before', 'after'):
        sizes = [len(r['missing_' + side]) for r in rows]
        result[side] = dict(complete=sizes.count(0), hits=total-sum(sizes))
    for name in ('recovered', 'displaced'):
        result[name] = sum(len(r[name]) for r in rows)
    result['wins'] = [r['task_id'] for r in rows if r['missing_before'] and not r['missing_after']]
    result['losses'] = [r['task_id'] for r in rows if r['missing_after'] and not r['missing_before']]
    return result


def compare(before, after, gold):
    answers = {row['task_id']: row for row in gold}
    if not answers or len(answers) != len(gold):
        raise ValueError('Missing or duplicated tasks')
    pool_a, a = _index(before, set(answers))
    pool_b, b = _index(after, set(answers))
    if a.keys() != b.keys():
        raise ValueError('Strategy or budget mismatch')
    return dict(pool=_delta(pool_a, pool_b, answers),
                selections=[dict(method=k[0], budget=k[1], **_delta(a[k], b[k], answers))
                            for k in sorted(a)])


def _load(folder):
    meta = json.loads((folder / 'manifest.json').read_bytes())
    if (meta['status'] != 'complete' or meta['trace_sha256'] != digest(folder / 'trace.jsonl')
            or meta['split_sha256'] != digest(folder / 'split.json')):
        raise ValueError('Changed or unfinished experiment')
    config = meta['config'].copy()
    recall = config.pop('recall', 'bm25')
    for name in ('session_depth', 'direct_prefix'):
        config.pop(name, None)
    trace = read_rows(folder / 'trace.jsonl')
    gold = read_rows(folder / 'gold.jsonl')
    split = json.loads((folder / 'split.json').read_bytes())
    if [{k: g[k] for k in ('task_id', 'question_id', 'category')} for g in gold] != split:
        raise ValueError('Different task assignments')
    expected = {(m, b) for m in config['strategies'] for b in config['budgets']}
    if {(t['method'], t['budget']) for t in trace if t['stage'] == 'message'} != expected:
        raise ValueError('Incomplete strategy matrix')
    losses = reviewed_losses(folder, meta, trace, gold)
    for row in trace:
        if row['stage'] == 'message':
            dropped = losses.get((row['task_id'], row['method'], row['budget']), set())
            row['ids'] = [mid for mid in row['ids'] if mid not in dropped]
    signature = (meta['data_sha256'], split, meta['model_digest'], meta.get('tokenizer_digest'), config, gold)
    return recall, trace, signature


def compare_runs(before, after):
    old, a, sig_a = _load(before)
    new, b, sig_b = _load(after)
    if old == new or sig_a != sig_b:
        raise ValueError('Expected matching experiments differing only in retrieval')
    shared, snapshots = [], set()
    for route, folder in ((old, before), (new, after)):
        manifest = json.loads((folder/'manifest.json').read_bytes())
        if 'passages' in manifest:
            snapshots.add(manifest['passages']['trace_sha256'])
        if route in VECTOR_MODES or 'passages' in manifest:
            source = manifest.get('embedding_index')
            if not source or not source.get('trace_sha256') or not source.get('config'):
                raise ValueError('Missing embedding provenance')
            shared.append((source['trace_sha256'], source['config']))
    if len(snapshots) > 1:
        raise ValueError('Different ranking snapshots')
    if len(shared) == 2 and shared[0] != shared[1]:
        raise ValueError('Different embedding snapshots')
    result = compare(a, b, sig_a[-1])
    result.update(baseline=before.name, experiment=after.name, before_route=old, after_route=new,
                  baseline_trace=digest(before / 'trace.jsonl'), experiment_trace=digest(after / 'trace.jsonl'))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('experiment', type=Path)
    args = parser.parse_args()
    report = compare_runs(args.baseline, args.experiment)
    filename = 'paired.json' if report['before_route'] == 'hybrid' else 'paired-' + args.baseline.name + '.json'
    write_json(args.experiment / filename, report)
    for row in (report['pool'], *report['selections']):
        print(row.get('method', 'pool'), row.get('budget', 10),
              row['before'], row['after'], 'recovered', row['recovered'], 'displaced', row['displaced'],
              'wins', row['wins'], 'losses', row['losses'])
