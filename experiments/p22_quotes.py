"""Reproducible 512-token synthetic whole-message vs. single-passage check."""
import argparse
from pathlib import Path

from evaluation.p22_quotes import score
from experiments.longmemeval import MODEL, SEED
from experiments.p22 import choose
from experiments.p22_rank import CONFIG, new_run
from memory_lab.adapters.local import offline_model
from memory_lab.adapters.rerank import offline_reranker
from memory_lab.retrieval.passages import rank_passages
from memory_lab.telemetry.events import Recorder, span
from memory_lab.telemetry.files import digest, read_rows, source_digest, write_json, write_rows

DATA = Path('data/p22')
FILL = 'The public notice board has maps, a calendar and a directory of local services. '


def expand(case):
    result = {}
    for mid, text in case['messages']:
        if mid in result:
            raise ValueError('Duplicate source ID')
        result[mid] = (1, 'May user: ', text.format(medium=FILL*10, long=FILL*48))
    return result


def run(weights):
    out = new_run()
    cases = DATA/'cases.jsonl'
    cfg = dict(budgets=[512], strategies=['gap_safe'], tokenizer=MODEL, model=MODEL,
               seed=SEED, temperature=0, k=4, reranker=CONFIG['model'], weights=CONFIG['weights'],
               cap_chars=CONFIG['cap_chars'], overlap_chars=CONFIG['overlap_chars'])
    meta = dict(status='started', run_id=out.name, source_sha256=source_digest(),
                cases_sha256=digest(cases), config=cfg, model_calls=dict(write=0, query=0, retries=0, background=0))
    write_json(out/'manifest.json', meta)
    model = api = None
    try:
        tasks = read_rows(cases)
        sources = {t['task_id']:expand(t) for t in tasks}
        rankings, traces = {}, []
        with Recorder(out) as recorder:
            meta['trace_id'] = recorder.trace_id
            with offline_reranker(weights) as model:
                for task in tasks:
                    tid = task['task_id']
                    refs, _ = rank_passages(task['query'], sources[tid], model.score)
                    rankings[tid] = refs
                write_json(out/'rankings.json', rankings)
            with offline_model(MODEL) as (api, sha):
                meta.update(model_digest=sha, runtime=api.runtime)
                for case in tasks:
                    tid = case['task_id']
                    task = dict(task_id=tid, query=case['query'], date='May')
                    for mode in ('whole', 'span'):
                        with span('query', task_id=tid, mode=mode):
                            rows = choose(api, task, sources[tid], rankings[tid], mode == 'span', meta)
                            traces.extend(dict(r, mode=mode) for r in rows)
        write_rows(out/'trace.jsonl', traces)
        results, metrics = score(read_rows(out/'trace.jsonl'), sources, DATA/'gold.jsonl')
        write_rows(out/'scores.jsonl', results)
        write_rows(out/'failures.jsonl', [r for r in results if not r['quote_complete']])
        write_json(out/'metrics.json', metrics)
        meta.update(status='complete', gold_sha256=digest(DATA/'gold.jsonl'), trace_sha256=digest(out/'trace.jsonl'))
        print(metrics)
        print([(r['task_id'],r['mode'],r['missing']) for r in results if not r['quote_complete']])
    except Exception as exc:
        meta.update(status='failed', error=type(exc).__name__)
        raise
    finally:
        if model is not None:
            meta['rerank_usage'] = model.stats()
        if api is not None:
            meta['model_calls'].update(query=api.calls, retries=len(meta.get('retries', [])))
            meta['usage'] = api.usage
        write_json(out/'manifest.json', meta)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    run(parser.parse_args().weights)
