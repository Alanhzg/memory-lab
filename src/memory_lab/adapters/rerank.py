"""Local, pinned cross-encoder. There is no remote or mock fallback."""
from contextlib import contextmanager
import math
from time import perf_counter_ns

from memory_lab.adapters.local import local_server
from memory_lab.telemetry.files import digest

MODEL = 'Jina Reranker v1 Tiny EN Q8_0'
WEIGHTS_SHA = '0defc1f8a1f4dd22183124a2a25a97765603e5a9e42258046c9b2c8a26d1f553'
BATCH = 8


class Reranker:
    def __init__(self, api):
        self.api = api
        self.calls = self.pairs = self.tokens = self.ns = 0

    def score(self, question, documents):
        scores = []
        for i in range(0, len(documents), BATCH):
            batch = documents[i:i+BATCH]
            start = perf_counter_ns()
            self.calls += 1
            result = self.api.post('/rerank', dict(query=question, documents=batch,
                                                   top_n=len(batch), return_documents=False))
            self.ns += perf_counter_ns() - start
            rows = sorted(result['results'], key=lambda r: r['index'])
            if [r['index'] for r in rows] != list(range(len(batch))):
                raise ValueError('Incomplete or duplicated pair scores')
            for r in rows:
                value = r['relevance_score']
                if type(value) not in (float, int) or not math.isfinite(value):
                    raise ValueError('Invalid relevance score')
                scores.append(value)
            self.tokens += result['usage']['prompt_tokens']
            self.pairs += len(batch)
        return scores

    def stats(self):
        return dict(requests=self.calls, pairs=self.pairs, prompt_tokens=self.tokens, inference_ns=self.ns)


@contextmanager
def offline_reranker(path):
    if digest(path) != WEIGHTS_SHA:
        raise ValueError('Unexpected Jina reranker weights')
    flags = ['--reranking', '--pooling', 'rank', '-c', '8192', '-np', '8',
             '-b', '8192', '-ub', '8192', '-ngl', '99']
    with local_server(MODEL, path, flags) as api:
        yield Reranker(api)
