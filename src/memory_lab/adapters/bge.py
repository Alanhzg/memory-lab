"""Local BGE-small-en-v1.5 encoder. No automatic model downloads or external API."""
from contextlib import contextmanager
from time import perf_counter_ns

from memory_lab.adapters.local import local_server
from memory_lab.telemetry.files import digest

MODEL = 'BGE-small-en-v1.5 F16'
WEIGHTS_SHA = 'f0b2fef971e8366438bfd2d9aefea1b0115919389448806d290237f638bae999'
DIM = 384
BATCH = 16
MAX_TOKENS = 500  # Reserve space for special tokens in each 512-token slot.


class Encoder:
    def __init__(self, api):
        self.api = api
        self.calls = self.tokens = self.vectors = self.splits = self.elapsed_ns = 0

    def chunks(self, text):
        """Split long messages at whitespace, keeping both halves, not just the prefix."""
        if self.api.count(text) <= MAX_TOKENS:
            yield text
            return
        if len(text) < 2:
            raise ValueError('Cannot split embedding input')
        half = len(text) // 2
        cut = text.rfind(' ', max(1, half//2), half+1)
        if cut < 1:
            cut = half
        self.splits += 1
        for piece in (text[:cut], text[cut:]):
            if piece.strip():
                yield from self.chunks(piece)

    def encode(self, texts):
        vectors = []
        for i in range(0, len(texts), BATCH):
            batch = texts[i:i+BATCH]
            self.calls += 1
            start = perf_counter_ns()
            response = self.api.post('/v1/embeddings', dict(input=batch, encoding_format='float'))
            self.elapsed_ns += perf_counter_ns() - start
            rows = sorted(response['data'], key=lambda row: row['index'])
            if ([row['index'] for row in rows] != list(range(len(batch))) or
                    any(len(row['embedding']) != DIM for row in rows)):
                raise ValueError('Invalid embedding response order or dimension')
            vectors.extend(row['embedding'] for row in rows)
            self.vectors += len(rows)
            self.tokens += response['usage']['prompt_tokens']
        return vectors

    def stats(self):
        return dict(requests=self.calls, vectors=self.vectors, input_tokens=self.tokens,
                    splits=self.splits, inference_ns=self.elapsed_ns,
                    tokenizer_calls=self.api.tokenizer_calls, tokenizer_ns=self.api.tokenizer_ns)


@contextmanager
def offline_bge(path):
    if digest(path) != WEIGHTS_SHA:
        raise ValueError('Unexpected BGE-small-en-v1.5 weights')
    args = ['--embedding', '--pooling', 'cls', '-c', '8192', '-b', '8192', '-ub', '8192',
            '-np', '16', '-ngl', '99']
    with local_server(MODEL, path, args) as api:
        yield Encoder(api)
