"""Message-level cosine retrieval and deterministic reciprocal rank fusion."""
from collections import defaultdict
import math

QUERY_PREFIX = 'Represent this sentence for searching relevant passages: '
RRF_OFFSET = 60


def _unit(vector):
    length = math.hypot(*vector)
    if not length or not math.isfinite(length):
        raise ValueError('Zero or non-finite embedding')
    return [v / length for v in vector]


def dense_rank(question, documents, encode, *, chunks=None, query_encode=None):
    """Rank only the supplied scope. Chunk matches still identify one whole message."""
    if not question.strip() or not documents:
        return []
    keys, passages = [], []
    for key, text in documents.items():
        if not text.strip():
            continue
        for part in chunks(text) if chunks else [text]:
            keys.append(key)
            passages.append(part)
    if not passages:
        return []
    query = (query_encode or encode)([QUERY_PREFIX + question])
    if len(query) != 1:
        raise ValueError('Expected exactly one query vector')
    q = _unit(query[0])
    vectors = encode(passages)
    if len(vectors) != len(passages):
        raise ValueError('Embedding count mismatch')
    scores = {}
    for key, raw in zip(keys, vectors, strict=True):
        if len(raw) != len(q):
            raise ValueError('Embedding dimension mismatch')
        score = math.fsum(x*y for x, y in zip(q, _unit(raw), strict=True))
        scores[key] = max(scores.get(key, -math.inf), score)
    return sorted(scores, key=lambda key: (-scores[key], key))


def fuse_rank(orders, *, limit=10):
    """Equal vote per route. Never multiply votes for duplicate IDs in one route."""
    votes = defaultdict(list)
    for order in orders:
        seen = set()
        for rank, key in enumerate(order, 1):
            if key in seen:
                raise ValueError('Duplicate rank entry')
            seen.add(key)
            votes[key].append(1 / (RRF_OFFSET + rank))
    return sorted(votes, key=lambda key: (-math.fsum(votes[key]), key))[:max(0, limit)]


# The two lexical controls are intentionally different: raw BM25 and the current
# production candidate ranking (BM25 + sessions + neighbors + speaker).
HYBRID_MODES = ('hybrid_dense', 'hybrid_interleave')
MODES = ('dense', 'bm25_dense', 'bm25_dense_layers', *HYBRID_MODES)


def interleave(lexical, dense, *, limit=10):
    """Alternate unique IDs, lexical first; exhaust the other route if one runs out."""
    streams = (iter(lexical), iter(dense))
    chosen = {}
    while len(chosen) < limit:
        before = len(chosen)
        for stream in streams:
            for mid in stream:
                if mid not in chosen:
                    chosen[mid] = None
                    break
            if len(chosen) == limit:
                break
        if len(chosen) == before:
            break
    return list(chosen)


def semantic_order(mode, question, history, lexical, dense, *, limit=10):
    """Fuse full lists, truncate only once. No answer labels or external corpus."""
    if mode not in MODES:
        raise ValueError('Unknown semantic retrieval route')
    if mode == 'dense':
        return dense[:limit]
    if mode == 'hybrid_interleave':
        return interleave(lexical, dense, limit=limit)
    orders = [lexical, dense]
    if mode == 'bm25_dense_layers':
        # Locked extractive pilot views: not a full L1 state / version store.
        from memory_lab.retrieval.lme_layers import build, features
        _, signals = features(build(history), question)
        score = {mid: (summary + topic) / 2 for mid, (_, summary, topic) in signals.items()
                 if (summary > 0 or topic > 0)}
        orders.append(sorted(score, key=lambda mid: (-score[mid], mid)))
    return fuse_rank(orders, limit=limit)
