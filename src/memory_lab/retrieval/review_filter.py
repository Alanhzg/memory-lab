"""Optional P2.5 review planner. Pure pre-inference logic on authorized whole records."""
from collections import Counter

from memory_lab.retrieval.preserve import _terms
from memory_lab.retrieval.reselect import body, context, decide, _norm, _TENTATIVE

MODES = ('legacy', 'fit', 'diverse', 'gated', 'legacy_gated')


def _session(key):
    # LongMemEval uses session.turn. Standalone fixture IDs are independent sources.
    return key.partition('.')[0]


def _spread(keys, texts, limit):
    """Round-robin over sessions in rank order. Exact duplicates are last resorts."""
    seen, distinct, copies = set(), [], []
    occurrences = Counter()
    for i, key in enumerate(keys):
        text = _norm(texts[key])
        if text in seen:
            copies.append(key)
            continue
        seen.add(text)
        sid = _session(key)
        distinct.append((occurrences[sid], i, key))
        occurrences[sid] += 1
    return ([key for _, _, key in sorted(distinct)] + copies)[:limit]


def plan(question, pool, anchors, labels, order, budget, count, *, mode='gated', k=4, limit=12):
    """Return an independent plan, not permission to evict. The final gate still runs.

    `options[mid]` lists exact affordable drop IDs; None denotes an append.
    Legacy-gated retains the P2.4 prompt ordering even for ineligible candidates.
    """
    keys = [mid for mid,_,_ in pool]
    if (mode not in MODES or k < 1 or limit < 0 or budget < 0
            or len(set(keys)) != len(keys) or len(order) != len(keys) or set(order) != set(keys)
            or len(set(anchors)) != len(anchors) or not set(anchors) <= set(keys)
            or not set(anchors) <= labels.keys()):
        raise ValueError('Invalid mode, candidate scope or limits')
    anchors = list(anchors)
    initial = decide(pool, anchors, labels, [], budget, count, k=k)
    texts = {mid: body(text) for mid,_,text in pool}
    locks = initial['locks']
    removable = [mid for mid in anchors if mid not in locks] if len(anchors) <= k else []
    legacy = mode in ('legacy','legacy_gated')
    def fits(indices):
        return count(context(pool, indices)) <= budget

    candidates, options = [], {}
    if limit:
        for mid in order:
            if mid in anchors:
                continue
            if legacy and not fits([mid]):
                continue
            if legacy:
                candidates.append(mid)
            if mode != 'legacy':
                legal = []
                if len(anchors) < k and fits(anchors+[mid]):
                    legal.append(None)
                for drop in removable:
                    if fits([a for a in anchors if a != drop]+[mid]):
                        legal.append(drop)
                if legal:
                    options[mid] = legal
                    if not legacy:
                        candidates.append(mid)
            if mode not in ('diverse','gated') and len(candidates) == limit:
                break
    shortlist = _spread(candidates,texts,limit) if mode in ('diverse','gated') else candidates
    options = {m:options[m] for m in shortlist if m in options}
    # Gate before model.call. This is a cheap lexical proxy, not a sufficiency label.
    # A novel question term or a more relevant alternative to a redundant source
    # can justify a review. An affordable append needs only topical overlap.
    terms = _terms(question)
    old = {mid:_terms(texts[mid]) & terms for mid in anchors}
    present = set().union(*old.values())
    triggers = []
    if mode in ('gated','legacy_gated'):
        for mid, moves in options.items():
            hits = _terms(texts[mid]) & terms
            if not hits or _TENTATIVE.search(texts[mid]) or any(
                    _norm(texts[mid]) in _norm(texts[a]) for a in anchors):
                continue
            for drop in moves:
                if drop is None:
                    triggers.append(mid)
                    break
                remaining = set().union(*(old[a] for a in anchors if a!=drop))
                if present <= (remaining | hits) and (hits-present or len(hits)>len(old[drop])):
                    triggers.append(mid)
                    break
    if not shortlist:
        reason = 'no_candidate'
    elif mode not in ('gated','legacy_gated'):
        reason = 'always_review'
    elif not options:
        reason = 'no_feasible_edit'
    else:
        reason = 'possible_gain' if triggers else 'no_gain_signal'
    return dict(shortlist=shortlist, options=options, triggers=triggers,
                review=reason in ('always_review','possible_gain'), reason=reason,
                sessions=len({_session(m) for m in shortlist}),
                distinct=len({_norm(texts[m]) for m in shortlist}))
