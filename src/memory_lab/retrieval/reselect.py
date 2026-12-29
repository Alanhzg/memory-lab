"""One bounded change to a current, authorized, whole-message context. No gold access."""
from collections import Counter
import re

from memory_lab.retrieval.preserve import _QUOTE, _SAFETY

_CHANGE = re.compile(r'\b(?:updated|final|confirmed|latest|now|currently|amended|replaced|changed|'
                     r'no|cannot|instead|approved|must|prohibited|expires?|excluded|effective)\b|'
                     r"n['’]t\b|最新|不|未|无|没有|别|勿|否定|除外|仅|必须|禁止|已确认|变更|改为|生效|作废|撤销|更改|原话|[“”「」]", re.I)
_TENTATIVE = re.compile(r'\b(?:tentative|proposed|proposal|unconfirmed|draft|obsolete|superseded)\b|暂定|提议|草案',re.I)
_HEADER = re.compile(r'^.{0,48}?\b(?:user|assistant|tool|system): ')


def body(text):
    return _HEADER.sub('', text, count=1)


def context(pool, ids):
    records = {mid:(version,text) for mid,version,text in pool}
    return '\n'.join(f'[{key}@v{records[key][0]}] {records[key][1]}' for key in ids)


def _norm(text):
    return ' '.join(text.casefold().split())


def _grounded(quote, raw):
    if not isinstance(quote, str):
        return False
    quote = _norm(quote)
    return (len(quote) >= 3 and bool(re.search(r'\w',quote)) and
            re.search(r'(?<![a-z0-9])' + re.escape(quote) + r'(?![a-z0-9])', _norm(raw)) is not None)


def decide(pool, anchors, labels, offers, budget, count, *, k=4, pinned=(), allow_swap=True):
    """Prefer an append. Otherwise consider a single exchange, or abstain.

    Offers are ordered suggestions about a missing fact, not authority to evict.
    Detectable corrections, quotations, explicit locks and irreplaceable fields
    remain locked. Unlabelled does not imply false: this is a conservative pilot.
    """
    records = {mid:body(text) for mid,_,text in pool}
    anchors = list(anchors)
    pinned = set(pinned)
    if (len(records) != len(pool) or len(set(anchors)) != len(anchors) or budget < 0 or k < 1
            or not set(anchors) <= records.keys() or not set(anchors) <= labels.keys()
            or not pinned <= set(anchors)):
        raise ValueError('Invalid candidate, lock, anchor or budget')
    def cost(ids):
        return count(context(pool, ids)) if ids else 0
    before = cost(anchors)
    if not 0 <= before <= budget:
        raise ValueError('Anchor context exceeds budget')
    support = {mid:set(labels[mid]['fields']) for mid in anchors}
    frequency = Counter(field for fields in support.values() for field in fields)
    locks = {}
    for mid in anchors:
        text = records[mid]
        if mid in pinned:
            locks[mid] = 'pinned'
        elif _QUOTE.search(text) or _SAFETY.search(text) or _CHANGE.search(text):
            locks[mid] = 'quote_or_condition'
        elif any(frequency[f] == 1 for f in support[mid]):
            locks[mid] = 'unique_support'
    rejected = Counter()
    ranked = []
    for mid,quote in offers:
        if mid not in records or mid in anchors or mid in ranked:
            rejected['unavailable'] += 1
        elif not _grounded(quote, records[mid]) or _TENTATIVE.search(records[mid]):
            rejected['unsupported_or_tentative'] += 1
        elif any(_grounded(quote, records[key]) for key in anchors):
            rejected['already_present'] += 1
        else:
            ranked.append(mid)

    def result(ids, tokens, added=None, removed=None):
        return dict(ids=ids, tokens=tokens, added=added, removed=removed, before_tokens=before,
                    action='keep' if added is None else 'append' if removed is None else 'swap',
                    locks=locks, rejected=dict(rejected))

    if len(anchors) < k:
        for new in ranked:
            trial = anchors + [new]
            size = cost(trial)
            if size <= budget:
                return result(trial, size, new)
            rejected['append_budget'] += 1
    if allow_swap and len(anchors) <= k:
        # Prefer replacing an exact duplicate, then a low-ranked, unlabelled
        # message. Never increase cardinality in this path, even if k is full.
        counts = Counter(_norm(records[mid]) for mid in anchors)
        candidates = [mid for mid in reversed(anchors) if mid not in locks]
        candidates.sort(key=lambda mid:(counts[_norm(records[mid])] == 1, bool(support[mid])))
        for new in ranked:
            for old in candidates:
                trial = [mid for mid in anchors if mid != old] + [new]
                size = cost(trial)
                if size <= budget:
                    return result(trial, size, new, old)
                rejected['swap_budget'] += 1
    return result(anchors, before)


def weak_replacements(question, pool, anchors, labels, offers):
    """Ablation only: determine possible pairs when no drop was proposed.

    Exact duplicates or unlabelled, off-topic questions are candidates, never
    facts merely because their field was missed. This is a heuristic, not proof
    of irrelevance. Keep all of decide()'s hard vetoes.
    """
    from memory_lab.retrieval.preserve import _terms
    texts = {key:body(text) for key, _, text in pool}
    terms = _terms(question)
    if not terms:
        return [], []
    offered = [(key, q) for key, q in offers if key in texts and _grounded(q, texts[key])
               and terms.intersection(_terms(q)) and '?' not in q and '？' not in q]
    if not offered:
        return [], []
    copies = Counter(_norm(texts[m]) for m in anchors)
    replaceable = []
    for mid in anchors:
        text = texts[mid]
        duplicate = copies[_norm(text)] > 1
        off_topic = (not labels[mid]['fields'] and text.rstrip().endswith(('?', '？'))
                     and not _terms(text).intersection(terms) and not re.search(r'\d', text))
        if duplicate or off_topic:
            replaceable.append(mid)
    return replaceable, offered


def coverage_decision(question, pool, anchors, labels, offers, budget, count, *, k=4, pinned=()):
    """Exploratory alternative: compare each pair, not an unconstrained eviction.

    Word coverage is a proxy, not equivalence. Keep hard vetoes in decide(),
    including protection for unique labelled facts. Never prefer a smaller
    context merely because it costs less.
    """
    from memory_lab.retrieval.preserve import _terms
    append = decide(pool, anchors, labels, offers, budget, count, k=k,
                    pinned=pinned, allow_swap=False)
    if append['action'] != 'keep' or len(anchors) > k:
        return append
    texts = {key:body(text) for key, _, text in pool}
    query = _terms(question)
    number = re.compile(r'(?<!\w)\d+(?:[.,:/-]\d+)*(?:\s?(?:%|kg|km|cm|mg|miles?|hours?|minutes?|days?|weeks?))?\b',re.I)
    def values(key):
        return {_norm(m.group()) for m in number.finditer(texts[key])}
    terms_by_key = {mid:_terms(texts[mid]) & query for mid in anchors}
    present = set().union(*terms_by_key.values())
    options = []
    for new, quote in offers:
        if (new not in texts or new in anchors or not _grounded(quote,texts[new])
                or '?' in quote or '？' in quote or len(quote.split()) < 3):
            continue
        incoming = _terms(quote) & query
        if not incoming:
            continue
        for i,old in enumerate(anchors):
            if old in pinned:
                continue
            others = [m for m in anchors if m != old]
            retained = set().union(*(terms_by_key[m] for m in others))
            # Never discard an independent number or unit for an unverified new value.
            if values(old) - set().union(*(values(m) for m in others)):
                continue
            if not present <= retained | incoming:
                continue
            gain = len(incoming-present)
            redundant = terms_by_key[old] <= retained
            # Require new query terms or a strict improvement over a redundant source.
            if not gain and not (redundant and len(incoming)>len(terms_by_key[old])):
                continue
            trial = decide(pool, anchors, labels, [(new, quote)], budget, count, k=k, pinned=others)
            if trial['action'] == 'swap':
                priority = (gain, int(redundant), len(incoming)-len(terms_by_key[old]), i)
                trial['basis'] = dict(new_query_terms=gain, redundant_terms=redundant)
                options.append((priority, trial))
    if not options:
        return append
    return max(options, key=lambda item:item[0])[1]
