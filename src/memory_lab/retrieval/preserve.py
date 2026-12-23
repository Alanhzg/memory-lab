"""Lossless whole-message anchors and fail-closed, cited overflow excerpts."""
from collections import Counter
import re

from memory_lab.retrieval.passages import render


def protected_order(direct, ranked, *, keep=4, limit=10):
    """Protect a prefix only inside the already authorized ranked set."""
    if keep < 0 or limit < 0:
        raise ValueError('Invalid protection limits')
    allowed = set(ranked)
    prefix = [mid for mid in direct[:keep] if mid in allowed]
    return list(dict.fromkeys(prefix + list(ranked)))[:limit]


_BOUNDARY = re.compile(r'(?:[.!?。！？][”’"」]?)(?=\s|$)|\n+')
_QUOTE = re.compile(r'“[^”]*”|「[^」]*」|"[^"\n]+"')
_SAFETY = re.compile(r'\b(?:correction|corrected|revised|revision|update|instead|supersedes?|'
                     r'exception|except|unless|only|not|never|cancelled|canceled|no longer|'
                     r'limited to|applies to|does not|rather than)\b|更正|修正|仅限|例外|取消|不再|除非', re.I)
_WORD = re.compile(r'\w+')
_STOP = set(('is a an the to in on for by of my from your was were this it its that what when '
             'how which who i will me do did at should are and or can would please could as '
             'give quotation quote exact exactly tell both with have you about').split())


def _terms(text):
    return {t for t in _WORD.findall(text.casefold()) if t not in _STOP and len(t) > 1}


def sentences(body):
    """Source offsets, never paraphrases. Do not cut inside paired quotations."""
    quotes = iter(_QUOTE.finditer(body))
    active = next(quotes, None)
    start = 0
    for match in _BOUNDARY.finditer(body):
        end = match.end()
        while active and active.end() <= end:
            active = next(quotes, None)
        if active and active.start() < end:
            continue
        if re.search(r'\b(?:Dr|Mr|Mrs|Ms|Prof|St|e\.g|i\.e)\.$', body[max(start,end-6):end], re.I):
            continue
        if body[start:end].strip():
            yield start, end
        start = end
    if body[start:].strip():
        yield start, len(body)


def _candidates(question, text):
    query = _terms(question)
    spans = list(sentences(text))
    normalized = [' '.join(text[a:b].casefold().split()) for a, b in spans]
    repeats = Counter(normalized)
    choices, seen = [], set()
    for i, (a, b) in enumerate(spans):
        sentence = text[a:b]
        hits = query & _terms(sentence)
        guard = bool(_SAFETY.search(sentence))
        quote = bool(_QUOTE.search(sentence))
        if not hits and not guard and not quote:
            continue
        # A repeated conversational boilerplate is weak evidence. Keep first occurrence.
        if normalized[i] in seen:
            continue
        seen.add(normalized[i])
        weight = (len(hits) + 2 * guard + quote) / repeats[normalized[i]]
        choices.append((a, b, hits, weight, guard))
    return choices


def _merge(spans, body):
    merged = []
    for a,b in sorted(spans):
        if merged and (a <= merged[-1][1] or not body[merged[-1][1]:a].strip()):
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a,b))
    return merged


def _compact(question, source, fits, max_parts):
    # Avoid returning stale information without the correction/qualification in this message.
    choices = _candidates(question, source)
    if not any(hits or _QUOTE.search(source[a:b]) for a,b,hits,_,_ in choices):
        return []
    must = [(a,b) for a,b,_,_,guard in choices if guard]
    spans = _merge(must, source)
    if len(spans) > max_parts or (spans and not fits(spans)):
        return []
    covered = set().union(*(hits for _,_,hits,_,guard in choices if guard))
    remaining = [c for c in choices if not c[-1]]
    while remaining:
        best = max(remaining, key=lambda x:(len(x[2]-covered) + x[3], -x[0]))
        remaining.remove(best)
        a,b,hits,_,_ = best
        candidate = _merge(spans + [(a,b)], source)
        if len(candidate) <= max_parts and fits(candidate):
            spans = candidate
            covered.update(hits)
    if not covered and not any(_QUOTE.search(source[a:b]) for a,b in spans):
        return []
    return spans


def supplement(question, sources, selected, budget, count, *, max_parts=3, k=4):
    """Retain existing anchors in order. Fill vacant slots only, whole first.

    `whole` identifies full messages; `offsets` describes only truncated sources.
    Multiple ranges receive separate citations but together cost one source slot.
    Only the fully serialized string is charged, not the sum of token estimates.
    """
    if (budget < 0 or k < 0 or max_parts < 0 or len(set(selected)) != len(selected)
            or not set(selected) <= set(sources)):
        raise ValueError('Invalid anchors or budget')
    ids, offsets, lines, overflow = [], [], [], []
    whole = []

    def materialize(mid, spans):
        version, header, body = sources[mid]
        if spans == [(0, len(body))]:
            return [f'[{mid}@v{version}] {header}{body}']
        return [header + render(mid, version, body, a, b) for a,b in spans]

    def add(mid, spans):
        version, _, body = sources[mid]
        lines.extend(materialize(mid, spans))
        ids.append(mid)
        if spans == [(0, len(body))]:
            whole.append(mid)
            return
        offsets.extend(dict(id=mid, version=version, start=a, end=b, length=len(body)) for a,b in spans)

    for mid in selected:
        add(mid, [(0,len(sources[mid][2]))])
    if lines and count('\n'.join(lines)) > budget:
        raise ValueError('Anchors exceed budget')
    for mid, (_, _, body) in sources.items():
        if len(ids) >= k:
            break
        if mid in ids or not body.strip():
            continue

        def fits(spans):
            return count('\n'.join(lines + materialize(mid, spans))) <= budget

        spans = [(0,len(body))]
        if not fits(spans):
            overflow.append(mid)
            spans = _compact(question, body, fits, max_parts) if max_parts else []
        if spans:
            add(mid, spans)
    context = '\n'.join(lines)
    used = count(context) if context else 0
    if used > budget:
        raise ValueError('Supplement exceeds budget')
    return dict(ids=ids, whole=whole, offsets=offsets, tokens=used, context=context, overflow=overflow)
