"""Continuous offsets into raw message bodies. No generated text or cross-turn joins."""
import re


def windows(text, count, *, cap, overlap):
    """Return half-open Python character spans. cap is measured by count()."""
    if cap < 1 or not 0 <= overlap < cap:
        raise ValueError('Invalid window size or overlap')
    pieces = []
    start = covered = 0
    while covered < len(text):
        # Ensure the next span advances even when the overlap costs most of the budget.
        while start < covered and count(text[start:covered+1]) > cap:
            start += 1
        if count(text[start:covered+1]) > cap:
            raise ValueError('One character exceeds window limit')
        low, high = covered + 1, len(text)
        while low < high:
            mid = (low + high + 1) // 2
            if count(text[start:mid]) <= cap:
                low = mid
            else:
                high = mid - 1
        pieces.append((start, low))
        covered = low
        start = max(start + 1, covered - overlap)
    return pieces


def render(mid, version, text, start, end):
    if not 0 <= start < end <= len(text):
        raise ValueError('Invalid source range')
    return f'[{mid}@v{version}:{start}-{end}] ' + text[start:end]


# Keep newline and sentence boundaries when possible. A long unbroken sentence
# still has overlapping windows. Offsets are ALWAYS into the unmodified body.
CAP = 400
OVERLAP = 96


def passages(text):
    if not text.strip():
        return []
    cuts = [0, *(m.end() for m in re.finditer(r'(?:[.!?。！？][”’"」]?\s+|\n+)', text)), len(text)]
    spans = []
    for a, b in windows(text, len, cap=CAP, overlap=OVERLAP):
        left = max((k for k in cuts if k <= a and a-k <= OVERLAP), default=a)
        right = min((k for k in cuts if k >= b and k-b <= OVERLAP), default=b)
        if text[left:right].strip() and (not spans or spans[-1] != (left, right)):
            spans.append((left, right))
    return spans


def rank_passages(question, sources, score):
    """Score each contiguous excerpt once; rank messages by their strongest excerpt."""
    refs, texts = [], []
    for key, (version, header, body) in sources.items():
        for start, end in passages(body):
            refs.append((key, version, start, end))
            texts.append(header + body[start:end])
    values = score(question, texts) if texts else []
    best = {}
    for (key, version, start, end), value in zip(refs, values, strict=True):
        if key not in best or value > best[key]['score']:
            best[key] = dict(id=key, version=version, start=start, end=end, score=value)
    if set(best) != set(sources):
        raise ValueError('Missing or empty source')
    # Dict insertion order retains coarse order on ties.
    return sorted(best.values(), key=lambda r: -r['score']), len(refs)


def view(sources, refs, *, excerpt):
    """Build visible bodies and an exact citation formatter, never a hidden full-text label."""
    pool, lines = [], {}
    for ref in refs:
        mid = ref['id']
        version, header, body = sources[mid]
        if mid in lines or version != ref['version']:
            raise ValueError('Duplicate or stale source')
        start, end = (ref['start'], ref['end']) if excerpt else (0, len(body))
        quoted = render(mid, version, body, start, end)
        visible = header + body[start:end]
        pool.append((mid, version, visible))
        # Preserve the original format for whole messages; only partials need offsets.
        partial = start != 0 or end != len(body)
        line = header + quoted if partial else f'[{mid}@v{version}] {visible}'
        lines[mid] = (version, visible, line)

    def format_line(mid, version, visible):
        expected, text, line = lines[mid]
        if version != expected or text != visible:
            raise ValueError('Selector input differs from authorized slice')
        return line
    return pool, format_line
