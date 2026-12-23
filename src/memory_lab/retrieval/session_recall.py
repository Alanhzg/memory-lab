"""A second, session-scoped search. Only the caller's authorized history is visible."""
from collections import Counter

from memory_lab.retrieval.recall import _speaker, _weights
from memory_lab.telemetry.events import emit

SESSION_DEPTH = 10
DIRECT_PREFIX = 4


def _blocks(turns):
    """Associate a reply with its prompt, never with a turn in a different session."""
    for i, turn in enumerate(turns):
        if not turn['content'].strip():
            continue
        start = end = i
        if turn['role'] == 'user' and i + 1 < len(turns) and turns[i+1]['role'] == 'assistant':
            end += 1
        elif turn['role'] == 'assistant' and i and turns[i-1]['role'] == 'user':
            start -= 1
        yield turn['id'], '\n'.join(t['content'] for t in turns[start:end+1])


def _guarded(direct, order, scores, local, limit):
    """Compete only where the scoped index can judge both messages.

    The original order is a prior: replacing the last item requires a smaller
    advantage than replacing the first unprotected one. Ties favor no change.
    """
    selected = direct.copy()
    eligible = {i for i in range(DIRECT_PREFIX, len(direct)) if direct[i] in local}
    challengers = [key for key in order[:limit] if key not in direct]
    decisions = []
    for key in challengers:
        if len(selected) < limit:
            selected.append(key)
            decisions.append(dict(added=key, removed=None, reason='free_slot'))
            continue
        if not eligible:
            break

        def hurdle(i):
            prior = (len(direct) - i) / (len(direct) - DIRECT_PREFIX)
            return scores.get(direct[i], 0.0) * (1.0 + prior), -i

        slot = min(eligible, key=hurdle)
        threshold = hurdle(slot)[0]
        if scores[key] <= threshold:
            # Subsequent challengers are no stronger, and the hurdle cannot decrease.
            decisions.append(dict(rejected=key, score=scores[key], threshold=threshold))
            break
        decisions.append(dict(added=key, removed=direct[slot], score=scores[key], threshold=threshold))
        selected[slot] = key
        eligible.remove(slot)
    return selected, decisions


def second_pass(question, sessions, session_hits, direct, search, *, limit=10, guarded=False):
    """Fuse the original hybrid list with a second search inside top sessions.

    `search` takes (id, text) rows and returns descending positive lexical hits.
    Its two indexes have different document lengths, so only ranks are fused.
    Return message IDs only: the selector must still budget **whole** messages.
    """
    if limit <= 0:
        return []
    history = {s['id']: s['messages'] for s in sessions}
    owner = {m['id']: sid for sid, turns in history.items() for m in turns}
    if len(history) != len(sessions) or len(owner) != sum(map(len, history.values())):
        raise ValueError('Duplicate history identifier')
    direct = list(dict.fromkeys(mid for mid in direct if mid in owner))[:limit]
    top = list(_weights(session_hits, history, SESSION_DEPTH))[:SESSION_DEPTH]
    if not top or not question.strip():
        return direct
    local = {m['id']: m for sid in top for m in history[sid] if m['content'].strip()}
    if not local:
        return direct
    body = _weights(search([(mid, m['content']) for mid, m in local.items()]), local, 5)
    pair = _weights(search([b for sid in top for b in _blocks(history[sid])]), local, 8)
    session = {sid: 3 / (i + 3) for i, sid in enumerate(top)}
    preferred = _speaker(question)
    # Silence in one route is not negative evidence. An on-topic pair may contain
    # a short answer with no direct keyword overlap. Prefer the requested speaker.
    scores = {}
    for mid in body.keys() | pair.keys():
        lexical = body.get(mid, 0) + 0.7 * pair.get(mid, 0)
        speaker = 1.5 if local[mid]['role'] == preferred else 1.0
        scores[mid] = speaker * lexical * (1 + 0.5 * session[owner[mid]])
    order = sorted(scores, key=lambda mid: (-scores[mid], mid))
    if guarded:
        selected, decisions = _guarded(direct, order, scores, local, limit)
        emit('retrieval.second_pass', sessions=top, direct=direct, local_top=order[:limit],
             added=[mid for mid in selected if mid not in direct], decisions=decisions,
             displaced=[mid for mid in direct if mid not in selected], selected=selected)
        return selected
    # Protect the low-cost baseline's prefix. Alternate a new local representative
    # and a direct hit. Penalize, but do not exclude, an already represented session.
    selected = direct[:DIRECT_PREFIX]
    counts = Counter(owner[mid] for mid in selected)
    extra = []
    while len(selected) < limit:
        new = [mid for mid in order if mid not in selected and mid not in direct]
        old = next((mid for mid in direct if mid not in selected), None)
        if new and (old is None or (len(selected) - DIRECT_PREFIX) % 2 == 0):
            mid = max(new, key=lambda key: scores[key] / (1 + counts[owner[key]]))
            extra.append(mid)
        elif old is not None:
            mid = old
        else:
            break
        selected.append(mid)
        counts[owner[mid]] += 1
    emit('retrieval.second_pass', sessions=top, direct=direct, local_top=order[:limit],
         added=extra, displaced=[mid for mid in direct if mid not in selected], selected=selected)
    return selected
