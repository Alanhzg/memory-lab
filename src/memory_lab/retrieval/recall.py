"""Re-rank authorized message hits using session and neighboring-turn evidence.

Ranks, not raw BM25 scores, are comparable across the two FTS indexes. No session is
required to be in the first K sessions. A neighboring reply can support a short turn
that omits the subject; association is strictly local to one conversation.
"""
import re


def _weights(hits, allowed, offset):
    ranks = {}
    for key, score in hits:
        if key in allowed and key not in ranks and score > 0:
            ranks[key] = offset / (offset + len(ranks))
    return ranks


def _speaker(question):
    # Historical assistant advice vs. a request for new advice based on user history.
    text = question.casefold()
    if re.search(r"\b(?:you|your|assistant)\b.{0,32}\b(?:suggest\w*|said|recommend\w*|mention\w*|advis\w*|told|provided|gave|shared|answer\w*)\b", text):
        return 'assistant'
    if re.search(r"\b(?:i|my|me|mine|we|our)\b", text):
        return 'user'
    return None


def rerank_messages(question, sessions, session_hits, message_hits, *, limit=10):
    """Return at most `limit` unique IDs. `sessions` is the authorization boundary."""
    if limit < 1 or not question.strip():
        return []
    session_ids = {s['id'] for s in sessions}
    messages = [m['id'] for s in sessions for m in s['messages']]
    if len(set(messages)) != len(messages) or len(session_ids) != len(sessions):
        raise ValueError('Duplicate history identifier')
    direct = _weights(message_hits, set(messages), 6)
    if not direct:
        return []
    context = _weights(session_hits, session_ids, 2)
    speaker = _speaker(question)
    candidates = []
    for session in sessions:
        turns = session['messages']
        support = context.get(session['id'], 0.0)
        for i, turn in enumerate(turns):
            key = turn['id']
            hit = direct.get(key, 0.0)
            neighbor = max((direct.get(turns[j]['id'], 0.0) for j in (i - 1, i + 1)
                            if 0 <= j < len(turns) and turns[j]['role'] != turn['role']), default=0.0)
            preferred = speaker == turn['role']
            # Only promote a non-matching turn for a strong, same-session adjacent hit.
            if not hit and not (preferred and neighbor >= 0.6 and support):
                continue
            if not turn['content'].strip():
                continue
            lexical = max(hit, 0.50 * neighbor) + 0.18 * min(hit, neighbor)
            score = (lexical + 0.34 * support) * (1.40 if preferred else 1.0)
            candidates.append((-score, -hit, key))
    return [row[2] for row in sorted(candidates)[:limit]]
