"""Pure selectors. All use the same ordered (id, version, text) pool."""
from fractions import Fraction
from memory_lab.telemetry.events import emit, protected


def validate(pool, labels, fields):
    ids = {r for r, _, _ in pool}
    if len(ids) != len(pool) or set(labels) != ids:
        raise ValueError("Candidate IDs differ")
    for info in labels.values():
        if (not isinstance(info.get("fields"), list) or not set(info["fields"]) <= set(fields)
                or not isinstance(info.get("group"), str) or not info["group"].strip()):
            raise ValueError("Invalid semantic annotation")


def select(pool, labels, strategy, k, budget, count, *, layers=None, fields=None, format_line=None):
    if k < 1 or budget < 0 or strategy not in ("fixed", "dedup", "gap", "gap_safe"):
        raise ValueError("Invalid selection config")
    chosen, groups, covered, texts = [], set(), set(), set()
    context, used = "", 0
    remaining = list(pool)
    required = set(fields) if fields is not None else None
    stop = "exhausted"
    # Only the fixed-order backfill is bounded by k; real gains keep the original gap semantics.
    by_gain = strategy in ('gap', 'gap_safe')
    fallback_start = None
    while remaining:
        if not by_gain and len(chosen) >= k:
            stop = "top_k"
            break
        options, decisions = [], []
        for i, (rid, version, text) in enumerate(remaining):
            info = labels[rid]
            gain = set(info["fields"]) - covered
            decision = dict(id=rid, group=info["group"], gain=sorted(gain), reason="lower_rank")
            decisions.append(decision)
            if strategy == "dedup" and (info["group"] in groups or text.strip() in texts):
                decision["reason"] = "duplicate_text" if text.strip() in texts else "duplicate_group"
                continue
            if by_gain and not gain:
                decision["reason"] = "no_gain"
                continue
            line = (format_line(rid, version, text) if format_line is not None
                    else f"[{rid}@v{version}] {text}")
            candidate = context + ("\n" if context else "") + line
            size = count(candidate)
            decision.update(tokens=size, delta=size-used)
            if size > budget:
                decision["reason"] = "budget"
                continue
            priority = int(layers[rid][1]) if layers and by_gain else 0
            options.append((priority, Fraction(len(gain), max(1, size-used)), -i, candidate, size))
            decision.update(priority=priority, efficiency=str(options[-1][1]))
            if not by_gain:
                break
        if not options and strategy == 'gap_safe' and by_gain and len(chosen) < k:
            reason = ('no_fit' if any(d['reason'] == 'budget' for d in decisions) else
                      'no_gain' if chosen else 'empty_labels')
            fallback_start = len(chosen)
            emit('selection.fallback', reason=reason, step=fallback_start + 1,
                 selected=chosen, used=used, budget=budget, candidates=decisions)
            by_gain = False
            continue
        winner = -max(options)[2] if options else None
        after = covered.copy()
        if winner is not None:
            decisions[winner]["reason"] = "selected"
            after.update(decisions[winner]["gain"])
        emit("selection.round", step=len(chosen)+1, before=sorted(covered), after=sorted(after),
             missing_before=sorted(required-covered) if required is not None else None,
             missing_after=sorted(required-after) if required is not None else None,
             used=used, budget=budget, candidates=decisions,
             unvisited=[r for r,_,_ in remaining[len(decisions):]])
        if not options:
            stop = "no_fit" if any(d["reason"] == "budget" for d in decisions) else "no_eligible"
            break
        _, _, neg_index, context, used = max(options)
        rid, _, text = remaining.pop(-neg_index)
        texts.add(text.strip())
        chosen.append(rid)
        covered.update(labels[rid]["fields"])
        groups.add(labels[rid]["group"])
    if fallback_start is not None:
        emit('selection.backfill', ids=chosen[fallback_start:], tokens=used)
    emit("selection.context", selected=chosen, tokens=used, body=protected(context),
         predicted=sorted(covered), stop=stop, remaining=[r for r,_,_ in remaining],
         generation="disabled", sent_ids=[], used_ids=None, cited_ids=None)
    return chosen, used
