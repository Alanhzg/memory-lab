"""Pure selectors. All three use the same ordered (id, version, text) pool."""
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


def select(pool, labels, strategy, k, budget, count, *, layers=None, fields=None):
    if k < 1 or budget < 0 or strategy not in ("fixed", "dedup", "gap"):
        raise ValueError("Invalid selection config")
    chosen, groups, covered, texts = [], set(), set(), set()
    context, used = "", 0
    remaining = list(pool)
    required = set(fields) if fields is not None else None
    stop = "exhausted"
    while remaining:
        if strategy != "gap" and len(chosen) >= k:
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
            if strategy == "gap" and not gain:
                decision["reason"] = "no_gain"
                continue
            line = f"[{rid}@v{version}] {text}"
            candidate = context + ("\n" if context else "") + line
            size = count(candidate)
            decision.update(tokens=size, delta=size-used)
            if size > budget:
                decision["reason"] = "budget"
                continue
            priority = int(layers[rid][1]) if layers and strategy == "gap" else 0
            options.append((priority, Fraction(len(gain), max(1, size-used)), -i, candidate, size))
            decision.update(priority=priority, efficiency=str(options[-1][1]))
            if strategy != "gap":
                break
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
    emit("selection.context", selected=chosen, tokens=used, body=protected(context),
         predicted=sorted(covered), stop=stop, remaining=[r for r,_,_ in remaining],
         generation="disabled", sent_ids=[], used_ids=None, cited_ids=None)
    return chosen, used
