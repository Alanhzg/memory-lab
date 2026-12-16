"""Pure selectors. All three use the same ordered (id, version, text) pool."""
from fractions import Fraction


def validate(pool, labels, fields):
    ids = {r for r, _, _ in pool}
    if len(ids) != len(pool) or set(labels) != ids:
        raise ValueError("Candidate IDs differ")
    for info in labels.values():
        if (not isinstance(info.get("fields"), list) or not set(info["fields"]) <= set(fields)
                or not isinstance(info.get("group"), str) or not info["group"].strip()):
            raise ValueError("Invalid semantic annotation")


def select(pool, labels, strategy, k, budget, count, *, layers=None):
    if k < 1 or budget < 0 or strategy not in ("fixed", "dedup", "gap"):
        raise ValueError("Invalid selection config")
    chosen, groups, covered, texts = [], set(), set(), set()
    context, used = "", 0
    remaining = list(pool)
    while remaining:
        if strategy != "gap" and len(chosen) >= k:
            break
        options = []
        for i, (rid, version, text) in enumerate(remaining):
            info = labels[rid]
            if strategy == "dedup" and (info["group"] in groups or text.strip() in texts):
                continue
            gain = set(info["fields"]) - covered
            if strategy == "gap" and not gain:
                continue
            line = f"[{rid}@v{version}] {text}"
            candidate = context + ("\n" if context else "") + line
            size = count(candidate)
            if size > budget:
                continue
            priority = int(layers[rid][1]) if layers and strategy == "gap" else 0
            options.append((priority, Fraction(len(gain), max(1, size-used)), -i, candidate, size))
            if strategy != "gap":
                break
        if not options:
            break
        _, _, neg_index, context, used = max(options)
        rid, _, text = remaining.pop(-neg_index)
        texts.add(text.strip())
        chosen.append(rid)
        covered.update(labels[rid]["fields"])
        groups.add(labels[rid]["group"])
    return chosen, used
