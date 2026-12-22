"""Independent simulated corrections, never built from benchmark questions or labels."""
from memory_lab.retrieval.lme_layers import build, features, ranking

INITIAL = (0.55,0.30,0.15)
# Fictional workshop inventory, generated separately from all evaluation histories.
BATCHES = [
    ("ceramic", "mosaic", "leather", "pottery", "weaving", "printing"),
    ("welding", "engraving", "sculpting", "origami", "basketry", "woodwork"),
    ("jewelry", "crochet", "quilting", "knitting", "carving", "sewing"),
]


def feedback(batch):
    for i,name in enumerate(batch):
        item = ("gloves","boxes","brushes","labels","boards","aprons")[i]
        contents = [
            f"For {name} we have {i+3} {item} in storage. Use the side door for supplies. The key is on the hook.",
            f"The old {name} order requested {item}. The order did not ship.",
            f"We have {i+4} {item} in storage for the other class.",
            f"The {name} instructor needs spare scissors and notebooks.",
            f"The workshop has {item} for visitors but no inventory of spare parts.",
            "Close the storage room and return the key when finished.",
        ]
        confirmed = f"r{i}"
        messages = [dict(id=f"r{(j+i)%len(contents)}",role="user",content=t) for j,t in enumerate(contents)]
        index = build([dict(id="aux",date="day",messages=messages)])
        _,signals = features(index,f"How many {item} do we have for {name}?")
        yield signals,confirmed


def versions():
    weights = INITIAL
    history = []
    for epoch,batch in enumerate(BATCHES,1):
        before = weights
        for signals,confirmed in feedback(batch):
            order,values = ranking(signals,weights)
            rival = next(k for k in order if k!=confirmed)
            margin = values[confirmed]-values[rival]
            if margin<0.1:
                updated = [max(0.03,w+0.3*(a-b)) for w,a,b in
                           zip(weights,signals[confirmed],signals[rival],strict=True)]
                weights = tuple(w/sum(updated) for w in updated)
            history.append(dict(epoch=epoch,confirmed=confirmed,rival=rival,
                                margin=margin,weights=weights))
        yield dict(epoch=epoch,before=before,weights=weights,updates=history[-len(batch):])
