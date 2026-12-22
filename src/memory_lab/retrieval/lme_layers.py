"""Query-independent extractive views and sparse cosine retrieval for the LME pilot."""
import math
import re
from collections import Counter, defaultdict


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def unit(weights):
    norm = math.sqrt(sum(x*x for x in weights.values())) or 1
    return {k:x/norm for k,x in weights.items()}


def vector(text, idf):
    return unit({k:(1+math.log(n))*idf[k] for k,n in Counter(words(text)).items() if k in idf})


def sim(a,b):
    return sum(x*b.get(k,0) for k,x in a.items())


def build(sessions):
    """Fit IDF once per authorized history. Later layers never see the query."""
    records = {m["id"]:(s["id"],s["date"],m["role"],m["content"])
               for s in sessions for m in s["messages"]}
    df = Counter(w for *_,text in records.values() for w in sorted(set(words(text))))
    idf = {k:math.log((1+len(records))/(1+n))+1 for k,n in df.items()}
    raw, l1, topics, by_session = {}, {}, defaultdict(list), defaultdict(list)
    for mid,(sid,date,role,text) in records.items():
        by_session[sid].append(text)
        raw[mid] = vector(text,idf)
        sentences = re.split(r"(?<=[.!?])\s+|\n+",text.strip())
        sentence = max(sentences,key=lambda s:sim(vector(s,idf),raw[mid]))[:320]
        tags = sorted((k for k in raw[mid] if len(k)>3 and df[k]<=len(raw)*0.25),
                      key=lambda k:-raw[mid][k])[:5]
        l1[mid] = dict(source=mid,role=role,date=date,summary=sentence,keywords=tags,
                       vec=vector(sentence+" "+" ".join(tags),idf))
        for tag in tags[:3]:
            topics[tag].append(mid)
    cards = []
    for topic,refs in topics.items():
        if len(refs)<2:
            continue
        co = Counter(k for mid in refs for k in l1[mid]["keywords"] if k!=topic)
        keys = [k for k,_ in co.most_common(8)]
        cards.append(dict(topic=topic,keywords=keys,sources=refs,
                          vec=vector(" ".join([topic]*3+keys),idf)))
    return dict(idf=idf,raw=raw,l1=l1,cards=cards,
                sessions={k:vector(" ".join(v),idf) for k,v in by_session.items()},
                refs={k:v[0] for k,v in records.items()},
                text={k:f"{date} {role}: {t}" for k,(_,date,role,t) in records.items()})


def features(index,question):
    q = vector(question,index["idf"])
    session = {k:sim(q,v) for k,v in index["sessions"].items()}
    topic = defaultdict(float)
    for card in index["cards"]:
        value = sim(q,card["vec"])
        for mid in card["sources"]:
            topic[mid] = max(topic[mid],value)
    signals = {k:(sim(q,v),sim(q,index["l1"][k]["vec"]),topic[k])
               for k,v in index["raw"].items()}
    return session,signals


def ranking(signals,weights):
    values = {mid:sum(a*b for a,b in zip(row,weights,strict=True)) for mid,row in signals.items()}
    return sorted(values,key=lambda k:(-values[k],k)),values


def baseline(index,session,signals):
    # Use the session vector alone to choose sessions. Unpack each session by raw relevance.
    return sorted(signals,key=lambda k:(-session[index["refs"][k]],index["refs"][k],-signals[k][0],k))


def route(order,values):
    """Two-centroid score clustering. Uncalibrated, no training labels."""
    scores = [values[k] for k in order[:10]]
    lo,hi = min(scores),max(scores)
    for _ in range(10):
        split = (lo+hi)/2
        high = [s for s in scores if s>split]
        low = [s for s in scores if s<=split]
        if not high or not low:
            return True,dict(top_cluster=0,margin=0)
        lo,hi = sum(low)/len(low),sum(high)/len(high)
    margin = hi-lo
    # Escalate ambiguous rankings only. This is a pilot gate, not a calibrated classifier.
    return len(high)>1 or margin<0.1,dict(top_cluster=len(high),margin=margin)
