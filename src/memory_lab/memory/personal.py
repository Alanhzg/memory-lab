"""Deterministic replay of one user's timestamped messages with supplied thread titles."""
from memory_lab.telemetry.events import emit, protected
import re
from datetime import datetime

from memory_lab.memory.layers import entries, pending, publish, revisions, transition
from memory_lab.memory.store import ingest, revoke

SCOPE = {"user": "小林", "project": "个人"}
RULES = [
    ("rejected", r"不改了|维持原定|不用改"),
    ("proposed", r"能改|要不|行不行|可不可以|改到.+吗|改到.+？"),
    ("cancelled", r"取消了|不用去了"),
    ("completed", r"已经(办好|完成|提交)|已取件"),
    ("correction", r"更正|纠正|记错|看错"),
    ("preference", r"以后.*(喜欢|习惯|选)"),
    ("todo", r"提醒我|记得|别忘"),
    ("fact", r"定在|约在|预约好了|确认|订好了|接站|已合入|完成|发现|补齐|链接放在"),
]
LABEL = dict(rejected="拒绝改动", proposed="仅提议，等待确认", cancelled="已取消",
             completed="已完成", correction="纠正旧记录", preference="偏好", todo="待办",
             fact="明确记录", archive="只保留原文", revoke="撤销授权")


def classify(row):
    if row["channel"] == "授权设置":
        return "revoke", "用户操作"
    for action, pattern in RULES:
        if action == "fact" and re.search("哪里|哪儿|多少|吗|？", row["text"]):
            return "archive", "询问，未陈述事实"
        hit = re.search(pattern, row["text"])
        if hit:
            return action, hit.group()
    if row["channel"] in ("日历", "会议"):
        return "fact", row["channel"]
    return "archive", "未命中事项规则"


def clock(row):
    return int(datetime.fromisoformat(row["at"]).timestamp() // 3600)


def match_topics(query, names):
    """Match longest literal at each position. Keep separate mentions in query order."""
    keys = sorted(filter(None, names), key=lambda name: (-len(name), name))
    if not keys:
        return []
    matches = re.finditer("|".join(map(re.escape, keys)), query)
    return list(dict.fromkeys(m.group() for m in matches))


class Diary:
    def __init__(self, db):
        self.db = db
        self.threads = {}
        self.blocked = set()
        ingest(db, [])

    def apply(self, row, *, manual=None):
        db, item, now = self.db, row["topic"], clock(row)
        action, signal = (manual, "手动操作") if manual else classify(row)
        emit("diary.classify", action=action, signal=protected(signal), topic=protected(item))
        thread = self.threads.setdefault(item, [])
        if action == "revoke":
            self.blocked.add(item)
            for old in thread:
                revoke(db, SCOPE, old["id"])
            thread.clear()
            return {"action": action, "id": row["id"]}
        if item in self.blocked:
            return {"action": "blocked", "id": row["id"]}
        current = revisions(db, SCOPE, item)
        if action in ("completed", "cancelled") and (not current or current[0]["state"] != "confirmed"):
            raise ValueError("请先选择一条生效中的事项")
        ingest(db, [{**SCOPE, **row, "version": 1}])
        if action == "archive":
            thread.append(dict(row, reason=LABEL[action], revision=None))
            return dict(id=row["id"], action=action)
        base = current[0]["revision"] if current else 0
        state = action if action in ("proposed", "rejected", "completed", "cancelled") else "confirmed"
        transition(db, SCOPE, item, state, row["id"], 1, base=base, now=now)
        if state == "confirmed":
            publish(db, SCOPE, "agenda", item, row["text"], now + 7 * 24)
        live = revisions(db, SCOPE, item)
        revision = live[0]["revision"] if live else 0
        thread.append(dict(row, reason=LABEL[action] + " · " + signal, revision=revision))
        return dict(id=row["id"], action=action, before=base, after=revision)

    def ask(self, task):
        query, now = task["query"], clock(task)
        history = bool(re.search("原来|最早|最初|之前|最开始", query))
        topics = match_topics(query, self.threads)
        emit("diary.match", history=history, matched=[protected(t) for t in topics],
             available=len(self.threads), now=now)
        result = dict(task_id=task["task_id"], sources=[], candidate_ids=[], cards=[],
                      states=[], timeline=[], answer="", status="missing", matches=topics,
                      missing_count=0)
        if not topics or (len(topics) > 1 and "汇总" not in query and "整理" not in query):
            result.update(status="clarify", answer="你指的是哪件事？请补充人名或事项名称。")
            return result
        visible = {e["item"]: e for e in entries(self.db, SCOPE, "agenda", now, items=topics)}
        answers = []
        for item in topics:
            rows = revisions(self.db, SCOPE, item, history=history)
            if not rows:
                proposal = pending(self.db, SCOPE, item, now)
                if proposal and not history:
                    result["candidate_ids"].append(proposal["source"])
                    result["status"] = "proposed"
                    result["timeline"].extend(self.threads[item])
                    answers.append(f'{item} 尚未确认。提议内容：{proposal["text"]}')
                    continue
                result["missing_count"] += 1
                answers.append(f"{item}：没有可用的授权记录。")
                continue
            chosen = rows[-1] if history else rows[0]
            result["timeline"].extend(self.threads[item])
            result["sources"].append(chosen["source"])
            result["status"] = chosen["state"]
            result["states"].append([chosen["revision"], chosen["state"]])
            card = visible.get(item)
            if card and not history:
                result["cards"].append(card["evidence"]["source"])
            prefix = "最初记录" if history else {"confirmed":"当前记录", "cancelled":"已取消",
                                                "completed":"已完成"}[chosen["state"]]
            answers.append(f'{item}（{prefix}）{chosen["text"]}')
            proposal = pending(self.db, SCOPE, item, now)
            if proposal and not history:
                result["candidate_ids"].append(proposal["source"])
                answers.append("另有提议，尚未生效：" + proposal["text"])
        result["timeline"].sort(key=lambda r: r["at"])
        result["answer"] = "\n".join(answers)
        return result
