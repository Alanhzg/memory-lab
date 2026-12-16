"""Offline, single-user sandbox. Each process owns one ephemeral SQLite database."""
import argparse
import json
import sqlite3
import webbrowser
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from time import perf_counter_ns
from uuid import uuid4

from memory_lab.memory.layers import entries, pending, revisions
from memory_lab.memory.personal import Diary, SCOPE, clock


class Lab:
    def __init__(self):
        self.reset()

    def reset(self):
        if hasattr(self, "db"):
            self.db.close()
        self.db = sqlite3.connect(":memory:")
        self.diary = Diary(self.db)
        self.token = uuid4().hex
        self.when = datetime.fromisoformat("2026-11-01T10:00:00+08:00")
        self.number = 0
        self.write("聚餐", "周六晚上六点，在科技园店见。", "fact")
        self.when += timedelta(hours=6)
        self.write("取包裹", "下班后去东门的驿站。", "todo")
        self.when += timedelta(hours=18)
        self.write("聚餐", "周六晚上七点，在科技园店见。", "proposed")

    @property
    def hour(self):
        return clock({"at": self.when.isoformat()})

    def write(self, name, text, action):
        if name in self.diary.blocked:
            raise ValueError("该主题已撤权，请改用其他名称")
        if action in ("accept", "rejected"):
            candidate = pending(self.db, SCOPE, name, self.hour)
            if not candidate:
                raise ValueError("提议已失效")
            if action == "accept":
                action, text = "fact", candidate["text"]
            else:
                text = "拒绝提议，原安排不变。"
        if action in ("cancelled", "completed"):
            text = "已取消" if action == "cancelled" else "已完成"
        if action == "revoke":
            if name not in self.diary.threads:
                raise ValueError("主题不存在")
            text = "撤权"
        if not name or len(name) > 40 or not text or len(text) > 500:
            raise ValueError("请填写主题（1–40 字）和内容（1–500 字）")
        self.number += 1
        row = dict(topic=name, text=text, id=f"E{self.number:03}", at=self.when.isoformat(),
                   channel="手动", author="我")
        return self.diary.apply(row, manual=action)

    def snapshot(self):
        cards = {e["item"]:e["evidence"]["source"]
                 for e in entries(self.db, SCOPE, "agenda", self.hour)}
        items = []
        for name, events in self.diary.threads.items():
            if name in self.diary.blocked:
                continue
            items.append(dict(name=name, events=events, card=cards.get(name),
                              pending=pending(self.db, SCOPE, name, self.hour),
                              history=revisions(self.db, SCOPE, name, history=True)))
        return dict(items=items, at=self.when.isoformat(), token=self.token, hour=self.hour)

    def act(self, body):
        op = body.get("op")
        if op == "read":
            return self.snapshot()
        if body.get("token") != self.token:
            raise ValueError("实验状态已变化，请刷新页面再操作")
        text = body.get("text", "").strip()
        if op == "ask":
            if not 0 < len(text) <= 500:
                raise ValueError("请输入问题")
            start = perf_counter_ns()
            reply = self.diary.ask(dict(task_id=uuid4().hex, query=text, at=self.when.isoformat()))
            reply["ms"] = round((perf_counter_ns()-start)/1e6, 3)
            return dict(self.snapshot(), reply=reply)
        if op == "reset":
            self.reset()
        elif op == "advance":
            self.when += timedelta(hours={"24":24, "72":72, "168":168}[text])
        elif op in ("fact","proposed","accept","rejected","completed","cancelled","revoke","todo"):
            self.write(body["name"].strip(), text, op)
        else:
            raise ValueError("未知操作")
        self.token = uuid4().hex
        return self.snapshot()


class Handler(BaseHTTPRequestHandler):
    def respond(self, code, content, mime="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.path not in ("/", "/lab") or self.headers.get("Host") != self.server.host:
            return self.respond(404, b"{}")
        page = Path(__file__).with_name("lab.html")
        report = page.parent.parent / "reports/p15/personal.html"
        if self.path == "/" and report.exists():
            page = report
        self.respond(200, page.read_bytes(), "text/html")

    def do_POST(self):
        if (self.path != "/api" or self.headers.get("Host") != self.server.host
                or self.headers.get("Origin") != "http://" + self.server.host
                or self.headers.get_content_type() != "application/json"):
            return self.respond(403, b"{}")
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 8192:
                raise ValueError("请求长度异常")
            result = self.server.lab.act(json.loads(self.rfile.read(size)))
        except (ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
            return self.respond(400, json.dumps({"error": str(exc)}).encode())
        self.respond(200, json.dumps(result, ensure_ascii=False).encode())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.host = f"127.0.0.1:{server.server_port}"
        server.lab = Lab()
        url = "http://" + server.host
        print(url, flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        finally:
            server.lab.db.close()


if __name__ == "__main__":
    main()
