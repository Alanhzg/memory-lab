"""Independent development scenarios. No personal replay IDs or labels."""
from contextlib import closing
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import json

import pytest

from experiments.lab import Lab, HTTPServer, Handler
from memory_lab.memory.personal import match_topics


@pytest.fixture
def session():
    lab = Lab()
    with closing(lab.db):
        def event(op, name="", text=""):
            return lab.act(dict(op=op, name=name, text=text, token=lab.token))
        yield event


@pytest.mark.parametrize("query,expected", [
    ("摄影展什么时候开？", ["摄影展"]),
    ("汇总摄影展、摄影和摄影展", ["摄影展", "摄影"]),
    ("谁负责展览？", []),
    ("C++小组和C++", ["C++小组", "C++"]),
])
def test_distinct_mentions(query, expected):
    assert match_topics(query, ["摄影", "摄影展", "C++", "C++小组"]) == expected


def test_ambiguity_and_summary(session):
    session("fact", "游园", "正午")
    session("fact", "游园会", "傍晚")
    assert session("ask", text="游园和游园会")["reply"]["status"] == "clarify"
    result = session("ask", text="整理游园和游园会")["reply"]
    assert len(result["sources"]) == 2 and "正午" in result["answer"] and "傍晚" in result["answer"]


def test_expiration_and_card_fallback(session):
    session("fact", "修琴", "周二")
    session("proposed", "修琴", "周三")
    session("advance", text="72")
    with pytest.raises(ValueError):
        session("accept", "修琴")
    assert session("ask", text="修琴")["reply"]["cards"]
    session("advance", text="168")
    r = session("ask", text="修琴")["reply"]
    assert "周二" in r["answer"] and not r["cards"] and not r["candidate_ids"]


def test_first_proposal_and_stale_view():
    lab = Lab()
    with closing(lab.db):
        old = lab.token
        lab.act(dict(op="proposed", name="合唱", text="周日", token=old))
        with pytest.raises(ValueError):
            lab.act(dict(op="accept", name="合唱", token=old))
        result = lab.act(dict(op="ask", text="合唱", token=lab.token))["reply"]
        assert result["status"] == "proposed" and not result["sources"]
        lab.act(dict(op="accept", name="合唱", token=lab.token))
        assert lab.act(dict(op="ask", text="合唱", token=lab.token))["reply"]["status"] == "confirmed"


def test_revoke_and_cancel(session):
    session("todo", "送花", "百合")
    session("cancelled", "送花")
    assert session("ask", text="送花")["reply"]["status"] == "cancelled"
    session("revoke", "送花")
    assert "百合" not in str(session("ask", text="送花最早的记录"))
    with pytest.raises(ValueError):
        session("fact", "送花", "周日")


def test_local_origin():
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        server.host = f"127.0.0.1:{server.server_port}"
        url = "http://" + server.host
        server.lab = Lab()
        def post(origin):
            req = Request(url + "/api", b'{"op":"read"}',
                          headers={"Origin":origin,"Content-Type":"application/json"})
            with urlopen(req, timeout=3) as resp:
                return json.load(resp)
        # Keep SQLite in the server's owning thread.
        from concurrent.futures import ThreadPoolExecutor
        with closing(server.lab.db), ThreadPoolExecutor(max_workers=1) as pool:
            server.timeout = 3
            denied = pool.submit(post, "http://example.invalid")
            server.handle_request()
            with pytest.raises(HTTPError) as err:
                denied.result()
            assert err.value.code == 403
            allowed = pool.submit(post, url)
            server.handle_request()
            assert allowed.result()["items"]
