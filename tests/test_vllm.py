import json
from unittest.mock import patch

import pytest

from memory_lab.adapters.vllm import Vllm
from memory_lab.adapters.local import Local
from experiments.layered import freeze


def test_same_prompt_and_constrained_output():
    labels = {"1":{"fields":["地点"],"group":"1"}}
    args = (dict(query="哪里", fields=["地点"]), [("1",1,"南桥")], dict(prompt="判断",seed=17))
    local = Local(0,"baseline")
    with patch.object(local, "post", return_value=dict(content=json.dumps(labels),
                      tokens_evaluated=12,tokens_predicted=3)) as post:
        assert local.label(*args) == labels
        original = post.call_args.args[1]
    api = Vllm("http://example.invalid:22338","test")
    with patch("memory_lab.adapters.vllm.http.client.HTTPConnection") as factory:
        conn = factory.return_value
        response = conn.getresponse.return_value
        response.status = 200
        response.read.return_value = json.dumps(dict(model="test",usage=dict(prompt_tokens=10,
            completion_tokens=4),choices=[dict(text=json.dumps(labels),finish_reason="stop")]))
        assert api.label(*args) == labels
        method, path, raw, _ = conn.request.call_args.args
        body = json.loads(raw)
        assert method == "POST" and path == "/v1/completions"
        assert body["prompt"] == original["prompt"]
        assert body["structured_outputs"]["json"] == original["json_schema"]
        assert api.calls == 1 and api.usage[0]["prompt_tokens"] == 10
        response.status = 503
        with pytest.raises(RuntimeError,match="503"):
            api.label(*args)
        assert api.calls == 2 and conn.close.call_count == 2


def test_require_explicit_server_and_model():
    with pytest.raises(ValueError):
        freeze(server="http://example.invalid")
    with pytest.raises(ValueError):
        freeze(model="test")
    with pytest.raises(ValueError):
        Vllm("http://user:secret@example.invalid","test")
