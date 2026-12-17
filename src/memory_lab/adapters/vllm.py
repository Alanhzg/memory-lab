"""Opt-in LAN completions for the layered synthetic experiment."""
import http.client
import json
from urllib.parse import urlsplit

from memory_lab.adapters.local import Local
from memory_lab.telemetry.events import emit


class Vllm(Local):
    def __init__(self, endpoint, model):
        url = urlsplit(endpoint)
        if (url.scheme != "http" or not url.hostname or url.username is not None
                or url.path not in ("", "/") or url.query or url.fragment):
            raise ValueError("Expected an HTTP server origin without credentials")
        super().__init__(url.port or 80, model)
        self.host = url.hostname

    def post(self, path, body):
        if path != "/completion":
            raise ValueError("Remote adapter only supports annotation")
        request = dict(model=self.name, prompt=body["prompt"], temperature=body["temperature"],
                       seed=body["seed"], max_tokens=body["n_predict"], stream=False,
                       structured_outputs={"json":body["json_schema"]})
        conn = http.client.HTTPConnection(self.host, self.port, timeout=120)
        try:
            conn.request("POST", "/v1/completions", json.dumps(request, ensure_ascii=False).encode(),
                         {"Content-Type":"application/json"})
            response = conn.getresponse()
            emit("model.http", code=response.status, endpoint="/v1/completions")
            if response.status != 200:
                raise RuntimeError(f"Completion HTTP {response.status}")
            result = json.loads(response.read())
        finally:
            conn.close()
        if result.get("model") != self.name:
            raise ValueError("Server returned a different model")
        choice = result["choices"][0]
        usage = result["usage"]
        stop = choice["finish_reason"]
        emit("model.receipt", model=self.name, request_id=result.get("id"))
        return dict(content=choice["text"], tokens_evaluated=usage["prompt_tokens"],
                    tokens_predicted=usage["completion_tokens"], stop_type=stop,
                    stopped_limit=stop == "length")
