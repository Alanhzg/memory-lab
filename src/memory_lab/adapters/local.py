"""Local-only llama.cpp adapter for the development probe."""
import http.client
import json
import os
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path


class Local:
    unit = "tokens"

    def __init__(self, port, name):
        self.port, self.name = port, name
        self.calls = 0
        self.usage = []

    def post(self, path, body):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=180)
        try:
            conn.request("POST", path, json.dumps(body, ensure_ascii=False).encode(),
                         {"Content-Type":"application/json"})
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"Local {path} returned {response.status}")
            return json.loads(response.read())
        finally:
            conn.close()

    def count(self, text):
        return len(self.post("/tokenize", {"content":text, "add_special":False})["tokens"])

    def label(self, task, pool, config):
        inputs = dict(query=task["query"], fields=task["fields"],
                      records={r:t for r, _, t in pool})
        if not pool:
            return {}
        enum = lambda values: {"type":"string", "enum":list(values)}
        item = {"type":"object", "properties":{
            "fields":{"type":"array", "items":enum(task["fields"]), "maxItems":len(task["fields"])},
            "group":enum(inputs["records"])}, "required":["fields","group"], "additionalProperties":False}
        schema = {"type":"object","properties":{key:item for key in inputs["records"]},
                  "required":list(inputs["records"]), "additionalProperties":False}
        prompt = ("<|im_start|>system\n" + config["prompt"] + "组名使用组内首条记录编号。<|im_end|>\n"
                  "<|im_start|>user\n" + json.dumps(inputs, ensure_ascii=False) +
                  "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        self.calls += 1
        response = self.post("/completion", dict(prompt=prompt, temperature=0, seed=config["seed"],
                                                 json_schema=schema, n_predict=config.get("max_output", 384), stream=False))
        self.usage.append(dict(prompt_tokens=response["tokens_evaluated"],
                               completion_tokens=response["tokens_predicted"]))
        return json.loads(response["content"])


@contextmanager
def offline_model(name):
    root = Path(os.environ.get("OLLAMA_MODELS", Path.home()/".ollama/models"))
    model, tag = name.split(":")
    manifest = root/"manifests/registry.ollama.ai/library"/model/tag
    layers = json.loads(manifest.read_bytes())["layers"]
    layer = next(x for x in layers if x["mediaType"].endswith(".model"))
    blob = root/"blobs"/layer["digest"].replace(":", "-")
    if blob.stat().st_size != layer["size"]:
        raise ValueError("Model size differs from local manifest")
    exe = Path(os.environ["LOCALAPPDATA"])/"Programs/Ollama/lib/ollama/llama-server.exe"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [str(exe), "-m", str(blob), "--offline", "--host", "127.0.0.1",
               "--port", str(port), "--reasoning", "off", "-c", "4096", "-np", "1"]
    proc = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        api = Local(port, name)
        for _ in range(120):
            if proc.poll() is not None:
                raise RuntimeError(f"Local model exited with {proc.returncode}")
            try:
                if api.count("测试"):
                    break
            except (OSError, RuntimeError):
                pass
            time.sleep(0.5)
        else:
            raise TimeoutError("Local model did not start")
        yield api, layer["digest"]
    finally:
        proc.terminate()
        proc.wait(timeout=15)
