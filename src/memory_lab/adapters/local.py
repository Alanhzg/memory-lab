"""Local-only llama.cpp adapter for the development probe."""
from memory_lab.telemetry.events import emit, protected, span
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
        self.tokenizer_calls = 0
        self.tokenizer_ns = 0

    def post(self, path, body):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=180)
        try:
            conn.request("POST", path, json.dumps(body, ensure_ascii=False).encode(),
                         {"Content-Type":"application/json"})
            response = conn.getresponse()
            if path == "/completion":
                emit("model.http", code=response.status)
            if response.status != 200:
                raise RuntimeError(f"Local {path} returned {response.status}")
            return json.loads(response.read())
        finally:
            conn.close()

    def count(self, text):
        start = time.perf_counter_ns()
        self.tokenizer_calls += 1
        try:
            return len(self.post("/tokenize", {"content":text, "add_special":False})["tokens"])
        except Exception as error:
            emit("tokenizer.error", status="error", error=type(error).__name__, body=protected(text))
            raise
        finally:
            self.tokenizer_ns += time.perf_counter_ns()-start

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
        settings = dict(temperature=0, seed=config["seed"], json_schema=schema,
                        n_predict=config.get("max_output", 384), stream=False)
        with span("model.call", model=self.name, phase="query", call=self.calls, attempt=1,
                  prompt=protected(prompt), settings=settings, ids=list(inputs["records"])):
            response = self.post("/completion", dict(prompt=prompt, **settings))
            self.usage.append(dict(prompt_tokens=response["tokens_evaluated"],
                                   completion_tokens=response["tokens_predicted"]))
            content = response["content"]
            emit("model.response", output=protected(content), usage=self.usage[-1],
                 timings=response.get("timings"), stop=response.get("stop_type"),
                 truncated=response.get("truncated"), limit=response.get("stopped_limit"),
                 confidence=None, rationale=None)
            with span("model.parse"):
                return json.loads(content)


def model_files(name):
    root = Path(os.environ.get("OLLAMA_MODELS", Path.home()/".ollama/models"))
    model, tag = name.split(":")
    manifest = root/"manifests/registry.ollama.ai/library"/model/tag
    layers = json.loads(manifest.read_bytes())["layers"]
    layer = next(x for x in layers if x["mediaType"].endswith(".model"))
    blob = root/"blobs"/layer["digest"].replace(":", "-")
    if blob.stat().st_size != layer["size"]:
        raise ValueError("Model size differs from local manifest")
    return blob, layer["digest"]


def runtime_env(exe):
    """Use only the child process environment. Probe bundled CUDA before use."""
    base = os.environ.copy()
    if base.get("GGML_BACKEND_PATH"):
        return base
    for folder in ("cuda_v12", "cuda_v13"):
        dll = exe.parent/folder/"ggml-cuda.dll"
        if not dll.is_file():
            continue
        env = dict(base, GGML_BACKEND_PATH=str(dll),
                   PATH=str(dll.parent)+os.pathsep+base.get("PATH", ""))
        try:
            probe = subprocess.run(["nvidia-smi", "-L"], env=env, capture_output=True,
                                   timeout=20, creationflags=subprocess.CREATE_NO_WINDOW)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if probe.returncode == 0 and b"NVIDIA" in probe.stdout:
            return env
    return base


def gpu_status(pid, env):
    status = dict(backend=Path(env.get("GGML_BACKEND_PATH","")).parent.name or "default",
                  gpu_process=None, device_used_mib=None)
    try:
        def query(option):
            return subprocess.check_output(["nvidia-smi", option, "--format=csv,noheader,nounits"],
                                           timeout=10, creationflags=subprocess.CREATE_NO_WINDOW,
                                           text=True, stderr=subprocess.DEVNULL).splitlines()
        status["gpu_process"] = str(pid) in query("--query-compute-apps=pid")
        status["device_used_mib"] = [int(v) for v in query("--query-gpu=memory.used")]
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return status


@contextmanager
def offline_model(name):
    blob, model_digest = model_files(name)
    flags = ['--reasoning', 'off', '-c', '4096', '-np', '1', '--fit', 'on']
    with local_server(name, blob, flags) as api:
        yield api, model_digest


@contextmanager
def local_server(name, blob, flags):
    """Own one loopback-only, offline llama-server, including failed startups."""
    exe = Path(os.environ["LOCALAPPDATA"])/"Programs/Ollama/lib/ollama/llama-server.exe"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [str(exe), "-m", str(blob), "--offline", "--host", "127.0.0.1",
               "--port", str(port), *flags]
    env = runtime_env(exe)
    proc = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env,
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
        api.runtime = gpu_status(proc.pid, env)
        emit("model.runtime", **api.runtime)
        try:
            yield api
        finally:
            emit("tokenizer.total", calls=api.tokenizer_calls, duration_ns=api.tokenizer_ns)
    finally:
        proc.terminate()
        proc.wait(timeout=15)
