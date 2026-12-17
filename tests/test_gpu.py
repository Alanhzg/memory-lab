import os
import subprocess
from unittest.mock import patch

import pytest

from experiments.layered import freeze
from memory_lab.adapters.local import gpu_status, runtime_env


def test_cuda_only_configured_for_child(tmp_path, monkeypatch):
    monkeypatch.delenv("GGML_BACKEND_PATH", raising=False)
    exe = tmp_path/"llama-server.exe"
    dll = tmp_path/"cuda_v12"/"ggml-cuda.dll"
    dll.parent.mkdir()
    dll.touch()
    with patch("subprocess.run", return_value=subprocess.CompletedProcess([],0,b"GPU 0: NVIDIA")):
        env = runtime_env(exe)
    assert env["GGML_BACKEND_PATH"] == str(dll)
    assert env["PATH"].split(os.pathsep)[0] == str(dll.parent)
    assert "GGML_BACKEND_PATH" not in os.environ
    with patch("subprocess.run", side_effect=FileNotFoundError):
        assert "GGML_BACKEND_PATH" not in runtime_env(exe)
    monkeypatch.setenv("GGML_BACKEND_PATH","existing")
    assert runtime_env(exe)["GGML_BACKEND_PATH"] == "existing"


def test_verify_gpu_pid_independent_of_backend():
    with patch("subprocess.check_output", side_effect=["19\n21\n", "2915\n"]):
        assert gpu_status(21,{}) == dict(backend="default", gpu_process=True,device_used_mib=[2915])
    with patch("subprocess.check_output", side_effect=["19\n", "2915\n"]):
        assert gpu_status(21,{})["gpu_process"] is False
    with patch("subprocess.check_output", side_effect=FileNotFoundError):
        assert gpu_status(21,{})["gpu_process"] is None


def test_remote_and_local_are_exclusive():
    with pytest.raises(ValueError):
        freeze(local_model="local", server="http://example.invalid", model="test")
