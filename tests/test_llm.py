import json
import subprocess

import pytest

import llm


def fake_run(payload):
    def _run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")
    return _run


def test_ask_claude_returns_structured_output(monkeypatch):
    monkeypatch.setattr(llm.subprocess, "run", fake_run({"is_error": False, "structured_output": {"answer": 6}}))
    out = llm.ask_claude("q", {"type": "object"}, system="s", model="haiku")
    assert out == {"answer": 6}


def test_ask_claude_raises_on_error(monkeypatch):
    monkeypatch.setattr(llm.subprocess, "run", fake_run({"is_error": True, "result": "Not logged in"}))
    with pytest.raises(llm.ClaudeError, match="Not logged in"):
        llm.ask_claude("q", {"type": "object"}, system="s")


def test_ask_claude_raises_on_bad_json(monkeypatch):
    def _run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="garbage", stderr="boom")
    monkeypatch.setattr(llm.subprocess, "run", _run)
    with pytest.raises(llm.ClaudeError):
        llm.ask_claude("q", {"type": "object"}, system="s")


def test_ask_claude_raises_when_cli_missing(monkeypatch):
    def _run(cmd, **kwargs):
        raise FileNotFoundError("claude")
    monkeypatch.setattr(llm.subprocess, "run", _run)
    with pytest.raises(llm.ClaudeError, match="Claude Code CLI"):
        llm.ask_claude("q", {"type": "object"}, system="s")
