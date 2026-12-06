"""All Claude calls, via headless Claude Code (`claude -p`) with JSON-schema structured output."""
import json
import shutil
import subprocess

from config import DECIDE_MODEL


class ClaudeError(RuntimeError):
    pass


def ask_claude(prompt: str, schema: dict, system: str, model: str = DECIDE_MODEL, timeout: int = 180) -> dict:
    """Send one prompt to headless Claude Code and return its schema-validated JSON."""
    exe = shutil.which("claude") or "claude"
    cmd = [
        exe, "-p",
        "--model", model,
        "--output-format", "json",
        "--tools", "",
        "--strict-mcp-config",
        "--setting-sources", "",
        "--system-prompt", system,
        "--json-schema", json.dumps(schema),
    ]
    try:
        proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                              encoding="utf-8", timeout=timeout)
    except FileNotFoundError as e:
        raise ClaudeError("Claude Code CLI not found. Install it and run `claude` once to log in.") from e
    except subprocess.TimeoutExpired as e:
        raise ClaudeError(f"Claude timed out after {timeout}s") from e

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        raise ClaudeError(f"Bad output from Claude CLI: {(proc.stderr or proc.stdout)[:300]}") from e

    if data.get("is_error"):
        raise ClaudeError(f"Claude error: {data.get('result')}")
    out = data.get("structured_output")
    if not isinstance(out, dict):
        raise ClaudeError(f"Claude returned no structured output: {str(data.get('result'))[:300]}")
    return out
