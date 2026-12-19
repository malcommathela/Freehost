#!/usr/bin/env python3
"""FreeHost remote inference agent.

Runs inside the Colab runtime, bound to loopback, and is only reachable through
the SSH port forward managed by FreeHost. Authentication is a separate bearer
token minted by FreeHost; Colab OAuth never grants access to this endpoint.

This file is uploaded and executed on the remote runtime. It is intentionally
standalone and does not import the local `freehost` package.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import copy
import hmac
import inspect
import json
import os
from pathlib import Path
import queue
import re
import shutil
import stat as stat_module
import sys
import threading
import time
import uuid
from typing import Any, Callable

from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
import uvicorn

MODEL = os.getenv("FREEHOST_MODEL", "Qwen/Qwen2.5-3B-Instruct")
TOKEN = os.getenv("FREEHOST_INFERENCE_TOKEN", "")
ENGINE = "transformers"
QUANTIZATION = os.getenv("FREEHOST_QUANTIZATION", "fp16").strip().lower() or "fp16"
MODEL_REVISION = os.getenv("FREEHOST_MODEL_REVISION", "") or None
CACHE_MAX_BYTES = int(os.getenv("FREEHOST_CACHE_MAX_BYTES", str(20 * 1024**3)))
DISK_RESERVE_BYTES = int(os.getenv("FREEHOST_DISK_RESERVE_BYTES", str(2 * 1024**3)))
ALLOW_RESOURCE_OVERRIDE = os.getenv("FREEHOST_ALLOW_RESOURCE_OVERRIDE", "").strip().lower() in {
    "1",
    "true",
    "yes",
}
MAX_INPUT_TOKENS = int(os.getenv("FREEHOST_MAX_INPUT_TOKENS", "32768"))
MAX_OUTPUT_TOKENS = int(os.getenv("FREEHOST_MAX_OUTPUT_TOKENS", "2048"))
DEFAULT_MAX_NEW_TOKENS = 512
PROMPT_LOOKUP_TOKENS = max(int(os.getenv("FREEHOST_PROMPT_LOOKUP_TOKENS", "5")), 0)
PREFIX_CACHE_ENABLED = os.getenv("FREEHOST_PREFIX_CACHE", "1").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}
PREFIX_CACHE_MIN_TOKENS = int(os.getenv("FREEHOST_PREFIX_CACHE_MIN_TOKENS", "128"))
PREFIX_CACHE_MAX_TOKENS = int(os.getenv("FREEHOST_PREFIX_CACHE_MAX_TOKENS", "8192"))

STATE: dict[str, Any] = {
    "status": "loading",
    "model": MODEL,
    "engine": ENGINE,
    "started_at": time.time(),
    "loaded_at": None,
    "model_load_s": None,
    "device": None,
    "gpu": None,
    "vram_total_mb": None,
    "vram_used_mb": None,
    "python": sys.version.split()[0],
    "error": None,
    "last": None,
    "phase": "resolving",
    "quantization": QUANTIZATION,
    "revision": MODEL_REVISION,
    "artifact_bytes": None,
    "artifact_bytes_source": None,
    "cache_bytes": None,
    "cache_max_bytes": CACHE_MAX_BYTES,
    "disk_free_bytes": None,
    "download_s": None,
    "cache_hit": None,
}
_MODEL: Any = None
_TOKENIZER: Any = None
_LOAD_LOCK = threading.Lock()
_PREFIX_CACHE: dict[str, Any] = {"token_ids": [], "cache": None}


def common_prefix_len(left: list[int], right: list[int]) -> int:
    length = 0
    for a, b in zip(left, right):
        if a != b:
            break
        length += 1
    return length


def crop_cache(cache: Any, length: int) -> Any:
    crop = getattr(cache, "crop", None)
    if callable(crop):
        try:
            current = cache.get_seq_length()
        except Exception:
            current = None
        if current is not None:
            if current > length:
                try:
                    parameters = inspect.signature(crop).parameters
                except (TypeError, ValueError):
                    parameters = {}
                if "tokens_to_remove" in parameters:
                    crop(length - current)
                else:
                    crop(length)
            return cache
    layers = getattr(cache, "layers", None)
    if layers is not None:
        for layer in layers:
            keys = getattr(layer, "keys", None)
            values = getattr(layer, "values", None)
            if keys is not None:
                layer.keys = keys[:, :, :length, :]
            if values is not None:
                layer.values = values[:, :, :length, :]
        return cache
    if isinstance(cache, (tuple, list)):
        return tuple(
            (keys[:, :, :length, :], values[:, :, :length, :]) for keys, values in cache
        )
    return cache


def clone_and_crop_cache(cache: Any, length: int) -> Any:
    return crop_cache(copy.deepcopy(cache), length)


def cache_seq_length(cache: Any) -> int | None:
    if cache is None:
        return None
    get_seq_length = getattr(cache, "get_seq_length", None)
    if callable(get_seq_length):
        try:
            return int(get_seq_length())
        except Exception:
            pass
    layers = getattr(cache, "layers", None)
    if layers:
        try:
            return int(layers[0].keys.shape[2])
        except Exception:
            pass
    if isinstance(cache, (tuple, list)) and cache:
        try:
            return int(cache[0][0].shape[2])
        except Exception:
            pass
    return None


def prefix_cache_lookup(token_ids: list[int]) -> tuple[int, Any]:
    if not PREFIX_CACHE_ENABLED or _PREFIX_CACHE["cache"] is None:
        return 0, None
    hit = min(
        common_prefix_len(token_ids, _PREFIX_CACHE["token_ids"]),
        max(len(token_ids) - 1, 0),
    )
    if hit < PREFIX_CACHE_MIN_TOKENS:
        return 0, None
    available = cache_seq_length(_PREFIX_CACHE["cache"])
    if available is not None and available < hit:
        return 0, None
    return hit, clone_and_crop_cache(_PREFIX_CACHE["cache"], hit)


def prefix_cache_store(token_ids: list[int], cache: Any) -> None:
    if (
        not PREFIX_CACHE_ENABLED
        or cache is None
        or len(token_ids) < PREFIX_CACHE_MIN_TOKENS
        or len(token_ids) > PREFIX_CACHE_MAX_TOKENS
    ):
        return
    stored = clone_and_crop_cache(cache, len(token_ids))
    if cache_seq_length(stored) not in (None, len(token_ids)):
        return
    _PREFIX_CACHE["token_ids"] = list(token_ids)
    _PREFIX_CACHE["cache"] = stored


class FairGenerationLock:
    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._queue: collections.deque[int] = collections.deque()
        self._held = False
        self._next_ticket = 0

    def acquire(self, cancel: threading.Event | None = None) -> bool:
        with self._condition:
            ticket = self._next_ticket
            self._next_ticket += 1
            self._queue.append(ticket)
            try:
                while self._held or not self._queue or self._queue[0] != ticket:
                    if cancel is not None and cancel.is_set():
                        return False
                    self._condition.wait(timeout=0.1)
                self._held = True
                return True
            finally:
                if ticket in self._queue:
                    self._queue.remove(ticket)
                self._condition.notify_all()

    def release(self) -> None:
        with self._condition:
            self._held = False
            self._condition.notify_all()


_GENERATION_LOCK = FairGenerationLock()


def validate_transformers_version(version: str) -> None:
    parts = version.split(".")
    try:
        major = int(parts[0])
        minor = int(parts[1]) if len(parts) > 1 else 0
    except (ValueError, IndexError):
        raise ValueError(f"could not parse transformers version '{version}'") from None
    if (major, minor) < (4, 45):
        raise ValueError(
            f"transformers {version} is not supported; FreeHost requires transformers >=4.45 "
            "for prefix-cache generation semantics"
        )


def build_generate_options(
    temperature: float | None,
    top_p: float | None,
    prompt_lookup_tokens: int,
) -> dict[str, Any]:
    resolved = temperature if temperature is not None else 0.7
    options: dict[str, Any] = {
        "do_sample": resolved > 0,
        "temperature": max(resolved, 0.01),
        "top_p": top_p if top_p is not None else 0.95,
    }
    if prompt_lookup_tokens > 0:
        options["prompt_lookup_num_tokens"] = prompt_lookup_tokens
    return options


class Message(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: str
    content: Any = None
    tool_calls: Any = None
    tool_call_id: str | None = None


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str = MODEL
    messages: list[Message] = Field(min_length=1)
    stream: bool = False
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    stop: Any = None


def ensure_text_only(content: Any) -> None:
    if isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue
            kind = part.get("type")
            if kind == "tool_result":
                ensure_text_only(part.get("content"))
                continue
            if kind in {"text", "input_text", "tool_use"} or kind is None:
                continue
            raise ValueError(
                f"content type '{kind}' is not supported: FreeHost models are text only"
            )
    elif isinstance(content, dict):
        kind = content.get("type")
        if kind is not None and kind not in {"text", "input_text", "tool_use"}:
            raise ValueError(
                f"content type '{kind}' is not supported: FreeHost models are text only"
            )


def stop_sequences(value: Any) -> list[str]:
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, list):
        items = [item for item in value if isinstance(item, str)]
    else:
        items = []
    return [item for item in items if item][:4]


def tool_policy(request: ChatRequest) -> tuple[list[dict[str, Any]], str, str | None]:
    tools = list(request.tools or [])
    choice = request.tool_choice
    if not tools:
        return [], "none", None
    if choice is None:
        return tools, "auto", None
    if isinstance(choice, str):
        if choice == "none":
            return [], "none", None
        if choice in {"auto", "required"}:
            return tools, choice, None
        raise ValueError(f"unsupported tool_choice: {choice}")
    if isinstance(choice, dict):
        kind = choice.get("type")
        if kind == "function":
            name = (choice.get("function") or {}).get("name")
            if not isinstance(name, str) or not name:
                raise ValueError("tool_choice function selection requires a name")
            selected = [
                tool
                for tool in tools
                if (tool.get("function") or {}).get("name") == name
            ]
            if not selected:
                raise ValueError(f"tool_choice names an unknown tool: {name}")
            return selected, "named", name
        if kind == "none":
            return [], "none", None
        if kind in {"auto", "required"}:
            return tools, kind, None
    raise ValueError("unsupported tool_choice")


def check_context_budget(prompt_tokens: int, max_new_tokens: int, budget: int) -> None:
    if prompt_tokens + max_new_tokens > budget:
        raise ValueError(
            f"input of {prompt_tokens} tokens plus {max_new_tokens} output tokens "
            f"exceeds the {budget}-token context budget; request rejected, not truncated"
        )


def output_token_budget(request: ChatRequest) -> int:
    requested = request.max_completion_tokens or request.max_tokens
    return min(max(int(requested or DEFAULT_MAX_NEW_TOKENS), 1), MAX_OUTPUT_TOKENS)


def apply_tool_policy(
    calls: list[dict[str, Any]], mode: str, named: str | None
) -> list[dict[str, Any]]:
    if mode == "none":
        return []
    if mode == "named":
        return [
            call
            for call in calls
            if (call.get("function") or {}).get("name") == named
        ]
    return calls


def template_messages(request: ChatRequest) -> list[dict[str, Any]]:
    messages = []
    for message in request.messages:
        entry: dict[str, Any] = {
            "role": message.role,
            "content": flatten_content(message.content),
        }
        if message.tool_calls:
            entry["tool_calls"] = [
                {
                    **call,
                    "function": {
                        **(call.get("function") or {}),
                        "arguments": _arguments_object(
                            (call.get("function") or {}).get("arguments")
                        ),
                    },
                }
                for call in message.tool_calls
            ]
        if message.tool_call_id:
            entry["tool_call_id"] = message.tool_call_id
        messages.append(entry)
    return messages


def _arguments_object(value: Any) -> Any:
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except ValueError:
            return value
        return decoded if isinstance(decoded, dict) else value
    return value


def flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "\n".join(parts)
    return ""


TOOL_MARKER = "<tool_call>"
TOOL_END = "</tool_call>"


def parse_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []
    remaining = text
    while TOOL_MARKER in remaining:
        before, _, rest = remaining.partition(TOOL_MARKER)
        body, closed, after = rest.partition(TOOL_END)
        if not closed:
            break
        remaining = before + after
        try:
            data = json.loads(body.strip())
        except ValueError:
            continue
        if not isinstance(data, dict) or not isinstance(data.get("name"), str):
            continue
        arguments = data.get("arguments", {})
        calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {
                    "name": data["name"],
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                },
            }
        )
    return remaining.strip(), calls


def hold_back(buffer: str, tokens: list[str]) -> tuple[str, str]:
    keep = 0
    for token in tokens:
        limit = min(len(buffer), len(token) - 1)
        for size in range(limit, keep, -1):
            if buffer.endswith(token[:size]):
                keep = size
                break
    return buffer[: len(buffer) - keep], buffer[len(buffer) - keep :]


def earliest_stop(buffer: str, stops: list[str]) -> tuple[int, str] | None:
    best: tuple[int, str] | None = None
    for stop in stops:
        index = buffer.find(stop)
        if index != -1 and (best is None or index < best[0]):
            best = (index, stop)
    return best


def parse_fenced_tool_call(segment: str, allowed_names: set[str]) -> dict[str, Any] | None:
    text = segment.strip()
    if text.startswith("```"):
        newline = text.find("\n")
        if newline == -1:
            return None
        text = text[newline + 1 :]
    if text.endswith("```"):
        text = text[: -len("```")]
    try:
        data = json.loads(text.strip())
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    name = data.get("name") or data.get("function")
    if not isinstance(name, str) or name not in allowed_names:
        return None
    arguments = data.get("arguments", {})
    if isinstance(arguments, str):
        try:
            decoded = json.loads(arguments)
        except ValueError:
            decoded = arguments
        arguments = decoded if isinstance(decoded, dict) else {}
    if not isinstance(arguments, dict):
        arguments = {}
    return {
        "id": f"call_{uuid.uuid4().hex[:24]}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
    }


class StreamFilter:
    def __init__(self, stops: list[str], tool_names: Any = ()) -> None:
        self.stops = stops
        self.tool_names = {name for name in tool_names if isinstance(name, str)}
        self.buffer = ""
        self.tool_buffer = ""
        self.in_tool = False
        self.stop_hit: str | None = None
        self.calls: list[dict[str, Any]] = []

    def feed(self, text: str) -> list[str]:
        if self.stop_hit is not None:
            return []
        self.buffer += text
        outputs: list[str] = []
        while self.buffer:
            if self.in_tool:
                combined = self.tool_buffer + self.buffer
                stop = earliest_stop(combined, self.stops)
                end = combined.find(TOOL_END)
                if stop is not None and (end == -1 or stop[0] < end):
                    self.stop_hit = stop[1]
                    self.buffer = ""
                    self.tool_buffer = ""
                    break
                if end == -1:
                    self.tool_buffer = combined
                    self.buffer = ""
                    break
                body = combined[:end]
                self.buffer = combined[end + len(TOOL_END) :]
                self.tool_buffer = ""
                self.in_tool = False
                _, parsed = parse_tool_calls(TOOL_MARKER + body + TOOL_END)
                self.calls.extend(parsed)
                continue
            marker = self.buffer.find(TOOL_MARKER)
            stop = earliest_stop(self.buffer, self.stops)
            if marker != -1 and (stop is None or marker < stop[0]):
                before = self.buffer[:marker]
                if before:
                    outputs.append(before)
                self.buffer = self.buffer[marker + len(TOOL_MARKER) :]
                self.in_tool = True
                self.tool_buffer = ""
                continue
            if stop is not None:
                before = self.buffer[: stop[0]]
                if before:
                    outputs.append(before)
                self.stop_hit = stop[1]
                self.buffer = ""
                break
            if self.tool_names:
                fence = self.buffer.find("```")
                if fence != -1:
                    close = self.buffer.find("```", fence + 3)
                    if close == -1:
                        if fence:
                            outputs.append(self.buffer[:fence])
                            self.buffer = self.buffer[fence:]
                        break
                    segment = self.buffer[fence : close + 3]
                    if fence:
                        outputs.append(self.buffer[:fence])
                    call = parse_fenced_tool_call(segment, self.tool_names)
                    if call is not None:
                        self.calls.append(call)
                    else:
                        outputs.append(segment)
                    self.buffer = self.buffer[close + 3 :]
                    continue
            safe, keep = hold_back(self.buffer, [TOOL_MARKER, *self.stops])
            if safe:
                outputs.append(safe)
            self.buffer = keep
            break
        if self.stop_hit is not None:
            self.buffer = ""
        return outputs

    def flush(self) -> list[str]:
        if self.in_tool or self.stop_hit is not None:
            self.buffer = ""
            return []
        text = self.buffer
        self.buffer = ""
        if self.tool_names and text.strip().startswith("```"):
            call = parse_fenced_tool_call(text, self.tool_names)
            if call is not None:
                self.calls.append(call)
                return []
        return [text] if text else []


def authorize(request: Request) -> None:
    if not TOKEN:
        raise HTTPException(status_code=503, detail="inference token is not configured")
    header = request.headers.get("authorization", "")
    scheme, _, value = header.partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(value, TOKEN):
        raise HTTPException(
            status_code=401,
            detail="invalid inference token",
            headers={"WWW-Authenticate": "Bearer"},
        )


def _int_env_or_none(name: str) -> int | None:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return None
    value = int(raw)
    return value or None


def redact(text: str) -> str:
    result = str(text or "")
    if len(TOKEN) >= 8:
        result = result.replace(TOKEN, "<redacted>")
    result = re.sub(r"(?i)(bearer\s+)\S+", r"\1<redacted>", result)
    result = re.sub(
        r"(?i)(authorization\s*[:=]\s*(?:bearer\s+)?)[^\s\"',}]+", r"\1<redacted>", result
    )
    result = re.sub(
        r"(?i)\b((?:token|api[-_]?key|apikey|password|passwd|secret|code|state|inference[-_]?token|freehost_(?:inference_token|api_key))\b\s*[\"']?\s*[:=]\s*[\"']?)[^\s\"',}&]+",
        r"\1<redacted>",
        result,
    )
    result = re.sub(
        r"(?i)(\"(?:token|api[-_]?key|apikey|password|secret|inference_token)\"\s*:\s*\")[^\"]*\"",
        r'\1<redacted>"',
        result,
    )
    result = re.sub(r"\bhf_[A-Za-z0-9]{8,}\b|\bsk-[A-Za-z0-9_-]{8,}\b|\bgh[op]_[A-Za-z0-9]{8,}\b", "<redacted>", result)
    return result.strip()


def cache_root() -> Path:
    override = os.getenv("HF_HUB_CACHE")
    if override:
        return Path(override)
    return Path(os.getenv("HF_HOME", "/content/freehost/hf")) / "hub"


def repo_cache_dirname(repo: str) -> str:
    return "models--" + repo.replace("/", "--")


def _dir_bytes(path: Path) -> int:
    total = 0
    seen: set[tuple[int, int]] = set()
    for entry in path.rglob("*"):
        try:
            info = entry.stat()
        except OSError:
            continue
        if not stat_module.S_ISREG(info.st_mode):
            continue
        key = (info.st_dev, info.st_ino)
        if key in seen:
            continue
        seen.add(key)
        total += info.st_size
    return total


def _referenced_files(root: Path) -> set[Path]:
    referenced: set[Path] = set()
    for link in root.glob("models--*/snapshots/**/*"):
        if link.is_symlink():
            referenced.add(link.resolve())
    return referenced


def _prune_unreferenced_cas(root: Path) -> int:
    blobs_root = root / "blobs"
    if not blobs_root.is_dir():
        return 0
    referenced = _referenced_files(root)
    freed = 0
    for entry in list(blobs_root.rglob("*")):
        if entry.is_symlink() or not entry.is_file():
            continue
        if entry.resolve() in referenced:
            continue
        try:
            freed += entry.stat().st_size
            entry.unlink()
        except OSError:
            continue
    return freed


def _repo_from_dirname(name: str) -> str:
    return name.removeprefix("models--").replace("--", "/", 1)


def cache_usage(root: Path | None = None) -> dict[str, Any]:
    root = root or cache_root()
    models: list[dict[str, Any]] = []
    total = _dir_bytes(root) if root.is_dir() else 0
    if root.is_dir():
        for entry in sorted(root.iterdir(), key=lambda p: p.name):
            if not entry.is_dir() or not entry.name.startswith("models--"):
                continue
            size = _dir_bytes(entry)
            try:
                updated = entry.stat().st_mtime
            except OSError:
                updated = None
            models.append(
                {"repo": _repo_from_dirname(entry.name), "bytes": size, "updated_at": updated}
            )
    free_bytes = None
    probe = root
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        free_bytes = shutil.disk_usage(probe).free
    except OSError:
        pass
    return {
        "cache_root": str(root),
        "cache_bytes": total,
        "cache_max_bytes": CACHE_MAX_BYTES if root == cache_root() else None,
        "disk_free_bytes": free_bytes,
        "disk_reserve_bytes": DISK_RESERVE_BYTES,
        "models": models,
    }


OWNED_MARKER = ".freehost-owned"


def _cache_owned(root: Path) -> bool:
    if (root / OWNED_MARKER).exists():
        return True
    return root.resolve() == Path("/content/freehost/hf/hub").resolve()


def mark_cache_owned(root: Path) -> None:
    try:
        root.mkdir(parents=True, exist_ok=True)
        (root / OWNED_MARKER).touch(exist_ok=True)
    except OSError:
        pass


def prune_cache(
    root: Path | None = None,
    *,
    active_repo: str = MODEL,
    max_bytes: int | None = None,
) -> dict[str, Any]:
    root = (root or cache_root()).resolve()
    budget = CACHE_MAX_BYTES if max_bytes is None and root == cache_root() else max_bytes
    if not _cache_owned(root):
        usage = cache_usage(root)
        return {
            "deleted": [],
            "freed_bytes": 0,
            "cache_bytes": usage["cache_bytes"],
            "cache_max_bytes": budget,
            "disk_free_bytes": usage["disk_free_bytes"],
            "protected_repo": active_repo,
            "error": (
                f"refusing to prune unverified cache root {root}: "
                "FreeHost only prunes caches it manages (ownership marker missing)"
            ),
        }
    usage = cache_usage(root)
    total = int(usage["cache_bytes"])
    active_dir = repo_cache_dirname(active_repo)
    candidates: list[tuple[float, Path, int]] = []
    if root.is_dir():
        for entry in root.iterdir():
            if not entry.is_dir() or not entry.name.startswith("models--"):
                continue
            if entry.name == active_dir:
                continue
            if entry.resolve().parent != root:
                continue
            try:
                mtime = entry.stat().st_mtime
            except OSError:
                mtime = 0.0
            candidates.append((mtime, entry, _dir_bytes(entry)))
    candidates.sort(key=lambda item: (item[0], item[1].name))
    deleted: list[str] = []
    before_total = total
    for _, entry, _size in candidates:
        if budget is not None and total <= budget:
            break
        shutil.rmtree(entry)
        deleted.append(_repo_from_dirname(entry.name))
        _prune_unreferenced_cas(root)
        total = int(cache_usage(root)["cache_bytes"] or 0)
    after = cache_usage(root)
    freed = max(before_total - int(after["cache_bytes"] or 0), 0)
    return {
        "deleted": deleted,
        "freed_bytes": freed,
        "cache_bytes": after["cache_bytes"],
        "cache_max_bytes": budget,
        "disk_free_bytes": after["disk_free_bytes"],
        "protected_repo": active_repo,
    }


def verify_snapshot(snapshot: Path, root: Path | None = None) -> list[str]:
    problems: list[str] = []
    if not (snapshot / "config.json").is_file():
        problems.append("config.json is missing")
    if not list(snapshot.glob("*.safetensors")) and not list(snapshot.glob("*.bin")):
        problems.append("no weight file (.safetensors/.bin) is present")
    for weight in list(snapshot.glob("*.safetensors")) + list(snapshot.glob("*.bin")):
        try:
            if weight.stat().st_size == 0:
                problems.append(f"weight file {weight.name} is empty")
        except OSError:
            problems.append(f"weight file {weight.name} is unreadable")
    if not (snapshot / "tokenizer_config.json").exists() and not (snapshot / "tokenizer.json").exists():
        problems.append("no tokenizer files are present")
    index = snapshot / "model.safetensors.index.json"
    if index.is_file():
        try:
            weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map") or {}
        except (OSError, ValueError, AttributeError):
            problems.append("model.safetensors.index.json is unreadable")
        else:
            for shard in sorted(set(weight_map.values())):
                if not (snapshot / shard).is_file():
                    problems.append(f"shard {shard} referenced by the index is missing")
    blobs = snapshot.resolve().parent.parent / "blobs"
    if blobs.is_dir() and snapshot.is_dir():
        targets = set()
        for entry in snapshot.iterdir():
            if entry.is_symlink():
                targets.add(Path(os.readlink(entry)).name)
        incomplete = {
            path.name.removesuffix(".incomplete") for path in blobs.glob("*.incomplete")
        }
        if targets & incomplete:
            problems.append("incomplete download blobs for this snapshot remain in the cache")
    return problems


def check_disk_budget(
    *,
    free_bytes: int | None,
    artifact_bytes: int | None,
    cache_bytes: int | None,
    cache_max_bytes: int,
    reserve_bytes: int,
    already_cached: bool = False,
    download_bytes: int | None = None,
) -> None:
    problems: list[str] = []
    if artifact_bytes is not None and artifact_bytes > cache_max_bytes:
        problems.append(
            f"cache budget exceeded: model artifact {artifact_bytes} bytes exceeds "
            f"FREEHOST_CACHE_MAX_BYTES {cache_max_bytes}; raise FREEHOST_CACHE_MAX_BYTES"
        )
    if not already_cached and artifact_bytes is not None and cache_bytes is not None:
        if cache_bytes + artifact_bytes > cache_max_bytes:
            problems.append(
                f"cache budget exceeded: cached {cache_bytes} bytes + artifact {artifact_bytes} bytes "
                f"would exceed FREEHOST_CACHE_MAX_BYTES {cache_max_bytes}; prune inactive models"
            )
    if free_bytes is None:
        problems.append("free disk space could not be measured")
    elif artifact_bytes is not None and not already_cached:
        needed = download_bytes if download_bytes is not None else artifact_bytes
        if free_bytes < needed + reserve_bytes:
            problems.append(
                f"insufficient disk: {free_bytes} bytes free, need {needed} download bytes "
                f"plus reserve {reserve_bytes} bytes"
            )
    elif free_bytes < reserve_bytes:
        problems.append(
            f"insufficient disk: {free_bytes} bytes free is below the {reserve_bytes} byte reserve"
        )
    if problems:
        raise ValueError("; ".join(problems))


def resolve_model_metadata(
    repo: str,
    revision: str | None = None,
    *,
    api: Any = None,
) -> tuple[str, int | None]:
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    info = api.model_info(repo, revision=revision, files_metadata=True)
    sha = getattr(info, "sha", None)
    if not sha:
        raise ValueError(f"could not resolve an immutable revision for {repo}")
    total = 0
    known = False
    for sibling in getattr(info, "siblings", None) or []:
        size = getattr(sibling, "size", None)
        if isinstance(size, int):
            total += size
            known = True
    return sha, total if known else None


def _snapshot_download(repo: str, revision: str) -> Path:
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(repo_id=repo, revision=revision, cache_dir=str(cache_root()))
    )


def ensure_snapshot(
    repo: str,
    revision: str,
    artifact_bytes: int | None,
    *,
    root: Path | None = None,
    download: Callable[[str, str], Path] | None = None,
    attempts: int = 2,
) -> tuple[Path, bool]:
    root = root or cache_root()
    download = download or _snapshot_download
    usage = cache_usage(root)
    snapshot_dir = root / repo_cache_dirname(repo) / "snapshots" / revision
    already_cached = snapshot_dir.is_dir() and not verify_snapshot(snapshot_dir, root)
    cache_max = CACHE_MAX_BYTES if root == cache_root() else max(
        int(usage["cache_bytes"] or 0) + (artifact_bytes or 0), artifact_bytes or 0
    )
    repo_dir = root / repo_cache_dirname(repo)
    existing_repo_bytes = _dir_bytes(repo_dir) if repo_dir.is_dir() else 0
    missing_bytes = (
        max(artifact_bytes - existing_repo_bytes, 0) if artifact_bytes is not None else None
    )
    if not already_cached:
        check_disk_budget(
            free_bytes=usage["disk_free_bytes"],
            artifact_bytes=artifact_bytes,
            cache_bytes=None,
            cache_max_bytes=cache_max,
            reserve_bytes=DISK_RESERVE_BYTES,
            download_bytes=missing_bytes,
        )
        other_bytes = int(usage["cache_bytes"] or 0) - existing_repo_bytes
        if artifact_bytes is not None and other_bytes + artifact_bytes > cache_max:
            prune_cache(
                root,
                active_repo=repo,
                max_bytes=cache_max - artifact_bytes + existing_repo_bytes,
            )
            usage = cache_usage(root)
            other_bytes = int(usage["cache_bytes"] or 0) - existing_repo_bytes
            check_disk_budget(
                free_bytes=usage["disk_free_bytes"],
                artifact_bytes=artifact_bytes,
                cache_bytes=other_bytes,
                cache_max_bytes=cache_max,
                reserve_bytes=DISK_RESERVE_BYTES,
                download_bytes=missing_bytes,
            )
    if already_cached:
        return snapshot_dir, True
    mark_cache_owned(root)
    last_error: Exception | None = None
    for _ in range(max(attempts, 1)):
        try:
            snapshot = Path(download(repo, revision))
        except Exception as exc:
            last_error = exc
            continue
        problems = verify_snapshot(snapshot, root)
        if not problems:
            return snapshot, already_cached
        last_error = ValueError(f"snapshot for {repo}@{revision} is incomplete: {'; '.join(problems)}")
    raise RuntimeError(
        f"model download failed or snapshot is incomplete for {repo}@{revision}: "
        f"{redact(str(last_error))[:400]}"
    )


def quantization_spec(precision: str, dtype_name: str = "float16") -> dict[str, Any]:
    if precision == "bnb-4bit":
        return {
            "load_in_4bit": True,
            "bnb_4bit_compute_dtype": dtype_name,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
            "device_map": "auto",
        }
    if precision == "bnb-8bit":
        return {"load_in_8bit": True, "device_map": "auto"}
    return {"dtype": dtype_name}


def build_load_kwargs(
    precision: str,
    dtype: Any,
    config_cls: Any = None,
    device: str | None = None,
) -> dict[str, Any]:
    if precision == "fp16":
        kwargs: dict[str, Any] = {
            "dtype": dtype,
            "low_cpu_mem_usage": True,
            "attn_implementation": "sdpa",
        }
        if device is not None:
            kwargs["device_map"] = {"": device}
        return kwargs
    if precision == "bnb-4bit":
        spec = quantization_spec(precision, getattr(dtype, "__name__", str(dtype)))
        config_kwargs = {
            key: value
            for key, value in spec.items()
            if key not in {"device_map"}
        }
        if config_cls is not None:
            config_kwargs["bnb_4bit_compute_dtype"] = dtype
            return {
                "quantization_config": config_cls(**config_kwargs),
                "device_map": "auto",
                "low_cpu_mem_usage": True,
                "attn_implementation": "sdpa",
            }
        return {
            **config_kwargs,
            "device_map": "auto",
            "low_cpu_mem_usage": True,
            "attn_implementation": "sdpa",
        }
    if precision == "bnb-8bit":
        if config_cls is not None:
            return {
                "quantization_config": config_cls(load_in_8bit=True),
                "device_map": "auto",
                "low_cpu_mem_usage": True,
                "attn_implementation": "sdpa",
            }
        return {
            "load_in_8bit": True,
            "device_map": "auto",
            "low_cpu_mem_usage": True,
            "attn_implementation": "sdpa",
        }
    raise ValueError(f"unsupported quantization '{precision}'")


def validate_quantization(
    precision: str,
    *,
    cuda_available: bool,
    compute_capability: float | None,
    has_bitsandbytes: bool,
) -> None:
    if precision == "fp16":
        return
    if precision not in {"bnb-4bit", "bnb-8bit"}:
        raise ValueError(
            f"unsupported quantization '{precision}'; supported: fp16, bnb-4bit, bnb-8bit"
        )
    if not has_bitsandbytes:
        raise ValueError(
            f"quantization {precision} requires bitsandbytes, which is not installed; "
            "refusing to fall back to fp16"
        )
    if not cuda_available:
        raise ValueError(
            f"quantization {precision} requires CUDA; refusing to fall back to CPU or fp16"
        )
    minimum = 7.5 if precision == "bnb-4bit" else 6.0
    if compute_capability is None or compute_capability < minimum:
        raise ValueError(
            f"quantization {precision} requires GPU compute capability >= {minimum}, "
            f"detected {compute_capability}; refusing to fall back to fp16"
        )


def total_ram_bytes() -> int | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        pass
    if os.name == "nt":
        try:
            import ctypes

            class MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatusEx()
            status.dwLength = ctypes.sizeof(MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys) or None
        except Exception:
            return None
    return None


def check_resource_env(torch: Any, device: str) -> None:
    problems: list[str] = []
    min_ram = _int_env_or_none("FREEHOST_MIN_RAM_BYTES")
    if min_ram is not None:
        total_ram = total_ram_bytes()
        if total_ram is None:
            problems.append("RAM: total RAM could not be measured")
        elif total_ram < min_ram:
            problems.append(f"RAM: {total_ram} bytes measured, need at least {min_ram} bytes")
    min_vram = _int_env_or_none("FREEHOST_MIN_VRAM_BYTES")
    if min_vram is not None and device == "cuda":
        try:
            free_vram, _total = torch.cuda.mem_get_info()
        except Exception:
            free_vram = None
        if free_vram is None:
            problems.append("VRAM: free GPU memory could not be measured")
        elif free_vram < min_vram:
            problems.append(
                f"VRAM: {free_vram} bytes free, need at least {min_vram} bytes"
            )
    if min_vram is not None and device != "cuda" and QUANTIZATION != "fp16":
        problems.append(f"VRAM: precision {QUANTIZATION} requires CUDA")
    if problems:
        raise ValueError("model preflight failed: " + "; ".join(problems))


def load_model() -> None:
    global _MODEL, _TOKENIZER
    with _LOAD_LOCK:
        if STATE["status"] == "ready":
            return
    started = time.perf_counter()
    try:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        validate_transformers_version(transformers.__version__)

        if torch.cuda.is_available():
            device = "cuda"
            torch.backends.cuda.matmul.allow_tf32 = True
            dtype = torch.float16
        else:
            device = "cpu"
            dtype = torch.float32

        import importlib.util

        capability = None
        if device == "cuda":
            major, minor = torch.cuda.get_device_capability(0)
            capability = major + minor / 10.0
        validate_quantization(
            QUANTIZATION,
            cuda_available=device == "cuda",
            compute_capability=capability,
            has_bitsandbytes=importlib.util.find_spec("bitsandbytes") is not None,
        )
        if not ALLOW_RESOURCE_OVERRIDE:
            check_resource_env(torch, device)
        STATE["phase"] = "resolving"
        expected = _int_env_or_none("FREEHOST_EXPECTED_ARTIFACT_BYTES")
        revision: str | None = None
        artifact_bytes: int | None = None
        artifact_source: str | None = None
        pinned_snapshot = (
            cache_root() / repo_cache_dirname(MODEL) / "snapshots" / MODEL_REVISION
            if MODEL_REVISION
            else None
        )
        if (
            MODEL_REVISION
            and pinned_snapshot is not None
            and pinned_snapshot.is_dir()
            and not verify_snapshot(pinned_snapshot)
        ):
            revision = MODEL_REVISION
            artifact_bytes = expected
            artifact_source = "pinned-cache" if expected is not None else None
        else:
            revision, artifact_bytes = resolve_model_metadata(MODEL, MODEL_REVISION)
            if artifact_bytes is None:
                artifact_bytes = expected
                artifact_source = "profile-estimate" if expected is not None else None
            else:
                artifact_source = "huggingface-metadata"
        STATE.update(
            revision=revision,
            artifact_bytes=artifact_bytes,
            artifact_bytes_source=artifact_source,
            phase="downloading",
        )
        download_started = time.perf_counter()
        snapshot, cache_hit = ensure_snapshot(MODEL, revision, artifact_bytes)
        STATE.update(
            download_s=round(time.perf_counter() - download_started, 2),
            cache_hit=cache_hit,
            phase="loading",
        )
        usage = cache_usage()
        STATE.update(
            cache_bytes=usage["cache_bytes"],
            disk_free_bytes=usage["disk_free_bytes"],
        )
        tokenizer = AutoTokenizer.from_pretrained(
            str(snapshot), local_files_only=True
        )
        tokenizer.truncation_side = "left"
        if QUANTIZATION == "fp16":
            load_kwargs: dict[str, Any] = build_load_kwargs(QUANTIZATION, dtype, device=device)
        else:
            from transformers import BitsAndBytesConfig

            load_kwargs = build_load_kwargs(QUANTIZATION, dtype, BitsAndBytesConfig, device=device)
        load_kwargs["local_files_only"] = True
        try:
            model = AutoModelForCausalLM.from_pretrained(str(snapshot), **load_kwargs)
        except TypeError:
            retry_kwargs = dict(load_kwargs)
            retry_kwargs.pop("attn_implementation", None)
            if "dtype" in retry_kwargs:
                retry_kwargs["torch_dtype"] = retry_kwargs.pop("dtype")
            if retry_kwargs == load_kwargs:
                raise
            model = AutoModelForCausalLM.from_pretrained(str(snapshot), **retry_kwargs)
        if QUANTIZATION == "fp16":
            model.to(device)
        model.eval()
        _MODEL = model
        _TOKENIZER = tokenizer
        _PREFIX_CACHE["token_ids"] = []
        _PREFIX_CACHE["cache"] = None

        gpu = None
        total_mb = used_mb = None
        if device == "cuda":
            gpu = torch.cuda.get_device_name(0)
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            total_mb = int(total_bytes / (1024 * 1024))
            used_mb = int((total_bytes - free_bytes) / (1024 * 1024))

        STATE.update(
            status="ready",
            phase="ready",
            loaded_at=time.time(),
            model_load_s=round(time.perf_counter() - started, 2),
            device=device,
            gpu=gpu,
            vram_total_mb=total_mb,
            vram_used_mb=used_mb,
            error=None,
        )
    except Exception as exc:
        STATE.update(
            status="error",
            phase="error",
            error=redact(f"{type(exc).__name__}: {exc}")[:500],
            model_load_s=round(time.perf_counter() - started, 2),
        )


def sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": MODEL,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def _run_generation(
    request: ChatRequest,
    out: "queue.Queue[tuple[str, Any]]",
    cancel: threading.Event,
) -> None:
    if not _GENERATION_LOCK.acquire(cancel):
        out.put(("error", "cancelled while waiting for generation lock"))
        return
    try:
        _run_generation_locked(request, out, cancel)
    finally:
        _GENERATION_LOCK.release()


def _run_generation_locked(
    request: ChatRequest,
    out: "queue.Queue[tuple[str, Any]]",
    cancel: threading.Event,
) -> None:
    try:
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

        assert _MODEL is not None and _TOKENIZER is not None
        tools, choice_mode, named_tool = tool_policy(request)
        messages = template_messages(request)
        template_kwargs: dict[str, Any] = {}
        if tools:
            template_kwargs["tools"] = tools
        prompt = _TOKENIZER.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **template_kwargs
        )
        inputs = _TOKENIZER(prompt, return_tensors="pt").to(_MODEL.device)

        stops = stop_sequences(request.stop)
        halt = threading.Event()

        class StopGeneration(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs) -> bool:
                return cancel.is_set() or halt.is_set()

        streamer = TextIteratorStreamer(
            _TOKENIZER, skip_prompt=True, skip_special_tokens=True, timeout=600.0
        )
        max_new_tokens = output_token_budget(request)
        prompt_tokens = int(inputs["input_ids"].shape[1])
        check_context_budget(prompt_tokens, max_new_tokens, MAX_INPUT_TOKENS)
        prompt_ids = inputs["input_ids"][0].tolist()
        cached_tokens, past_key_values = prefix_cache_lookup(prompt_ids)
        lookup_tokens = PROMPT_LOOKUP_TOKENS if past_key_values is None else 0
        if past_key_values is not None:
            generate_inputs: dict[str, Any] = {**inputs, "past_key_values": past_key_values}
        else:
            generate_inputs = dict(inputs)
        generate_kwargs: dict[str, Any] = {
            **generate_inputs,
            "streamer": streamer,
            "max_new_tokens": max_new_tokens,
            **build_generate_options(request.temperature, request.top_p, lookup_tokens),
            "repetition_penalty": 1.05,
            "pad_token_id": _TOKENIZER.eos_token_id,
            "use_cache": True,
            "return_dict_in_generate": True,
            "stopping_criteria": StoppingCriteriaList([StopGeneration()]),
        }
        holder: dict[str, Any] = {}

        def generate() -> None:
            try:
                holder["outputs"] = _MODEL.generate(**generate_kwargs)
            except Exception as exc:
                holder["error"] = exc
            finally:
                streamer.end()

        worker = threading.Thread(target=generate, daemon=True)
        started = time.perf_counter()
        first_token_at = None
        pieces: list[str] = []
        raw_parts: list[str] = []
        parser = StreamFilter(
            stops,
            [(tool.get("function") or {}).get("name") for tool in tools],
        )
        worker.start()

        def emit(text: str) -> None:
            if text:
                pieces.append(text)
                out.put(("delta", text))

        for text in streamer:
            if cancel.is_set():
                halt.set()
                break
            if not text:
                continue
            if first_token_at is None:
                first_token_at = time.perf_counter()
            raw_parts.append(text)
            for safe in parser.feed(text):
                emit(safe)
            if parser.stop_hit is not None:
                halt.set()
                break
        for safe in parser.flush():
            emit(safe)
        halt.set()
        worker.join(timeout=30)
        if "error" in holder:
            raise holder["error"]

        raw_text = "".join(raw_parts)
        calls = apply_tool_policy(parser.calls, choice_mode, named_tool)

        outputs = holder.get("outputs")
        sequences = getattr(outputs, "sequences", outputs)
        if sequences is not None:
            completion_tokens = int(sequences.shape[1]) - prompt_tokens
        else:
            completion_tokens = len(
                _TOKENIZER(raw_text, add_special_tokens=False)["input_ids"]
            )
        if not worker.is_alive():
            prefix_cache_store(prompt_ids, getattr(outputs, "past_key_values", None))
        completion_tokens = max(completion_tokens, 0)
        finished = time.perf_counter()
        decode_s = max(finished - (first_token_at or started), 1e-6)
        if parser.stop_hit is not None or cancel.is_set():
            finish_reason = "stop"
        elif outputs is not None and completion_tokens >= max_new_tokens:
            finish_reason = "length"
        else:
            finish_reason = "stop"
        stats = {
            "ttft_ms": round(((first_token_at or finished) - started) * 1000, 1),
            "prompt_tokens": prompt_tokens,
            "cached_prompt_tokens": cached_tokens,
            "prompt_lookup_tokens": lookup_tokens,
            "completion_tokens": completion_tokens,
            "decode_tokens_per_s": round(completion_tokens / decode_s, 2),
            "total_ms": round((finished - started) * 1000, 1),
            "cancelled": cancel.is_set(),
            "tool_calls": len(calls),
            "finish_reason": finish_reason,
            "stop_sequence": parser.stop_hit,
        }
        if calls:
            out.put(("tool_calls", calls))
        out.put(("done", stats))
    except Exception as exc:
        out.put(("error", f"{type(exc).__name__}: {exc}"[:500]))


def api_key_dependency(request: Request) -> None:
    authorize(request)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if os.getenv("FREEHOST_SKIP_MODEL_LOAD") == "1":
        STATE.update(status="ready", device="test", model_load_s=0.0)
    else:
        threading.Thread(target=load_model, daemon=True).start()
    yield


app = FastAPI(title="FreeHost remote agent", version="0.1.0", lifespan=lifespan)


@app.get("/health", dependencies=[Depends(api_key_dependency)])
def health() -> JSONResponse:
    status = STATE["status"]
    payload = {key: value for key, value in STATE.items() if key != "last"}
    return JSONResponse(status_code=200 if status == "ready" else 503, content=payload)


@app.get("/v1/models", dependencies=[Depends(api_key_dependency)])
def models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [{"id": MODEL, "object": "model", "owned_by": "freehost"}],
    }


@app.get("/stats", dependencies=[Depends(api_key_dependency)])
def stats() -> dict[str, Any]:
    return {"model": MODEL, "engine": ENGINE, "last": STATE["last"]}


@app.get("/cache", dependencies=[Depends(api_key_dependency)])
def cache_status() -> dict[str, Any]:
    usage = cache_usage()
    usage["active_repo"] = MODEL
    usage["phase"] = STATE["phase"]
    usage["revision"] = STATE["revision"]
    return usage


class PruneRequest(BaseModel):
    max_bytes: int | None = None


@app.post("/cache/prune", dependencies=[Depends(api_key_dependency)])
def cache_prune(body: PruneRequest) -> dict[str, Any]:
    if body.max_bytes is not None and body.max_bytes < 0:
        raise HTTPException(status_code=400, detail="max_bytes must not be negative")
    return prune_cache(active_repo=MODEL, max_bytes=body.max_bytes)


def _completion_payload(
    request: ChatRequest,
    text: str,
    stats: dict[str, Any],
    tool_calls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": text or None}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls"
                if tool_calls
                else stats.get("finish_reason", "stop"),
            }
        ],
        "usage": {
            "prompt_tokens": stats.get("prompt_tokens", 0),
            "completion_tokens": stats.get("completion_tokens", 0),
            "total_tokens": stats.get("prompt_tokens", 0) + stats.get("completion_tokens", 0),
        },
        "freehost": stats,
    }


async def collect_completion(
    request: Request,
    events: "queue.Queue[tuple[str, Any]]",
    cancel: threading.Event,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    import asyncio

    pieces: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    stats: dict[str, Any] = {}
    try:
        while True:
            try:
                kind, value = await asyncio.to_thread(events.get, True, 0.2)
            except queue.Empty:
                if await request.is_disconnected():
                    cancel.set()
                    raise HTTPException(status_code=499, detail="client disconnected")
                continue
            if kind == "delta":
                pieces.append(value)
            elif kind == "tool_calls":
                tool_calls = value
            elif kind == "done":
                stats = value
                break
            else:
                raise HTTPException(status_code=502, detail=value)
    finally:
        cancel.set()
    return "".join(pieces), tool_calls, stats


@app.post("/v1/chat/completions", dependencies=[Depends(api_key_dependency)])
async def chat_completions(request: Request, body: ChatRequest):
    if STATE["status"] == "error":
        raise HTTPException(status_code=503, detail=f"model failed to load: {STATE['error']}")
    if STATE["status"] != "ready":
        raise HTTPException(status_code=503, detail="model is still loading")

    try:
        tool_policy(body)
        for message in body.messages:
            ensure_text_only(message.content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    events: "queue.Queue[tuple[str, Any]]" = queue.Queue()
    cancel = threading.Event()
    threading.Thread(
        target=_run_generation, args=(body, events, cancel), daemon=True
    ).start()

    if not body.stream:
        text, tool_calls, stats = await collect_completion(request, events, cancel)
        STATE["last"] = stats
        return _completion_payload(body, text, stats, tool_calls)

    async def stream():
        sent_role = False
        try:
            while True:
                if await request.is_disconnected():
                    cancel.set()
                    break
                try:
                    kind, value = await asyncio.to_thread(events.get, True, 0.2)
                except queue.Empty:
                    continue
                if kind == "delta":
                    if not sent_role:
                        yield sse(chunk({"role": "assistant", "content": ""}))
                        sent_role = True
                    yield sse(chunk({"content": value}))
                elif kind == "tool_calls":
                    if not sent_role:
                        yield sse(chunk({"role": "assistant", "content": ""}))
                        sent_role = True
                    indexed = [
                        {"index": index, **call} for index, call in enumerate(value)
                    ]
                    yield sse(chunk({"tool_calls": indexed}))
                elif kind == "done":
                    STATE["last"] = value
                    finish = (
                        "tool_calls"
                        if value.get("tool_calls")
                        else value.get("finish_reason", "stop")
                    )
                    final = chunk({}, finish)
                    final["usage"] = {
                        "prompt_tokens": value.get("prompt_tokens", 0),
                        "completion_tokens": value.get("completion_tokens", 0),
                        "total_tokens": value.get("prompt_tokens", 0)
                        + value.get("completion_tokens", 0),
                    }
                    final["freehost"] = value
                    yield sse(final)
                    break
                else:
                    yield sse({"error": {"message": str(value), "type": "inference_error"}})
                    break
        finally:
            cancel.set()
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.getenv("FREEHOST_REMOTE_PORT", "18080")))
    args = parser.parse_args()
    if not TOKEN or len(TOKEN) < 24:
        raise SystemExit("FREEHOST_INFERENCE_TOKEN must be set to a strong random value")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info", access_log=True)


if __name__ == "__main__":
    main()
