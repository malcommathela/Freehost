import json
import os

os.environ["FREEHOST_INFERENCE_TOKEN"] = "test-token-that-is-long-enough"
os.environ["FREEHOST_SKIP_MODEL_LOAD"] = "1"

from fastapi.testclient import TestClient

from freehost import remote_agent


HEADERS = {"Authorization": "Bearer test-token-that-is-long-enough"}


def test_remote_health_requires_data_plane_token():
    with TestClient(remote_agent.app) as client:
        assert client.get("/health").status_code == 401
        assert client.get("/health", headers={"Authorization": "Bearer wrong"}).status_code == 401
        response = client.get("/health", headers=HEADERS)
    assert response.status_code == 200
    assert response.json()["status"] == "ready"
    assert response.json()["engine"] == "transformers"


def test_remote_models_are_listed():
    with TestClient(remote_agent.app) as client:
        response = client.get("/v1/models", headers=HEADERS)
    assert response.json()["data"][0]["id"] == remote_agent.MODEL


def test_flatten_content_keeps_text_blocks_only():
    assert remote_agent.flatten_content("hello") == "hello"
    assert (
        remote_agent.flatten_content(
            [{"type": "text", "text": "a"}, {"type": "image", "source": {}}, {"type": "text", "text": "b"}]
        )
        == "a\nb"
    )


def test_sse_chunk_shape_is_openai_compatible():
    payload = remote_agent.chunk({"content": "hello"})
    assert payload["object"] == "chat.completion.chunk"
    assert payload["choices"][0]["delta"]["content"] == "hello"
    assert payload["model"] == remote_agent.MODEL


def test_parse_tool_calls_extracts_calls_and_removes_markup():
    text = (
        'Let me check. <tool_call>{"name": "get_weather", '
        '"arguments": {"city": "Paris"}}</tool_call>'
    )
    remaining, calls = remote_agent.parse_tool_calls(text)
    assert remaining == "Let me check."
    assert len(calls) == 1
    assert calls[0]["type"] == "function"
    assert calls[0]["function"]["name"] == "get_weather"
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Paris"}


def test_parse_tool_calls_ignores_malformed_and_unclosed_blocks():
    assert remote_agent.parse_tool_calls("plain text")[1] == []
    assert remote_agent.parse_tool_calls("<tool_call>not json</tool_call>")[1] == []
    assert remote_agent.parse_tool_calls("<tool_call>{\"name\": \"x\"}")[1] == []


def test_hold_back_partial_markers_and_stops():
    assert remote_agent.hold_back("hello", ["<tool_call>", "STOP"]) == ("hello", "")
    assert remote_agent.hold_back("hello<tool_ca", ["<tool_call>"]) == ("hello", "<tool_ca")
    assert remote_agent.hold_back("ab STO", ["STOP"]) == ("ab ", "STO")


def test_stream_filter_preserves_text_after_tool_block():
    parser = remote_agent.StreamFilter([])
    out = []
    for piece in ["Before <tool_call>{\"name\": \"x\"}</tool_call> after", " done"]:
        out.extend(parser.feed(piece))
    out.extend(parser.flush())
    assert "".join(out) == "Before  after done"
    assert [c["function"]["name"] for c in parser.calls] == ["x"]


def test_stream_filter_stops_at_stop_sequence_and_holds_partials():
    parser = remote_agent.StreamFilter(["STOP"])
    assert parser.feed("hello ST") == ["hello "]
    assert parser.feed("OP trailing") == []
    assert parser.stop_hit == "STOP"
    assert parser.flush() == []


def test_stream_filter_parses_fenced_json_tool_call_across_chunks():
    parser = remote_agent.StreamFilter([], ["bash"])
    out = []
    for piece in ["Run it ```json\n{\"name\": \"bash\", \"argum", "ents\": {\"command\": \"echo hi\"}}\n```", " done"]:
        out.extend(parser.feed(piece))
    out.extend(parser.flush())
    assert "".join(out) == "Run it  done"
    assert len(parser.calls) == 1
    assert parser.calls[0]["function"]["name"] == "bash"
    assert json.loads(parser.calls[0]["function"]["arguments"]) == {"command": "echo hi"}


def test_stream_filter_parses_claude_style_function_key():
    parser = remote_agent.StreamFilter([], ["Bash"])
    parser.feed('```json\n{"function": "Bash", "arguments": {"command": "echo x"}}\n```')
    parser.flush()
    assert [c["function"]["name"] for c in parser.calls] == ["Bash"]


def test_stream_filter_leaves_unknown_fenced_json_as_text():
    parser = remote_agent.StreamFilter([], ["bash"])
    out = parser.feed('```json\n{"name": "other", "arguments": {}}\n```')
    out.extend(parser.flush())
    assert "".join(out) == '```json\n{"name": "other", "arguments": {}}\n```'
    assert parser.calls == []


def test_stream_filter_without_tools_passes_fences_through():
    parser = remote_agent.StreamFilter([])
    out = parser.feed('```json\n{"name": "bash", "arguments": {}}\n```')
    out.extend(parser.flush())
    assert parser.calls == []
    assert "bash" in "".join(out)


def test_stream_filter_flush_parses_unclosed_fence():
    parser = remote_agent.StreamFilter([], ["bash"])
    parser.feed('```json\n{"name": "bash", "arguments": {"command": "echo y"}}')
    assert parser.flush() == []
    assert len(parser.calls) == 1


def test_stream_filter_stop_inside_tool_block():
    parser = remote_agent.StreamFilter(["STOP"])
    parser.feed("<tool_call>{\"name\": \"x\"} STOP")
    assert parser.stop_hit == "STOP"
    assert parser.calls == []


def chat_request(**kwargs):
    payload = {"messages": [{"role": "user", "content": "hi"}]}
    payload.update(kwargs)
    return remote_agent.ChatRequest(**payload)


TOOLS = [
    {"type": "function", "function": {"name": "alpha"}},
    {"type": "function", "function": {"name": "beta"}},
]


def test_tool_policy_none_disables_tools():
    tools, mode, named = remote_agent.tool_policy(chat_request(tools=TOOLS, tool_choice="none"))
    assert tools == [] and mode == "none" and named is None


def test_tool_policy_named_selects_one_tool():
    choice = {"type": "function", "function": {"name": "beta"}}
    tools, mode, named = remote_agent.tool_policy(chat_request(tools=TOOLS, tool_choice=choice))
    assert [t["function"]["name"] for t in tools] == ["beta"]
    assert mode == "named" and named == "beta"


def test_tool_policy_required_and_unknown_rejected():
    tools, mode, _ = remote_agent.tool_policy(chat_request(tools=TOOLS, tool_choice="required"))
    assert len(tools) == 2 and mode == "required"
    import pytest

    with pytest.raises(ValueError):
        remote_agent.tool_policy(chat_request(tools=TOOLS, tool_choice="sometimes"))
    with pytest.raises(ValueError):
        remote_agent.tool_policy(
            chat_request(tools=TOOLS, tool_choice={"type": "function", "function": {"name": "nope"}})
        )


def test_apply_tool_policy_filters_named_calls():
    calls = [
        {"function": {"name": "alpha"}},
        {"function": {"name": "beta"}},
    ]
    assert remote_agent.apply_tool_policy(calls, "none", None) == []
    assert remote_agent.apply_tool_policy(calls, "named", "beta") == [calls[1]]
    assert remote_agent.apply_tool_policy(calls, "required", None) == calls


def test_output_budget_reads_max_completion_tokens():
    assert remote_agent.output_token_budget(chat_request(max_completion_tokens=77)) == 77
    assert remote_agent.output_token_budget(chat_request(max_tokens=9)) == 9
    assert remote_agent.output_token_budget(chat_request()) == 512
    assert remote_agent.output_token_budget(chat_request(max_tokens=99999)) == 2048


def test_template_messages_decode_string_arguments():
    req = remote_agent.ChatRequest(
        messages=[
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "x", "arguments": '{"a": 1}'}}
                ],
            }
        ]
    )
    prepared = remote_agent.template_messages(req)
    assert prepared[0]["tool_calls"][0]["function"]["arguments"] == {"a": 1}
    assert req.messages[0].tool_calls[0]["function"]["arguments"] == '{"a": 1}'


def test_ensure_text_only_rejects_images():
    import pytest

    with pytest.raises(ValueError, match="text only"):
        remote_agent.ensure_text_only([{"type": "image_url", "image_url": {"url": "x"}}])


def fake_generation(request, out, cancel):
    out.put(("delta", "hello"))
    out.put(
        (
            "done",
            {
                "prompt_tokens": 3,
                "completion_tokens": 1,
                "tool_calls": 0,
                "finish_reason": "length",
                "stop_sequence": None,
            },
        )
    )


def test_remote_streaming_endpoint(monkeypatch):
    monkeypatch.setattr(remote_agent, "_run_generation", fake_generation)
    with TestClient(remote_agent.app) as client:
        with client.stream(
            "POST",
            "/v1/chat/completions",
            headers=HEADERS,
            json={
                "model": remote_agent.MODEL,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            },
        ) as response:
            body = "".join(response.iter_text())
    assert '"content": "hello"' in body
    assert '"finish_reason": "length"' in body
    assert "data: [DONE]" in body


def test_remote_non_streaming_endpoint(monkeypatch):
    monkeypatch.setattr(remote_agent, "_run_generation", fake_generation)
    with TestClient(remote_agent.app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers=HEADERS,
            json={
                "model": remote_agent.MODEL,
                "messages": [{"role": "user", "content": "hi"}],
                "max_completion_tokens": 5,
            },
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["choices"][0]["message"]["content"] == "hello"
    assert payload["choices"][0]["finish_reason"] == "length"


def test_remote_endpoint_rejects_image_and_bad_tool_choice(monkeypatch):
    monkeypatch.setattr(remote_agent, "_run_generation", fake_generation)
    with TestClient(remote_agent.app) as client:
        image = client.post(
            "/v1/chat/completions",
            headers=HEADERS,
            json={
                "messages": [
                    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}
                ]
            },
        )
        assert image.status_code == 400
        bad_choice = client.post(
            "/v1/chat/completions",
            headers=HEADERS,
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "tools": TOOLS,
                "tool_choice": "sometimes",
            },
        )
        assert bad_choice.status_code == 400


def test_check_context_budget_boundaries():
    import pytest

    remote_agent.check_context_budget(8191, 1, 8192)
    remote_agent.check_context_budget(100, 8092, 8192)
    with pytest.raises(ValueError, match="not truncated"):
        remote_agent.check_context_budget(8192, 1, 8192)
    with pytest.raises(ValueError, match="context budget"):
        remote_agent.check_context_budget(100, 8093, 8192)


def test_collect_completion_cancels_on_disconnect():
    import asyncio
    import queue
    import threading

    class FakeRequest:
        async def is_disconnected(self):
            return True

    events = queue.Queue()
    cancel = threading.Event()

    async def scenario():
        return await remote_agent.collect_completion(FakeRequest(), events, cancel)

    import pytest
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as raised:
        asyncio.run(scenario())
    assert raised.value.status_code == 499
    assert cancel.is_set()


def make_snapshot(root, repo, revision="abc123", weight_bytes=10):
    from pathlib import Path

    model_dir = root / remote_agent.repo_cache_dirname(repo)
    snapshot = model_dir / "snapshots" / revision
    snapshot.mkdir(parents=True, exist_ok=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    (snapshot / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (snapshot / "model.safetensors").write_bytes(b"x" * weight_bytes)
    return snapshot


def test_cache_usage_counts_only_model_dirs_and_reports_free_disk(tmp_path):
    make_snapshot(tmp_path, "org/active", weight_bytes=100)
    stray = tmp_path / "unrelated"
    stray.mkdir()
    (stray / "keep.txt").write_text("keep", encoding="utf-8")
    usage = remote_agent.cache_usage(tmp_path)
    assert usage["cache_bytes"] == 100 + len("{}") * 2 + len("keep")
    assert [m["repo"] for m in usage["models"]] == ["org/active"]
    assert usage["disk_free_bytes"] is not None


def test_verify_snapshot_rejects_incomplete_and_accepts_complete(tmp_path):
    snapshot = make_snapshot(tmp_path, "org/active")
    assert remote_agent.verify_snapshot(snapshot, tmp_path) == []
    (snapshot / "config.json").unlink()
    assert "config.json is missing" in remote_agent.verify_snapshot(snapshot, tmp_path)
    make_snapshot(tmp_path, "org/active")
    blobs = tmp_path / remote_agent.repo_cache_dirname("org/active") / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    (blobs / "otherrev.incomplete").write_text("partial", encoding="utf-8")
    assert not any("incomplete" in p for p in remote_agent.verify_snapshot(snapshot, tmp_path))
    blob = blobs / "abc123blob"
    blob.write_bytes(b"weights")
    weight = snapshot / "model.safetensors"
    weight.unlink()
    weight.symlink_to(blob)
    (blobs / "abc123blob.incomplete").write_text("partial", encoding="utf-8")
    assert any("incomplete" in p for p in remote_agent.verify_snapshot(snapshot, tmp_path))


def test_verify_snapshot_rejects_missing_index_shard(tmp_path):
    import json as json_module

    snapshot = make_snapshot(tmp_path, "org/active")
    (snapshot / "model.safetensors.index.json").write_text(
        json_module.dumps(
            {"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}
        ),
        encoding="utf-8",
    )
    problems = remote_agent.verify_snapshot(snapshot, tmp_path)
    assert any("model-00002-of-00002.safetensors" in p for p in problems)
    (snapshot / "model-00001-of-00002.safetensors").write_bytes(b"x")
    (snapshot / "model-00002-of-00002.safetensors").write_bytes(b"x")
    assert not any("shard" in p for p in remote_agent.verify_snapshot(snapshot, tmp_path))


def test_cache_usage_measures_disk_for_nonexistent_nested_root(tmp_path):
    usage = remote_agent.cache_usage(tmp_path / "a" / "b" / "c")
    assert usage["disk_free_bytes"] is not None
    assert usage["cache_bytes"] == 0


def test_check_disk_budget_names_measured_and_required(monkeypatch):
    import pytest

    monkeypatch.setattr(remote_agent, "DISK_RESERVE_BYTES", 100)
    with pytest.raises(ValueError, match="insufficient disk: 50 bytes free"):
        remote_agent.check_disk_budget(
            free_bytes=50, artifact_bytes=1000, cache_bytes=0,
            cache_max_bytes=10_000, reserve_bytes=100,
        )
    with pytest.raises(ValueError, match="cache budget exceeded"):
        remote_agent.check_disk_budget(
            free_bytes=10_000, artifact_bytes=1000, cache_bytes=9_500,
            cache_max_bytes=10_000, reserve_bytes=100,
        )
    with pytest.raises(ValueError, match="could not be measured"):
        remote_agent.check_disk_budget(
            free_bytes=None, artifact_bytes=1000, cache_bytes=0,
            cache_max_bytes=10_000, reserve_bytes=100,
        )
    remote_agent.check_disk_budget(
        free_bytes=150, artifact_bytes=1000, cache_bytes=9_500,
        cache_max_bytes=10_000, reserve_bytes=100, already_cached=True,
    )


def test_prune_cache_deletes_oldest_inactive_only_and_never_active(tmp_path):
    import os
    import time

    active = make_snapshot(tmp_path, "org/active", weight_bytes=50)
    old = make_snapshot(tmp_path, "org/old", weight_bytes=40)
    new = make_snapshot(tmp_path, "org/newer", weight_bytes=30)
    stray = tmp_path / "unrelated"
    stray.mkdir()
    (stray / "keep.txt").write_text("keep", encoding="utf-8")
    for path, stamp in ((old.parent.parent, time.time() - 100), (new.parent.parent, time.time() - 10)):
        os.utime(path, (stamp, stamp))
    remote_agent.mark_cache_owned(tmp_path)
    result = remote_agent.prune_cache(tmp_path, active_repo="org/active", max_bytes=95)
    assert result["deleted"] == ["org/old"]
    assert result["freed_bytes"] > 0
    assert active.exists()
    assert new.exists()
    assert not old.exists()
    assert (stray / "keep.txt").exists()
    assert result["cache_bytes"] <= 95


def test_ensure_snapshot_reuses_complete_cache_without_download(tmp_path):
    snapshot = make_snapshot(tmp_path, "org/active", revision="rev1")
    calls = []

    def fake_download(repo, revision):
        calls.append((repo, revision))
        return snapshot

    found, hit = remote_agent.ensure_snapshot(
        "org/active", "rev1", 30, root=tmp_path, download=fake_download
    )
    assert found == snapshot
    assert hit is True
    assert calls == []


def test_ensure_snapshot_retries_after_incomplete_snapshot(tmp_path):
    calls = []

    def flaky_download(repo, revision):
        calls.append(1)
        snapshot = tmp_path / remote_agent.repo_cache_dirname(repo) / "snapshots" / revision
        snapshot.mkdir(parents=True, exist_ok=True)
        if len(calls) == 1:
            (snapshot / "config.json").write_text("{}", encoding="utf-8")
        else:
            (snapshot / "config.json").write_text("{}", encoding="utf-8")
            (snapshot / "tokenizer.json").write_text("{}", encoding="utf-8")
            (snapshot / "model.safetensors").write_bytes(b"weights")
        return snapshot

    found, hit = remote_agent.ensure_snapshot(
        "org/active", "rev1", 20, root=tmp_path, download=flaky_download, attempts=2
    )
    assert hit is False
    assert len(calls) == 2
    assert remote_agent.verify_snapshot(found, tmp_path) == []


def test_ensure_snapshot_fails_after_retries_on_corrupt_download(tmp_path):
    import pytest

    def bad_download(repo, revision):
        snapshot = tmp_path / remote_agent.repo_cache_dirname(repo) / "snapshots" / revision
        snapshot.mkdir(parents=True, exist_ok=True)
        return snapshot

    with pytest.raises(RuntimeError, match="incomplete"):
        remote_agent.ensure_snapshot(
            "org/active", "rev1", 10, root=tmp_path, download=bad_download, attempts=2
        )


def test_redact_strips_tokens_and_bearer_values():
    text = "failed token=supersecret Authorization: Bearer abc123 api_key=hunter2"
    redacted = remote_agent.redact(text)
    assert "supersecret" not in redacted
    assert "abc123" not in redacted
    assert "hunter2" not in redacted
    assert "<redacted>" in redacted
    extra = remote_agent.redact(
        "hf_AbCdEfGh12345678 FREEHOST_INFERENCE_TOKEN=topsecretvalue "
        '"password": "p4ssvalue"'
    )
    for leaked in ("hf_AbCdEfGh12345678", "topsecretvalue", "p4ssvalue"):
        assert leaked not in extra


def test_check_resource_env_rejects_insufficient_ram_and_vram(monkeypatch):
    import pytest

    class FakeCuda:
        @staticmethod
        def mem_get_info():
            return 1024, 2048

    class FakeTorch:
        cuda = FakeCuda

    monkeypatch.setenv("FREEHOST_MIN_RAM_BYTES", str(10**18))
    monkeypatch.setenv("FREEHOST_MIN_VRAM_BYTES", "4096")
    with pytest.raises(ValueError, match="RAM:"):
        remote_agent.check_resource_env(FakeTorch, "cuda")
    monkeypatch.setenv("FREEHOST_MIN_RAM_BYTES", "1")
    with pytest.raises(ValueError, match="VRAM:"):
        remote_agent.check_resource_env(FakeTorch, "cuda")
    monkeypatch.setenv("FREEHOST_MIN_VRAM_BYTES", "1")
    remote_agent.check_resource_env(FakeTorch, "cuda")


def test_quantization_validation_rejects_without_silent_fallback():
    import pytest

    validate = remote_agent.validate_quantization
    validate("fp16", cuda_available=False, compute_capability=None, has_bitsandbytes=False)
    validate("bnb-4bit", cuda_available=True, compute_capability=7.5, has_bitsandbytes=True)
    validate("bnb-8bit", cuda_available=True, compute_capability=6.0, has_bitsandbytes=True)
    with pytest.raises(ValueError, match="requires bitsandbytes"):
        validate("bnb-4bit", cuda_available=True, compute_capability=7.5, has_bitsandbytes=False)
    with pytest.raises(ValueError, match="requires CUDA"):
        validate("bnb-8bit", cuda_available=False, compute_capability=None, has_bitsandbytes=True)
    with pytest.raises(ValueError, match="compute capability >= 7.5"):
        validate("bnb-4bit", cuda_available=True, compute_capability=6.1, has_bitsandbytes=True)
    with pytest.raises(ValueError, match="unsupported quantization"):
        validate("gguf", cuda_available=True, compute_capability=9.0, has_bitsandbytes=True)


def test_build_load_kwargs_quantized_uses_device_map_without_dtype():
    captured = {}

    class FakeConfig:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    kwargs = remote_agent.build_load_kwargs("bnb-4bit", "float16-dtype", FakeConfig)
    assert kwargs["device_map"] == "auto"
    assert "dtype" not in kwargs and "torch_dtype" not in kwargs
    assert captured["load_in_4bit"] is True
    assert captured["bnb_4bit_quant_type"] == "nf4"
    assert captured["bnb_4bit_use_double_quant"] is True

    kwargs8 = remote_agent.build_load_kwargs("bnb-8bit", "float16-dtype", FakeConfig)
    assert kwargs8["device_map"] == "auto"
    assert "dtype" not in kwargs8

    fp16 = remote_agent.build_load_kwargs("fp16", "float16-dtype")
    assert fp16 == {
        "dtype": "float16-dtype",
        "low_cpu_mem_usage": True,
        "attn_implementation": "sdpa",
    }

    fp16_cuda = remote_agent.build_load_kwargs("fp16", "float16-dtype", device="cuda")
    assert fp16_cuda["device_map"] == {"": "cuda"}
    assert fp16_cuda["attn_implementation"] == "sdpa"
    assert kwargs["attn_implementation"] == "sdpa"
    assert kwargs8["attn_implementation"] == "sdpa"


def test_common_prefix_len():
    assert remote_agent.common_prefix_len([1, 2, 3], [1, 2, 4]) == 2
    assert remote_agent.common_prefix_len([], [1]) == 0
    assert remote_agent.common_prefix_len([1, 2], [1, 2]) == 2
    assert remote_agent.common_prefix_len([1, 2], [3, 4]) == 0


class FakeTensor:
    def __init__(self, shape):
        self.shape = shape

    def __getitem__(self, key):
        shape = list(self.shape)
        shape[2] = key[2].stop
        return FakeTensor(tuple(shape))


class FakeLayer:
    def __init__(self, length):
        self.keys = FakeTensor((1, 2, length, 4))
        self.values = FakeTensor((1, 2, length, 4))


class FakeCache:
    def __init__(self, length):
        self.layers = [FakeLayer(length), FakeLayer(length)]


def test_prefix_cache_store_lookup_crops_and_isolates(monkeypatch):
    monkeypatch.setattr(remote_agent, "PREFIX_CACHE_MIN_TOKENS", 4)
    monkeypatch.setattr(remote_agent, "PREFIX_CACHE_MAX_TOKENS", 100)
    monkeypatch.setattr(remote_agent, "_PREFIX_CACHE", {"token_ids": [], "cache": None})
    ids = list(range(20))
    remote_agent.prefix_cache_store(ids, FakeCache(30))
    assert remote_agent._PREFIX_CACHE["token_ids"] == ids
    assert remote_agent._PREFIX_CACHE["cache"].layers[0].keys.shape[2] == 20

    hit_ids = list(range(18)) + [999, 1000]
    hit, cache = remote_agent.prefix_cache_lookup(hit_ids)
    assert hit == 18
    assert cache.layers[0].keys.shape[2] == 18
    cache.layers[0].keys = FakeTensor((1, 2, 1, 4))
    assert remote_agent._PREFIX_CACHE["cache"].layers[0].keys.shape[2] == 20

    assert remote_agent.prefix_cache_lookup([7, 8, 9, 10, 11]) == (0, None)
    assert remote_agent.prefix_cache_lookup([1, 2, 3]) == (0, None)


def test_prefix_cache_rejects_oversized_and_disabled(monkeypatch):
    monkeypatch.setattr(remote_agent, "PREFIX_CACHE_MIN_TOKENS", 4)
    monkeypatch.setattr(remote_agent, "PREFIX_CACHE_MAX_TOKENS", 10)
    monkeypatch.setattr(remote_agent, "_PREFIX_CACHE", {"token_ids": [], "cache": None})
    remote_agent.prefix_cache_store(list(range(50)), FakeCache(50))
    assert remote_agent._PREFIX_CACHE["cache"] is None
    remote_agent.prefix_cache_store(list(range(8)), FakeCache(8))
    assert remote_agent._PREFIX_CACHE["cache"] is not None
    monkeypatch.setattr(remote_agent, "PREFIX_CACHE_ENABLED", False)
    assert remote_agent.prefix_cache_lookup(list(range(8))) == (0, None)


def test_validate_transformers_version_floor():
    import pytest

    remote_agent.validate_transformers_version("4.45.0")
    remote_agent.validate_transformers_version("4.57.6")
    remote_agent.validate_transformers_version("5.27.1")
    with pytest.raises(ValueError, match="not supported"):
        remote_agent.validate_transformers_version("4.44.2")
    with pytest.raises(ValueError, match="not supported"):
        remote_agent.validate_transformers_version("3.9.0")


def test_build_generate_options_prompt_lookup_gating():
    greedy = remote_agent.build_generate_options(0, None, 5)
    assert greedy["do_sample"] is False
    assert greedy["prompt_lookup_num_tokens"] == 5
    sampled = remote_agent.build_generate_options(0.7, 0.9, 5)
    assert sampled["do_sample"] is True
    assert sampled["top_p"] == 0.9
    off = remote_agent.build_generate_options(None, None, 0)
    assert "prompt_lookup_num_tokens" not in off
    assert off["do_sample"] is True


def test_crop_cache_uses_tokens_to_remove_semantics():
    class NewCropCache(FakeCache):
        def __init__(self, length):
            super().__init__(length)
            self.calls = []

        def crop(self, tokens_to_remove):
            self.calls.append(tokens_to_remove)

        def get_seq_length(self):
            return 9

    cache = NewCropCache(9)
    remote_agent.crop_cache(cache, 3)
    assert cache.calls == [-6]

    class OldCropCache(FakeCache):
        def __init__(self, length):
            super().__init__(length)
            self.calls = []

        def crop(self, max_length):
            self.calls.append(max_length)

        def get_seq_length(self):
            return 9

    cache = OldCropCache(9)
    remote_agent.crop_cache(cache, 3)
    assert cache.calls == [3]


def test_crop_cache_legacy_tuple():
    legacy = ((FakeTensor((1, 2, 9, 4)), FakeTensor((1, 2, 9, 4))),)
    cropped = remote_agent.crop_cache(legacy, 3)
    assert cropped[0][0].shape[2] == 3
    assert cropped[0][1].shape[2] == 3


def test_total_ram_bytes_measurable():
    total = remote_agent.total_ram_bytes()
    assert isinstance(total, int) and total > 0


def test_fair_generation_lock_fifo_and_cancel():
    import threading
    import time

    lock = remote_agent.FairGenerationLock()
    order = []
    hold = threading.Event()

    def worker(name, cancel=None, gate=False):
        if lock.acquire(cancel):
            order.append(name)
            if gate:
                hold.wait(timeout=5)
            lock.release()
            return True
        return False

    first = threading.Thread(target=worker, args=("first", None, True))
    first.start()
    time.sleep(0.2)
    results = {}

    def queued(name):
        results[name] = worker(name)

    threads = [threading.Thread(target=queued, args=(f"q{i}",)) for i in range(3)]
    for thread in threads:
        thread.start()
        time.sleep(0.05)
    cancelled = threading.Event()
    cancel_result = {}

    def cancellable():
        cancel_result["ok"] = worker("cancelled", cancelled)

    cancel_thread = threading.Thread(target=cancellable)
    cancel_thread.start()
    time.sleep(0.2)
    cancelled.set()
    cancel_thread.join(timeout=5)
    assert not cancel_thread.is_alive()
    assert cancel_result["ok"] is False
    hold.set()
    first.join(timeout=5)
    for thread in threads:
        thread.join(timeout=5)
    assert order == ["first", "q0", "q1", "q2"]


def test_prefix_cache_store_rejects_short_cache(monkeypatch):
    class ShortCache(FakeCache):
        def get_seq_length(self):
            return 3

    monkeypatch.setattr(remote_agent, "PREFIX_CACHE_MIN_TOKENS", 4)
    monkeypatch.setattr(remote_agent, "PREFIX_CACHE_MAX_TOKENS", 100)
    monkeypatch.setattr(remote_agent, "_PREFIX_CACHE", {"token_ids": [], "cache": None})
    remote_agent.prefix_cache_store(list(range(20)), ShortCache(3))
    assert remote_agent._PREFIX_CACHE["cache"] is None


def test_cache_accounting_follows_blob_chains_to_shared_cas(tmp_path):
    cas = tmp_path / "blobs" / "aa" / "casfile"
    cas.parent.mkdir(parents=True)
    cas.write_bytes(b"x" * 1000)
    snapshot = make_snapshot(tmp_path, "org/active", weight_bytes=10)
    blob_link = (
        tmp_path
        / remote_agent.repo_cache_dirname("org/active")
        / "blobs"
        / "blobhash"
    )
    blob_link.parent.mkdir(parents=True, exist_ok=True)
    blob_link.symlink_to(cas)
    weight = snapshot / "model.safetensors"
    weight.unlink()
    weight.symlink_to(blob_link)
    remote_agent.mark_cache_owned(tmp_path)
    usage = remote_agent.cache_usage(tmp_path)
    assert usage["cache_bytes"] >= 1000
    assert usage["models"][0]["bytes"] >= 1000
    result = remote_agent.prune_cache(tmp_path, active_repo="org/other", max_bytes=0)
    assert result["deleted"] == ["org/active"]
    assert not cas.exists()
    assert result["freed_bytes"] >= 1000


def test_prune_refuses_unverified_cache_root(tmp_path):
    make_snapshot(tmp_path, "org/other", weight_bytes=10)
    result = remote_agent.prune_cache(tmp_path, active_repo="org/active", max_bytes=0)
    assert result["deleted"] == []
    assert "refusing to prune" in result["error"]
    assert (tmp_path / remote_agent.repo_cache_dirname("org/other")).exists()


def test_ensure_snapshot_rejects_oversized_artifact_before_pruning(monkeypatch, tmp_path):
    import pytest

    other = make_snapshot(tmp_path, "org/other", weight_bytes=10)
    monkeypatch.setattr(remote_agent, "cache_root", lambda: tmp_path)
    monkeypatch.setattr(remote_agent, "CACHE_MAX_BYTES", 100)
    calls = []
    with pytest.raises(ValueError, match="cache budget exceeded"):
        remote_agent.ensure_snapshot(
            "org/active", "rev1", 200, root=tmp_path,
            download=lambda repo, revision: calls.append(1),
        )
    assert calls == []
    assert other.exists()


def _link_weight_to_cas(tmp_path, repo, cas):
    snapshot = make_snapshot(tmp_path, repo, weight_bytes=10)
    weight = snapshot / "model.safetensors"
    weight.unlink()
    weight.symlink_to(cas)
    return snapshot


def test_prune_remeasures_after_shared_cas_and_keeps_referenced_cas(tmp_path):
    import os
    import time

    cas = tmp_path / "blobs" / "aa" / "casfile"
    cas.parent.mkdir(parents=True)
    cas.write_bytes(b"x" * 1000)
    active = _link_weight_to_cas(tmp_path, "org/active", cas)
    old = _link_weight_to_cas(tmp_path, "org/old", cas)
    make_snapshot(tmp_path, "org/newer", weight_bytes=500)
    for repo, stamp in (("org/old", time.time() - 100), ("org/newer", time.time() - 10)):
        path = tmp_path / remote_agent.repo_cache_dirname(repo)
        os.utime(path, (stamp, stamp))
    remote_agent.mark_cache_owned(tmp_path)
    result = remote_agent.prune_cache(tmp_path, active_repo="org/active", max_bytes=1100)
    assert result["deleted"] == ["org/old", "org/newer"]
    assert cas.exists()
    assert active.exists()
    assert not old.exists()


def test_prune_keeps_cas_referenced_by_nested_snapshot_file(tmp_path):
    cas = tmp_path / "blobs" / "bb" / "casfile"
    cas.parent.mkdir(parents=True)
    cas.write_bytes(b"y" * 777)
    active = make_snapshot(tmp_path, "org/active", weight_bytes=10)
    assets = active / "assets"
    assets.mkdir()
    (assets / "tokenizer.bin").symlink_to(cas)
    make_snapshot(tmp_path, "org/other", weight_bytes=10)
    remote_agent.mark_cache_owned(tmp_path)
    result = remote_agent.prune_cache(tmp_path, active_repo="org/active", max_bytes=0)
    assert result["deleted"] == ["org/other"]
    assert cas.exists()


def test_ensure_snapshot_counts_only_missing_bytes_when_resuming(monkeypatch, tmp_path):
    repo_dir = tmp_path / remote_agent.repo_cache_dirname("org/active")
    blobs = repo_dir / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "partialblob").write_bytes(b"x" * 90)
    monkeypatch.setattr(remote_agent, "cache_root", lambda: tmp_path)
    monkeypatch.setattr(remote_agent, "CACHE_MAX_BYTES", 150)
    real_usage = remote_agent.cache_usage

    def fake_usage(root=None):
        usage = real_usage(root)
        usage["disk_free_bytes"] = 10**12
        return usage

    monkeypatch.setattr(remote_agent, "cache_usage", fake_usage)

    def fake_download(repo, revision):
        return make_snapshot(tmp_path, repo, revision=revision, weight_bytes=100)

    found, hit = remote_agent.ensure_snapshot(
        "org/active", "rev1", 100, root=tmp_path, download=fake_download
    )
    assert hit is False
    assert found.exists()


def test_cache_endpoints_require_token_and_prune_protects_active(monkeypatch, tmp_path):
    make_snapshot(tmp_path, remote_agent.MODEL, weight_bytes=10)
    other = make_snapshot(tmp_path, "org/other", weight_bytes=10)
    remote_agent.mark_cache_owned(tmp_path)
    monkeypatch.setattr(remote_agent, "cache_root", lambda: tmp_path)
    with TestClient(remote_agent.app) as client:
        assert client.get("/cache").status_code == 401
        status = client.get("/cache", headers=HEADERS)
        pruned = client.post("/cache/prune", headers=HEADERS, json={"max_bytes": 0})
    assert status.status_code == 200
    assert status.json()["active_repo"] == remote_agent.MODEL
    assert pruned.status_code == 200
    assert pruned.json()["deleted"] == ["org/other"]
    assert other.exists() is False
