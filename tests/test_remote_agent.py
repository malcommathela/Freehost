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
