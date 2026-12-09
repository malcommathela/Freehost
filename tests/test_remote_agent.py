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
