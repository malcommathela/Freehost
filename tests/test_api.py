from fastapi.testclient import TestClient
from freehost.api import create_app

client = TestClient(create_app())


def test_health_and_models():
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/v1/models").json()["data"][0]["id"] == "freehost-mock"


def test_non_streaming_completion():
    response = client.post("/v1/chat/completions", json={
        "model": "freehost-mock",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": False,
    })
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["role"] == "assistant"


def test_streaming_completion():
    response = client.post("/v1/chat/completions", json={
        "model": "freehost-mock",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": True,
    })
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "data: [DONE]" in response.text
    assert "chat.completion.chunk" in response.text


def test_unknown_model_is_rejected():
    response = client.post("/v1/chat/completions", json={
        "model": "unknown",
        "messages": [{"role": "user", "content": "hello"}],
    })
    assert response.status_code == 404
