import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "measure_stream.py"
SPEC = importlib.util.spec_from_file_location("measure_stream", SCRIPT)
measure_stream = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(measure_stream)


def test_error_event_raises():
    lines = ['data: {"error": {"message": "model exploded"}}', "data: [DONE]"]
    with pytest.raises(measure_stream.StreamError, match="model exploded"):
        measure_stream.consume(lines)


def test_normal_stream_parses():
    lines = [
        'data: {"choices": [{"delta": {"content": "hi"}, "finish_reason": null}]}',
        'data: {"choices": [{"delta": {}, "finish_reason": "stop"}], "freehost": {"x": 1}}',
        "data: [DONE]",
    ]
    chunks, pieces, finish, metrics = measure_stream.consume(lines)
    assert pieces == ["hi"]
    assert finish == "stop"
    assert metrics == {"x": 1}
    assert len(chunks) == 1
