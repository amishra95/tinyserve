import json

import pytest
from conftest import build
from fastapi.testclient import TestClient

from tinyserve.engine import Engine
from tinyserve.router import Router
from tinyserve.server import create_app
from tinyserve.tokenizer import BPETokenizer


@pytest.fixture
def client():
    engines = [Engine(build(s, vocab_size=256), 64, 8) for s in (0, 1)]
    with TestClient(create_app(Router(*engines, threshold=0.0), BPETokenizer())) as c:
        yield c


def test_completion_and_streaming_agree(client):
    body = {"prompt": "hello", "max_tokens": 12, "temperature": 1, "seed": 3, "model": "large"}
    r = client.post("/v1/completions", json=body)
    assert r.status_code == 200, r.text
    assert r.json()["model"] == "large"
    assert r.json()["usage"]["completion_tokens"] == 12

    lines = client.post("/v1/completions", json={**body, "stream": True}).text.split("\n\n")
    assert lines[-2] == "data: [DONE]"
    text = "".join(json.loads(x[6:])["text"] for x in lines[:-2])
    assert text == r.json()["text"]


def test_bad_requests(client):
    assert client.post("/v1/completions", json={"prompt": ""}).status_code == 422
    too_long = {"prompt": "x" * 500}
    assert client.post("/v1/completions", json=too_long).status_code == 400
    assert client.post("/v1/completions", json={"prompt": "x", "model": "gpt"}).status_code == 400


def test_stats_show_everything_freed(client):
    client.post("/v1/completions", json={"prompt": "hi", "max_tokens": 4})
    stats = client.get("/stats").json()
    assert client.get("/health").json() == {"ok": True}
    assert all(s["kv"]["active"] == 0 and s["running"] == 0 for s in stats.values())
