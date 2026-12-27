"""
test_gemini_client.py
What:  Checks key loading, the request body and the reply parser. Never uses the network.
"""

import base64
import io
import json
from pathlib import Path
from urllib.error import HTTPError

import pytest

from packing.planners import gemini_client
from packing.planners.base import PlannerError
from packing.planners.gemini_client import (
    KEY_NAME,
    GeminiClient,
    GeminiParams,
    answer_text,
    build_body,
    load_gemini_params,
    read_api_key,
)

FAKE_KEY = "fake-key-for-tests"
PARAMS = GeminiParams("test-model", 1.0)
REPLY = {
    "status": "completed",
    "steps": [
        {"type": "thought", "summary": [{"type": "text", "text": "ignore me"}]},
        {"type": "model_output", "content": [{"type": "text", "text": '{"order": []}'}]},
    ],
}


@pytest.fixture(autouse=True)
def no_real_key(monkeypatch):
    monkeypatch.delenv(KEY_NAME, raising=False)


def test_params_load():
    assert load_gemini_params(Path(__file__).parents[1] / "params.yaml").model


@pytest.mark.parametrize("line", [f"{KEY_NAME}={FAKE_KEY}", f'{KEY_NAME} = "{FAKE_KEY}"'])
def test_key_from_file(tmp_path, line):
    env_file = tmp_path / ".env"
    env_file.write_text(f"# a comment\n{line}\n", encoding="utf-8")
    assert read_api_key(env_file) == FAKE_KEY


def test_environment_wins_over_file(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(f"{KEY_NAME}=other\n", encoding="utf-8")
    monkeypatch.setenv(KEY_NAME, FAKE_KEY)
    assert read_api_key(env_file) == FAKE_KEY


def test_missing_or_broken_key_is_refused_without_showing_it(tmp_path):
    env_file = tmp_path / ".env"
    with pytest.raises(PlannerError, match="paste it"):
        read_api_key(env_file)
    env_file.write_text(f"{KEY_NAME}=two words\n", encoding="utf-8")
    with pytest.raises(PlannerError) as caught:
        read_api_key(env_file)
    assert "two words" not in str(caught.value)
    assert FAKE_KEY not in repr(GeminiClient(PARAMS, FAKE_KEY))


def test_body_carries_the_picture_and_the_schema():
    body = json.loads(json.dumps(build_body("pack", b"png", "test-model")))
    text, image = body["input"]
    assert text["text"].startswith("pack")
    assert base64.b64decode(image["data"]) == b"png"
    assert body["response_format"]["schema"]["required"] == ["order", "rationale"]
    assert body["store"] is False
    assert len(build_body("pack", None, "test-model")["input"]) == 1


def test_answer_skips_thoughts():
    assert answer_text(REPLY) == '{"order": []}'


@pytest.mark.parametrize(
    "reply", [{}, {"status": "failed"}, {"status": "completed", "steps": []}, REPLY | {"steps": 1}]
)
def test_unusable_replies_are_refused(reply):
    with pytest.raises(PlannerError):
        answer_text(reply)


def test_client_sends_the_key_only_in_the_header(monkeypatch):
    sent = []

    def fake_urlopen(request, timeout):
        sent.append(request)
        return io.BytesIO(json.dumps(REPLY).encode())

    monkeypatch.setattr(gemini_client, "urlopen", fake_urlopen)
    assert GeminiClient(PARAMS, FAKE_KEY)("pack", None) == '{"order": []}'
    assert sent[0].get_header("X-goog-api-key") == FAKE_KEY
    assert FAKE_KEY not in sent[0].full_url
    assert FAKE_KEY.encode() not in sent[0].data


def test_http_error_becomes_planner_error(monkeypatch):
    def fake_urlopen(request, timeout):
        raise HTTPError(request.full_url, 429, "Too Many", {}, io.BytesIO(b"RESOURCE_EXHAUSTED"))

    monkeypatch.setattr(gemini_client, "urlopen", fake_urlopen)
    with pytest.raises(PlannerError, match="429.*RESOURCE_EXHAUSTED"):
        GeminiClient(PARAMS, FAKE_KEY)("pack", None)
