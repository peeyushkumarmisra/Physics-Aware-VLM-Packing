"""
gemini_client.py
What:  Sends one prompt and one picture to the Gemini API and returns its JSON answer.
Core:  build_body, answer_text
Shell: load_gemini_params, read_api_key, GeminiClient.__call__
API:   Interactions API, https://aistudio.google.com/api-reference/interactions-api
"""

import base64
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import yaml

from packing.planners.base import PlannerError
from packing.schema import _block

ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/interactions"
API_REVISION = "2026-05-20"
KEY_NAME = "GEMINI_API_KEY"
PICTURE_NOTE = (
    "\nThe picture shows the items on the staging table. x grows to the right, y away from you.\n"
)
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "order": {"type": "array", "items": {"type": "string"}},
        "rationale": {"type": "string"},
    },
    "required": ["order", "rationale"],
}


@dataclass(frozen=True)
class GeminiParams:
    """tunable.gemini of params.yaml."""

    model: str
    timeout_s: float

    def __post_init__(self) -> None:
        """
        Purpose:    Finds a bad gemini block before any API call.
        Input:      None; reads the fields.
        Output:     None.
        Complexity: O(1) time, O(1) memory.
        Hazards:    ValueError if model is empty or timeout_s is not positive.
        """
        # CONTRACT
        if not self.model or self.timeout_s <= 0:
            raise ValueError("gemini needs a model name and a positive timeout_s")


def load_gemini_params(path: str | Path) -> GeminiParams:
    """
    Purpose:    Keeps the model name in params.yaml, because Google renames models often.
    Input:      path to params.yaml.
    Output:     GeminiParams, validated.
    Complexity: O(file size) time and memory.
    Hazards:    KeyError or TypeError on missing or unknown keys, ValueError on bad values.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return GeminiParams(**_block(raw["tunable"]["gemini"]))


def read_api_key(env_file: Path) -> str:
    """
    Purpose:    Finds the private key without it ever being in the code, the repo or a command.
    Input:      env_file, the Git-ignored .env. The environment variable wins over the file.
    Output:     The key.
    Complexity: O(file size) time and memory.
    Hazards:    PlannerError if there is no usable key. Never print or log the result; the
                error messages here leave it out on purpose.
    """
    key = os.environ.get(KEY_NAME, "")
    if not key and env_file.exists():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == KEY_NAME:
                key = value
    key = key.strip().strip("\"'")
    # CONTRACT
    if not key:
        raise PlannerError(f"no {KEY_NAME}: paste it after '{KEY_NAME}=' in {env_file}")
    if not (key.isascii() and key.isprintable()) or " " in key:
        raise PlannerError(f"{KEY_NAME} holds spaces or odd characters, copy it again")
    return key


def build_body(prompt: str, image_png: bytes | None, model: str) -> dict:
    """
    Purpose:    The request that makes Gemini look at the picture and answer in our format.
    Input:      prompt text. image_png of the staging area or None. model id.
    Output:     dict ready for json.dumps.
    Complexity: O(image size) time and memory.
    Hazards:    PICTURE_NOTE describes the camera of benchmark/staging_image.py; change both.
                store is false, so Google keeps no copy for later retrieval. On the free tier
                Google may still use the content to improve its products.
    """
    parts = [{"type": "text", "text": prompt}]
    if image_png is not None:
        parts[0]["text"] += PICTURE_NOTE
        data = base64.b64encode(image_png).decode("ascii")
        parts.append({"type": "image", "data": data, "mime_type": "image/png"})
    return {
        "model": model,
        "input": parts,
        "response_format": {
            "type": "text",
            "mime_type": "application/json",
            "schema": ANSWER_SCHEMA,
        },
        "store": False,
    }


def answer_text(reply: Mapping) -> str:
    """
    Purpose:    Picks the final answer out of a reply that also holds thinking steps.
    Input:      reply, the decoded Interaction resource.
    Output:     Text of all model_output steps, joined.
    Complexity: O(reply size) time and memory.
    Hazards:    PlannerError if the reply is unfinished, malformed or has no text.
    """
    try:
        # CONTRACT
        if reply["status"] != "completed":
            raise PlannerError(f"gemini: reply is {reply['status']}, not completed")
        text = "".join(
            part["text"]
            for step in reply["steps"]
            if step["type"] == "model_output"
            for part in step["content"]
            if part["type"] == "text"
        )
    except (KeyError, TypeError) as error:
        raise PlannerError(f"gemini: reply has an unknown shape: {error!r}") from error
    # NEGATIVE SPACE
    if not text:
        raise PlannerError("gemini: reply holds no text")
    return text


@dataclass(frozen=True)
class GeminiClient:
    """The client that GeminiPlanner calls on a cache miss."""

    params: GeminiParams
    api_key: str = field(repr=False)

    def __call__(self, prompt: str, image_png: bytes | None) -> str:
        """
        Purpose:    The only place in the project that talks to the internet.
        Input:      prompt text. image_png of the staging area or None.
        Output:     The answer as JSON text; parse_plan() checks it.
        Complexity: One HTTPS call, O(image size) memory.
        Hazards:    PlannerError on every network or API error. Status 429 means the rate limit
                    is reached: wait and run again, recorded plans are kept.
        """
        request = Request(
            ENDPOINT,
            data=json.dumps(build_body(prompt, image_png, self.params.model)).encode(),
            headers={
                "x-goog-api-key": self.api_key,
                "Content-Type": "application/json",
                "Api-Revision": API_REVISION,
            },
        )
        try:
            with urlopen(request, timeout=self.params.timeout_s) as response:
                reply = json.load(response)
        except HTTPError as error:
            detail = error.read().decode(errors="replace")
            raise PlannerError(f"gemini: HTTP {error.code}: {detail}") from error
        except (URLError, TimeoutError, ValueError) as error:
            raise PlannerError(f"gemini: no usable reply: {error}") from error
        return answer_text(reply)
