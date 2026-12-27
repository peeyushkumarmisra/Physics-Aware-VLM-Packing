"""
gemini.py
What:  Planner that asks Gemini for the packing order and keeps every answer as a JSON file.
Core:  key_fields, cache_key, build_prompt, parse_plan
Shell: GeminiPlanner.plan (cache files, client call)
Cache: one file per request, named after cache_key(). The key leaves out the poses and the image,
       because they change every episode and no cached plan would ever be found again. The price:
       a cached order cannot react to where items lie, and it stays in use after the prompt or
       the nominal profiles in params.yaml change. Delete the file to ask again.
Client: takes the prompt and a PNG of the staging area or None, and returns JSON text.
Digits: POSITION_DIGITS rounds prompt positions to whole millimetres; the jitter is larger.
"""

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import asdict
from enum import StrEnum
from pathlib import Path

from packing.planners.base import PlannerError, check_plan
from packing.schema import ItemState, Plan, PlanRequest, item_contract

Client = Callable[[str, bytes | None], str]

SCHEMA_VERSION = 1
JSON_INDENT = 4
POSITION_DIGITS = 3

PROMPT = """\
You decide in which order a robot packs items into a soft bag. The first item goes in first.
Later items may come to rest on earlier ones, so think about what each item can carry.
All limits are nominal estimates; the real ones may differ. All units are SI.

Bag inner size (x, y, z): {bag}

Items to pack, with approximate positions on the staging table (world frame):
{items}

Placements a physics check refused in the previous attempt, empty on the first one:
{vetoes}

Answer with JSON only, no other text, in exactly this form:
{{"order": ["<item_id>", "<item_id>"], "rationale": "<one or two sentences>"}}
"order" must hold every item_id from "Items to pack" exactly once.
"""


# TYPED
class Origin(StrEnum):
    GEMINI = "gemini"
    HANDWRITTEN = "handwritten"


def key_fields(request: PlanRequest) -> dict:
    """
    Purpose:    The part of a request that decides which cached plan fits it.
    Input:      request, PlanRequest.
    Output:     dict ready for json.dumps: items (id -> class), bag_size_m and vetoes as sorted
                unique (item_id, reason) pairs, empty for a first plan.
    Complexity: O(n log n) time, O(n) memory.
    Hazards:    Any change here changes every key and orphans the files in plans/cached_gemini/.
    """
    return {
        "items": {s.item.item_id: s.item.profile.cls for s in request.items},
        "bag_size_m": request.bag_size_m,
        "vetoes": sorted({(v.item_id, v.decision.reason) for v in request.vetoes}),
    }


def cache_key(request: PlanRequest) -> str:
    """
    Purpose:    Finds the same plan again for the same order, in every episode and on any machine.
    Input:      request, PlanRequest.
    Output:     sha256 hex digest of the canonical JSON of key_fields().
    Complexity: O(n log n) time, O(n) memory.
    Hazards:    A swapped class label gives another key, so label noise causes cache misses.
    """
    canonical = json.dumps(key_fields(request), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def build_prompt(request: PlanRequest) -> str:
    """
    Purpose:    Tells Gemini everything it may know, and the exact answer format.
    Input:      request, PlanRequest.
    Output:     Prompt text. Items carry their contract, mass, size and rounded position.
    Complexity: O(n) time, O(n) memory.
    Hazards:    Leaves out profile.fragile, which belongs to the Binary-Fragile baseline alone.
    """
    items = [
        item_contract(s.item, ItemState())
        | {
            "mass_kg": s.item.profile.mass_kg,
            "half_extents_m": s.item.profile.half_extents_m,
            "approximate_position_m": [round(x, POSITION_DIGITS) for x in s.position_m],
        }
        for s in request.items
    ]
    return PROMPT.format(
        bag=json.dumps(request.bag_size_m),
        items=json.dumps(items, indent=JSON_INDENT),
        vetoes=json.dumps([asdict(v) for v in request.vetoes], indent=JSON_INDENT),
    )


def parse_plan(
    text: str | bytes, request: PlanRequest, source: str, header: Mapping | None = None
) -> Plan:
    """
    Purpose:    One gate for cache files and live answers, so neither can bring in a wrong plan.
    Input:      text, JSON of a cache file or of a client answer. request it must answer.
                source, named in errors. header, the schema_version and origin of a live answer;
                None reads them from text.
    Output:     Plan that passed check_plan(). A handwritten one is named "gemini_handwritten".
    Complexity: O(n log n) time, O(n) memory.
    Hazards:    PlannerError on malformed JSON, missing fields, another version or wrong ids.
    """
    try:
        record = json.loads(text) | dict(header or {})
        origin = Origin(record["origin"])
        plan = Plan(
            order=tuple(map(str, record["order"])),
            planner=GeminiPlanner.name if origin is Origin.GEMINI else f"gemini_{origin}",
            rationale=str(record.get("rationale", "")),
        )
        # CONTRACT
        if record["schema_version"] != SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {SCHEMA_VERSION}")
    except (KeyError, TypeError, ValueError) as error:
        raise PlannerError(f"gemini: unusable plan in {source}: {error!r}") from error
    return check_plan(plan, request)


class GeminiPlanner:
    name = "gemini"

    def __init__(
        self, cache_dir: str | Path, client: Client | None = None, model: str = ""
    ) -> None:
        """
        Purpose:    Same planner for offline runs (cache only) and live runs (cache, then client).
        Input:      cache_dir, folder of the JSON plans. client, callable that asks Gemini,
                    such as GeminiClient. model, name of the model behind client, kept in the
                    cache file.
        Output:     None.
        Complexity: O(1) time, O(1) memory.
        Hazards:    Whatever client returns is cached with origin "gemini". Give a fake client a
                    temporary cache_dir, never plans/cached_gemini/. model is not part of the
                    cache key: a plan from another model is reused until its file is deleted.
        """
        self.cache_dir = Path(cache_dir)
        self.client = client
        self.model = model

    def plan(self, request: PlanRequest) -> Plan:
        """
        Purpose:    Phase 1 with Gemini, reproducible offline once an answer is cached.
        Input:      request, PlanRequest.
        Output:     Plan from the cache, else from the client; a new answer is then cached.
        Complexity: O(n log n) time, O(n) memory, plus one API call on a cache miss.
        Hazards:    PlannerError if nothing is cached and there is no client, or if the plan is
                    unusable; a bad answer is not cached. Errors of the client pass through.
        """
        key = cache_key(request)
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            return parse_plan(path.read_bytes(), request, str(path))
        if self.client is None:
            raise PlannerError(f"gemini: no client and no cached plan {key} in {self.cache_dir}")
        answer = self.client(build_prompt(request), request.staging_image_png)
        header = {
            "schema_version": SCHEMA_VERSION,
            "origin": Origin.GEMINI,
            "model": self.model,
            "request": key_fields(request),
        }
        plan = parse_plan(answer, request, "the client answer", header)
        record = header | {"order": plan.order, "rationale": plan.rationale}
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=JSON_INDENT) + "\n", encoding="utf-8")
        return plan
