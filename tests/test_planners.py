"""
test_planners.py
What:  Checks the two baselines, the Gemini cache and that no planner ever sees true limits.
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from packing.planners.base import PlannerError, check_plan
from packing.planners.binary_fragile import BinaryFragilePlanner
from packing.planners.gemini import (
    SCHEMA_VERSION,
    GeminiPlanner,
    build_prompt,
    cache_key,
    key_fields,
)
from packing.planners.rule_based import RuleBasedPlanner
from packing.schema import (
    Item,
    ItemClass,
    PlanDecision,
    PlanRequest,
    StagedItem,
    VetoReason,
    VetoRecord,
    load_params,
    sample_true_limits,
)
from packing.staging import observe

ROOT = Path(__file__).parents[1]
PARAMS = load_params(ROOT / "params.yaml")
# not sorted in any useful way, so no planner passes by keeping the input order
IDS = ("tomato_01", "loose_egg_01", "coke_can_01", "toilet_paper_01", "onion_01")
GOOD_ORDER = ["coke_can_01", "onion_01", "toilet_paper_01", "tomato_01", "loose_egg_01"]
GOOD_ANSWER = json.dumps({"order": GOOD_ORDER, "rationale": "test"})


def make_request(ids=IDS, **changes):
    items = [Item(i, PARAMS.profiles[ItemClass(i.rsplit("_", 1)[0])]) for i in ids]
    staged = tuple(StagedItem(item, (0.1 * n, -0.3, 0.05)) for n, item in enumerate(items))
    return PlanRequest(staged, PARAMS.bag_size_m, **changes)


def veto(item_id="tomato_01", reason=VetoReason.STACK_OVERLOAD, **numbers):
    return VetoRecord(item_id, PlanDecision(False, reason, **numbers))


class FakeClient:
    """Stands in for Gemini: returns a fixed text and records what it was sent."""

    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def __call__(self, prompt, image_png):
        self.calls.append((prompt, image_png))
        return self.answer


# --- Baselines ---


def test_rule_based_packs_heaviest_first():
    request = make_request()
    plan = check_plan(RuleBasedPlanner().plan(request), request)
    by_mass = ["coke_can_01", "onion_01", "tomato_01", "toilet_paper_01", "loose_egg_01"]
    assert list(plan.order) == by_mass
    assert not plan.no_stack_on


def test_rule_based_breaks_ties_by_stiffness_then_id():
    soft = PARAMS.profiles[ItemClass.TOMATO]
    rigid = replace(soft, stiffness_N_per_m=2 * soft.stiffness_N_per_m)
    items = (Item("b", soft), Item("a", soft), Item("c", rigid))
    staged = tuple(StagedItem(item, (0.0, 0.0, 0.0)) for item in items)
    for sequence in (staged, staged[::-1]):
        plan = RuleBasedPlanner().plan(PlanRequest(sequence, PARAMS.bag_size_m))
        assert plan.order == ("c", "a", "b")


def test_binary_fragile_packs_fragile_last_and_protects_it():
    request = make_request((*IDS, "loose_egg_02"))
    plan = check_plan(BinaryFragilePlanner().plan(request), request)
    fragile = ["tomato_01", "loose_egg_01", "loose_egg_02"]
    assert list(plan.order) == ["coke_can_01", "onion_01", "toilet_paper_01", *fragile]
    assert plan.no_stack_on == set(fragile)


# --- Gemini: cache ---


def test_answer_is_cached_and_found_again_without_a_client(tmp_path):
    client = FakeClient(GOOD_ANSWER)
    request = make_request(staging_image_png=b"png")
    plan = GeminiPlanner(tmp_path / "new", client).plan(request)
    assert (list(plan.order), plan.planner, plan.rationale) == (GOOD_ORDER, "gemini", "test")
    assert client.calls == [(build_prompt(request), b"png")]
    assert GeminiPlanner(tmp_path / "new", client).plan(request) == plan
    assert len(client.calls) == 1
    assert GeminiPlanner(tmp_path / "new").plan(request) == plan


def test_cache_file_is_readable_and_the_answer_cannot_fake_its_origin(tmp_path):
    request = make_request()
    answer = json.dumps(json.loads(GOOD_ANSWER) | {"origin": "handwritten"})
    GeminiPlanner(tmp_path, FakeClient(answer), model="test-model").plan(request)
    record = json.loads((tmp_path / f"{cache_key(request)}.json").read_text(encoding="utf-8"))
    assert record == {
        "schema_version": SCHEMA_VERSION,
        "origin": "gemini",
        "model": "test-model",
        "request": json.loads(json.dumps(key_fields(request))),
        "order": GOOD_ORDER,
        "rationale": "test",
    }
    assert record["request"]["items"]["loose_egg_01"] == "loose_egg"


def test_key_ignores_sequence_poses_and_image():
    request = make_request(vetoes=(veto(), veto("onion_01")))
    rng = np.random.default_rng(0)
    seen = observe(request.items[::-1], PARAMS.staging, PARAMS.profiles, rng)
    # same pairs in another order, one of them twice and with numbers
    vetoes = (veto("onion_01"), veto(value=30.0, limit=25.0), veto())
    same = PlanRequest(seen, request.bag_size_m, staging_image_png=b"png", vetoes=vetoes)
    assert cache_key(same) == cache_key(request)


def test_key_changes_with_everything_that_matters():
    request = make_request()
    tomato, *rest = request.items
    onion = replace(tomato.item, profile=PARAMS.profiles[ItemClass.ONION])
    variants = [
        request,
        make_request(IDS[1:]),
        make_request(("tomato_02", *IDS[1:])),
        replace(request, items=(replace(tomato, item=onion), *rest)),
        replace(request, bag_size_m=(0.3, 0.16, 0.3)),
        replace(request, vetoes=(veto(),)),
        replace(request, vetoes=(veto(reason=VetoReason.NO_SLOT),)),
        replace(request, vetoes=(veto("onion_01"),)),
        replace(request, vetoes=(veto(), veto("onion_01"))),
    ]
    assert len({cache_key(v) for v in variants}) == len(variants)


def test_requery_does_not_reuse_the_first_plan(tmp_path):
    client = FakeClient(GOOD_ANSWER)
    planner = GeminiPlanner(tmp_path, client)
    request = make_request()
    planner.plan(request)
    planner.plan(replace(request, vetoes=(veto(),)))
    first, requery = client.calls
    assert first != requery


def test_missing_plan_error_names_the_key(tmp_path):
    request = make_request()
    with pytest.raises(PlannerError, match=cache_key(request)):
        GeminiPlanner(tmp_path).plan(request)


@pytest.mark.parametrize(
    "answer",
    [
        None,
        "",
        "not json",
        "[]",
        '{"rationale": "no order"}',
        '{"order": null}',
        json.dumps({"order": GOOD_ORDER[1:]}),
        json.dumps({"order": [*GOOD_ORDER, "ghost_01"]}),
        json.dumps({"order": [*GOOD_ORDER, GOOD_ORDER[0]]}),
        json.dumps({"order": [*GOOD_ORDER[1:], 1]}),
    ],
)
def test_bad_answer_is_refused_and_not_cached(answer, tmp_path):
    with pytest.raises(PlannerError):
        GeminiPlanner(tmp_path, FakeClient(answer)).plan(make_request())
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "change", [{"schema_version": 0}, {"origin": "unknown"}, {"order": GOOD_ORDER[1:]}]
)
def test_bad_cache_file_is_refused_even_with_a_client(change, tmp_path):
    request = make_request()
    record = {"schema_version": SCHEMA_VERSION, "origin": "handwritten", "order": GOOD_ORDER}
    path = tmp_path / f"{cache_key(request)}.json"
    path.write_text(json.dumps(record | change), encoding="utf-8")
    client = FakeClient(GOOD_ANSWER)
    with pytest.raises(PlannerError):
        GeminiPlanner(tmp_path, client).plan(request)
    assert not client.calls


def test_shipped_example_works_offline_and_is_marked_handwritten():
    request = make_request()
    cache_dir = ROOT / "plans" / "cached_gemini"
    assert GeminiPlanner(cache_dir).plan(request).planner == "gemini_handwritten"
    record = json.loads((cache_dir / f"{cache_key(request)}.json").read_text(encoding="utf-8"))
    assert record["origin"] == "handwritten"
    assert record["request"] == json.loads(json.dumps(key_fields(request)))


# --- Gemini: prompt ---


def test_prompt_holds_all_the_planner_needs():
    refused = veto(value=31.5, limit=25.0)
    prompt = build_prompt(make_request(vetoes=(refused,)))
    for text in (*IDS, "max_axial_normal_force_N", "[0.2, 0.16, 0.3]", "stack_overload", "31.5"):
        assert text in prompt
    assert '{"order": ["<item_id>"' in prompt
    assert "fragile" not in prompt


def test_no_planner_input_holds_a_true_limit():
    request = make_request()
    items = [s.item for s in request.items]
    true = sample_true_limits(items, PARAMS.limit_spread, np.random.default_rng(0))
    visible = build_prompt(request) + repr(request)
    for item in items:
        assert str(item.profile.nominal_limits.max_total_normal_force_N) in visible
        drawn = [v for v in vars(true[item.item_id]).values() if v is not None]
        assert not [v for v in drawn if str(v) in visible]
