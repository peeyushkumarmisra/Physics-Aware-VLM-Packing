"""
record_gemini_plans.py
What:  Asks the real Gemini for every plan the benchmark needs and stores the answers.
Usage: MUJOCO_GL=egl PYTHONPATH=src python3 scripts/record_gemini_plans.py
Core:  none
Shell: main
Note:  The only script that needs the API key and internet. Answers that are already stored are
       not asked again, so after an error, such as a rate limit, just run it again.
       PICTURE_DIR gets copies of the pictures Gemini sees, so people can check them.
"""

from pathlib import Path

from packing.benchmark.closed_loop import pack_order
from packing.benchmark.episodes import load_benchmark_params, make_episodes
from packing.benchmark.staging_image import render_staging
from packing.judge import PhysicsJudge
from packing.planners.base import PlannerError
from packing.planners.gemini import GeminiPlanner
from packing.planners.gemini_client import GeminiClient, load_gemini_params, read_api_key
from packing.schema import load_params

ROOT = Path(__file__).parents[1]
PARAMS_PATH = ROOT / "params.yaml"
PLAN_DIR = ROOT / "plans" / "cached_gemini"
PICTURE_DIR = ROOT / "runs" / "staging"


def main() -> None:
    """
    Purpose:    Fills plans/cached_gemini/ once, so every later benchmark runs offline.
    Input:      None. Key from GEMINI_API_KEY or .env, model name from params.yaml.
    Output:     None. One JSON file per plan and per re-plan, one picture and one printed line
                per item set.
    Complexity: At most item_sets * (1 + max_replans) API calls.
    Hazards:    Sends the item list, nominal limits, vetoes and a rendered picture to Google.
                Exits with the reason on the first PlannerError. A plan is made from the first
                layout of its item set and reused for the other layouts.
    """
    params = load_params(PARAMS_PATH)
    bench = load_benchmark_params(PARAMS_PATH)
    judge = PhysicsJudge(params)
    PICTURE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        gemini = load_gemini_params(PARAMS_PATH)
        client = GeminiClient(gemini, read_api_key(ROOT / ".env"))
        planner = GeminiPlanner(PLAN_DIR, client, gemini.model)
        for episode in make_episodes(params, bench)[:: bench.repeats]:
            image = render_staging(episode.staged, params.staging_area)
            (PICTURE_DIR / f"{episode.episode_id}.png").write_bytes(image)
            result = pack_order(
                episode.observed,
                planner,
                params,
                judge,
                staging_image_png=image,
                max_replans=bench.max_replans,
            )
            order = " > ".join(step.item.profile.cls for step in result.steps)
            print(f"{episode.episode_id}: {result.status}, {result.replans} re-plans, {order}")
    except PlannerError as error:
        raise SystemExit(f"Stopped: {error}\nStored plans are kept; run again.") from error
    print(
        f"Plans are in {PLAN_DIR}, pictures in {PICTURE_DIR}. Review them, then commit the plans."
    )


if __name__ == "__main__":
    main()
