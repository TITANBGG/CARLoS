"""
llm_agent.py — LLM curriculum designer for CARLoS.

Core novel component: calls Claude API to analyze SEMBAS boundary data
and generate new curriculum configurations. Pre-processes boundary data
into human-readable analysis before prompting.

Saves full prompt and raw response for reproducibility.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import anthropic

from pipeline.schema import CurriculumConfig

# Model choice: Sonnet for cost/speed balance (~$0.02/iteration)
MODEL = "claude-sonnet-5"
MAX_TOKENS = 4096
MAX_RETRIES = 3
THINKING_CONFIG = {"type": "disabled"}


def _extract_text(response) -> str:
    """Extract text content from a response, skipping thinking blocks."""
    for block in response.content:
        if block.type == "text":
            return block.text
    return ""

# ---------------------------------------------------------------------------
# Boundary data pre-processing
# ---------------------------------------------------------------------------

def _denormalize_point(pt: List[float]) -> Dict[str, float]:
    """Convert normalised [0,1]^3 to physical units."""
    return {
        "lane_width_ft": round(10.0 + pt[0] * 4.0, 1),
        "num_obstacles": round(4.0 + pt[1] * 6.0),
        "speed_mph": round(10.0 + pt[2] * 65.0, 1),
    }


def _speed_bracket(speed: float) -> str:
    if speed < 25:
        return "10-25"
    elif speed < 40:
        return "25-40"
    elif speed < 55:
        return "40-55"
    else:
        return "55-75"


def analyze_boundary(scan_data: Dict[str, Any]) -> str:
    """Pre-process boundary scan into human-readable analysis."""
    lines = []
    lines.append("=== BOUNDARY SCAN ANALYSIS ===")
    lines.append(f"Speed ceiling: {scan_data.get('speed_ceiling_mph', 'N/A'):.1f} mph")
    lines.append(f"Mean boundary speed: {scan_data.get('mean_boundary_speed_mph', 'N/A'):.1f} mph")
    lines.append(f"Max pass speed: {scan_data.get('max_pass_speed_mph', 'N/A'):.1f} mph")
    lines.append(f"Pass rate: {scan_data.get('pass_rate', 0):.1%}")
    lines.append(f"Total queries: {scan_data.get('n_queries', 0)}")

    # Boundary points analysis
    boundary_pts = scan_data.get("boundary_points_normalized", [])
    if boundary_pts:
        denorm = [_denormalize_point(pt) for pt in boundary_pts]

        # Speed bracket distribution
        brackets: Dict[str, int] = {"10-25": 0, "25-40": 0, "40-55": 0, "55-75": 0}
        for pt in denorm:
            brackets[_speed_bracket(pt["speed_mph"])] += 1

        lines.append(f"\nBoundary points: {len(denorm)}")
        lines.append("Speed bracket distribution:")
        for bracket, count in brackets.items():
            pct = count / len(denorm) * 100 if denorm else 0
            lines.append(f"  {bracket} mph: {count} points ({pct:.0f}%)")

        # Geometry correlations
        narrow_fast_fail = sum(
            1 for pt in denorm
            if pt["lane_width_ft"] <= 11 and pt["speed_mph"] >= 40
        )
        wide_fast_fail = sum(
            1 for pt in denorm
            if pt["lane_width_ft"] >= 13 and pt["speed_mph"] >= 40
        )
        lines.append(f"\nGeometry difficulty at high speed (40+ mph):")
        lines.append(f"  Narrow lanes (<=11ft): {narrow_fast_fail} boundary points")
        lines.append(f"  Wide lanes (>=13ft): {wide_fast_fail} boundary points")

        many_obs_fail = sum(
            1 for pt in denorm
            if pt["num_obstacles"] >= 8 and pt["speed_mph"] >= 40
        )
        few_obs_fail = sum(
            1 for pt in denorm
            if pt["num_obstacles"] <= 5 and pt["speed_mph"] >= 40
        )
        lines.append(f"  Many obstacles (>=8): {many_obs_fail} boundary points")
        lines.append(f"  Few obstacles (<=5): {few_obs_fail} boundary points")

        # Boundary surface shape
        speeds = [pt["speed_mph"] for pt in denorm]
        lines.append(f"\nBoundary speed range: {min(speeds):.1f} - {max(speeds):.1f} mph")
        lines.append(f"Boundary speed std dev: {_std(speeds):.1f} mph")

        # Top 5 highest boundary points
        sorted_pts = sorted(denorm, key=lambda p: -p["speed_mph"])[:5]
        lines.append("\nTop 5 highest-speed boundary points:")
        for pt in sorted_pts:
            lines.append(
                f"  speed={pt['speed_mph']:.1f}mph  "
                f"lane={pt['lane_width_ft']:.0f}ft  "
                f"obs={pt['num_obstacles']:.0f}"
            )

    # Pass/fail analysis
    pass_pts = scan_data.get("pass_points_normalized", [])
    fail_pts = scan_data.get("fail_points_normalized", [])
    if pass_pts:
        pass_speeds = [10.0 + pt[2] * 65.0 for pt in pass_pts]
        lines.append(f"\nPass points: {len(pass_pts)}")
        lines.append(f"  Speed range: {min(pass_speeds):.1f} - {max(pass_speeds):.1f} mph")
    if fail_pts:
        fail_speeds = [10.0 + pt[2] * 65.0 for pt in fail_pts]
        lines.append(f"Fail points: {len(fail_pts)}")
        lines.append(f"  Speed range: {min(fail_speeds):.1f} - {max(fail_speeds):.1f} mph")

    return "\n".join(lines)


def _std(values: List[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5


# ---------------------------------------------------------------------------
# Iteration history formatting
# ---------------------------------------------------------------------------

def format_history(history: List[Dict[str, Any]]) -> str:
    """Format iteration history for the LLM prompt."""
    if not history:
        return "No previous iterations."

    lines = ["=== ITERATION HISTORY ==="]
    for entry in history:
        i = entry["iteration"]
        lines.append(f"\n--- Iteration {i} ---")
        lines.append(f"Speed ceiling: {entry['speed_ceiling_mph']:.1f} mph")
        lines.append(f"Pass rate: {entry['pass_rate']:.1%}")
        if i > 0 and len(history) > 1:
            prev = history[i - 1] if i - 1 < len(history) else history[-2]
            delta = entry["speed_ceiling_mph"] - prev["speed_ceiling_mph"]
            lines.append(f"Delta from previous: {delta:+.1f} mph")
            if delta < -2.0:
                lines.append(f"*** WARNING: REGRESSION of {abs(delta):.1f} mph! "
                             f"The curriculum was too aggressive and caused "
                             f"catastrophic forgetting. Avoid repeating this "
                             f"approach. ***")

        # Selection info
        n_screened = entry.get("n_candidates_screened")
        if n_screened and n_screened > 1:
            strategy = entry.get("winning_strategy", "unknown")
            lines.append(f"Candidates screened: {n_screened}, "
                         f"winning strategy: {strategy}")

        # Summarise the curriculum used
        curriculum = entry.get("curriculum")
        if curriculum:
            lines.append(f"Stages: {len(curriculum.get('stages', []))}")
            for s in curriculum.get("stages", []):
                lines.append(
                    f"  {s['name']}: {s['steps']:,} steps  "
                    f"speed={s['speed_range']}  "
                    f"oversample={s.get('oversample_frac', 0)*100:.0f}%  "
                    f"rehearsal={s.get('rehearsal_frac', 0.3)*100:.0f}%  "
                    f"progressive={s.get('progressive', True)}"
                )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# System and user prompt construction
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are an expert RL curriculum designer for an autonomous driving agent \
trained with PPO in the CARLoS simulator.

SCENARIO SPACE:
- Lane width: 10-14 ft (integers). Narrower = harder.
- Obstacles: 4-10 (integers). More = harder.
- Speed: 10-75 mph (continuous). Higher = harder.
- The agent has 13D observations (12 normalised sensor distances + normalised speed).
- Action space: steering [-1,1] and throttle/brake [-1,1].

CURRICULUM DESIGN PRINCIPLES:
1. NEVER SACRIFICE EXISTING COMPETENCE. The agent must retain its current \
pass rate at speeds it already handles. Catastrophic forgetting is the \
primary risk. The training system has built-in defenses you should use:
  - rehearsal_frac (default 0.3): fraction of episodes that always sample \
from the FULL scenario range (all lanes 10-14, all obstacles 4-10, all \
speeds 10-75). This ensures the agent never stops practicing mastered skills. \
Keep this at 0.25-0.40 for hard-focus stages, 0.20-0.30 for broadening stages.
  - progressive (default true): ramps difficulty within each stage from \
mostly-easy at the start to the target distribution at the end. This lets \
the value function calibrate from familiar scenarios before being pushed \
into hard ones. Leave this true unless you have a specific reason not to.
2. Focus training on the BOUNDARY region where the agent transitions from \
pass to fail. This is where learning signal is richest.
3. Use OVERSAMPLING SPARINGLY to concentrate some episodes near discovered \
failure boundaries. Keep oversample_frac at 0.10-0.20 — higher values \
(0.3+) cause overfitting to the boundary zone. The progressive ramp \
already shifts the distribution toward hard configs over time, so heavy \
oversampling on top of that is counterproductive.
4. Do NOT create a separate warm-up stage. The rehearsal_frac and \
progressive features handle this automatically within each stage. \
Instead, design stages that target specific boundary regions.
5. Push into failure territory GRADUALLY — no more than 5-10 mph above the \
current ceiling per stage. Jumping straight to 60+ mph from a 48 mph ceiling \
produces noisy gradient signal and catastrophic forgetting.
6. Learning rate should decrease as you fine-tune near boundaries \
(1e-4 → 5e-5 → 3e-5 is a good progression).
7. Entropy coefficient should be higher early (exploration) and lower late \
(exploitation): 0.02 → 0.01 → 0.005.
8. Total budget: max 2M steps across all stages. Keep curricula compact — \
2-3 stages, 2M total maximum. Fewer, focused stages produce better \
results than many small ones.
9. Longer episodes (600 steps) give the agent more time at high speeds.
10. Speed reward coefficient controls the incentive to go fast vs survive. \
Keep it moderate (0.3-0.7). Values above 0.8 encourage reckless speed-seeking \
that degrades obstacle avoidance.

You must output ONLY valid JSON matching the CurriculumConfig schema. \
No markdown, no code fences, just raw JSON."""


def build_user_prompt(
    scan_data: Dict[str, Any],
    history: List[Dict[str, Any]],
    iteration: int,
) -> str:
    """Build the user prompt with boundary analysis and history."""
    analysis = analyze_boundary(scan_data)
    hist_text = format_history(history)

    return f"""\
ITERATION {iteration}: Design a new training curriculum based on the \
SEMBAS boundary scan results below.

{analysis}

{hist_text}

Based on this analysis, design a curriculum that will push the speed ceiling \
higher while PRESERVING the agent's existing pass rate. The warm-up stage \
must cover the full range of speeds the agent already passes. \
Output a CurriculumConfig JSON with your reasoning, stages, \
speed_reward_coeff (keep between 0.3-0.7), and max_episode_steps."""


# ---------------------------------------------------------------------------
# LLM call with retry
# ---------------------------------------------------------------------------

def generate_curriculum(
    scan_data: Dict[str, Any],
    history: List[Dict[str, Any]],
    iteration: int,
    output_dir: str,
    api_key: Optional[str] = None,
) -> CurriculumConfig:
    """
    Call the LLM to generate a new curriculum.

    Saves prompt and response to output_dir for reproducibility.
    Retries up to MAX_RETRIES times if validation fails.

    Returns a validated CurriculumConfig.
    """
    os.makedirs(output_dir, exist_ok=True)

    client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
    user_prompt = build_user_prompt(scan_data, history, iteration)

    # Save prompt
    prompt_path = os.path.join(output_dir, "llm_prompt.txt")
    with open(prompt_path, "w") as f:
        f.write("=== SYSTEM PROMPT ===\n")
        f.write(SYSTEM_PROMPT)
        f.write("\n\n=== USER PROMPT ===\n")
        f.write(user_prompt)

    last_error = None
    messages = [{"role": "user", "content": user_prompt}]

    for attempt in range(MAX_RETRIES):
        print(f"  LLM call (attempt {attempt + 1}/{MAX_RETRIES})...")

        response = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            thinking=THINKING_CONFIG,
            system=SYSTEM_PROMPT,
            messages=messages,
        )

        raw_text = _extract_text(response)

        # Save response
        response_path = os.path.join(
            output_dir, f"llm_response{'_retry' + str(attempt) if attempt > 0 else ''}.json"
        )
        with open(response_path, "w") as f:
            json.dump({
                "model": MODEL,
                "attempt": attempt,
                "raw_text": raw_text,
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
                "stop_reason": response.stop_reason,
            }, f, indent=2)

        # Try to parse and validate
        try:
            # Strip any accidental markdown fences
            text = raw_text.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1]
            if text.endswith("```"):
                text = text.rsplit("```", 1)[0]
            text = text.strip()

            config_dict = json.loads(text)
            config = CurriculumConfig(**config_dict)
            print(f"  LLM output validated: {len(config.stages)} stages, "
                  f"{sum(s.steps for s in config.stages):,} total steps")
            return config

        except Exception as e:
            last_error = str(e)
            print(f"  Validation failed: {last_error}")

            # Re-prompt with the error for next attempt
            messages = [
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": raw_text},
                {
                    "role": "user",
                    "content": (
                        f"Your JSON output failed validation with error:\n"
                        f"{last_error}\n\n"
                        f"Please fix the issue and output corrected JSON only."
                    ),
                },
            ]

    raise ValueError(
        f"LLM failed to produce valid curriculum after {MAX_RETRIES} attempts. "
        f"Last error: {last_error}"
    )


# ---------------------------------------------------------------------------
# Multi-candidate generation
# ---------------------------------------------------------------------------

STRATEGY_DIRECTIVES = {
    "aggressive": (
        "Design a BOUNDARY-PUSHING curriculum that focuses training time "
        "on speeds within 5-10 mph of the current ceiling. After a solid "
        "warm-up covering the full existing pass range (at least 1M steps), "
        "push into the boundary zone with heavy oversampling. Do NOT skip "
        "far beyond the ceiling — push incrementally (e.g. if ceiling is "
        "48 mph, train at 43-53 mph, not 55-70 mph). The goal is to expand "
        "the boundary upward WITHOUT losing competence below it."
    ),
    "conservative": (
        "Design a CONSOLIDATION curriculum that strengthens performance "
        "across the existing pass region, especially at speeds within "
        "5-15 mph below the ceiling where the boundary is noisiest. "
        "Dedicate at least 50% of steps to rehearsal across the full "
        "pass range, then gently push 3-5 mph above the current ceiling. "
        "Prioritize pass rate stability over ceiling expansion."
    ),
    "exploratory": (
        "Design a COVERAGE-BROADENING curriculum that trains on diverse "
        "geometry/speed combinations the agent may be undertrained on. "
        "Include a variety of lane widths (both narrow 10-11ft AND wide "
        "13-14ft) at moderate speeds (20-45 mph) with varied obstacle "
        "counts. After broadening coverage, consolidate with a stage near "
        "the current boundary. The goal is to make the pass region more "
        "robust before pushing the ceiling higher."
    ),
}

DEFAULT_STRATEGIES = ["aggressive", "conservative", "exploratory"]


@dataclass
class CandidateOutput:
    """Output from a single candidate generation call."""
    config: CurriculumConfig
    strategy: str
    candidate_idx: int


def _build_candidate_prompt(
    scan_data: Dict[str, Any],
    history: List[Dict[str, Any]],
    iteration: int,
    strategy: str,
    directive: str,
) -> str:
    """Build a user prompt with a specific strategy directive."""
    analysis = analyze_boundary(scan_data)
    hist_text = format_history(history)

    return f"""\
ITERATION {iteration}: Design a new training curriculum based on the \
SEMBAS boundary scan results below.

STRATEGY DIRECTIVE: {directive}

{analysis}

{hist_text}

Based on this analysis and the {strategy.upper()} strategy directive, \
design a curriculum that will push the speed ceiling higher while \
PRESERVING the agent's existing pass rate. The warm-up stage must cover \
the full range of speeds the agent already passes, not just low speeds. \
Output a CurriculumConfig JSON with your reasoning, stages, \
speed_reward_coeff (keep between 0.3-0.7), and max_episode_steps."""


def generate_candidates(
    scan_data: Dict[str, Any],
    history: List[Dict[str, Any]],
    iteration: int,
    output_dir: str,
    n_candidates: int = 3,
    api_key: Optional[str] = None,
    strategies: Optional[List[str]] = None,
) -> List[CandidateOutput]:
    """
    Generate K candidate curricula via independent LLM calls with
    varied strategy directives.

    Each call gets the same boundary data + history but a different
    strategy directive to encourage diversity.

    Parameters
    ----------
    scan_data : dict
        Latest SEMBAS boundary scan.
    history : list
        Iteration history for LLM context.
    iteration : int
        Current pipeline iteration.
    output_dir : str
        Base output directory (candidates/ subdirs created within).
    n_candidates : int
        Number of candidates to generate (default 3).
    api_key : str, optional
        Anthropic API key.
    strategies : list, optional
        Strategy names to use. Defaults to DEFAULT_STRATEGIES.

    Returns
    -------
    List[CandidateOutput]
        Validated curriculum configs for each candidate.
    """
    if strategies is None:
        strategies = DEFAULT_STRATEGIES[:n_candidates]
    # Extend with repeated strategies if n_candidates > len(strategies)
    while len(strategies) < n_candidates:
        strategies.append(strategies[len(strategies) % len(DEFAULT_STRATEGIES)])

    client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
    candidates = []

    for idx in range(n_candidates):
        strategy = strategies[idx]
        directive = STRATEGY_DIRECTIVES.get(strategy, STRATEGY_DIRECTIVES["exploratory"])
        cand_dir = os.path.join(output_dir, f"candidate_{idx}")
        os.makedirs(cand_dir, exist_ok=True)

        # Check for existing curriculum (resumption)
        curriculum_path = os.path.join(cand_dir, "curriculum.json")
        if os.path.exists(curriculum_path):
            print(f"  [Candidate {idx}/{strategy}] Loading existing curriculum...")
            with open(curriculum_path) as f:
                config = CurriculumConfig(**json.load(f))
            candidates.append(CandidateOutput(
                config=config, strategy=strategy, candidate_idx=idx,
            ))
            continue

        print(f"  [Candidate {idx}/{strategy}] Generating curriculum...")
        user_prompt = _build_candidate_prompt(
            scan_data, history, iteration, strategy, directive,
        )

        # Save prompt
        prompt_path = os.path.join(cand_dir, "llm_prompt.txt")
        with open(prompt_path, "w") as f:
            f.write("=== SYSTEM PROMPT ===\n")
            f.write(SYSTEM_PROMPT)
            f.write(f"\n\n=== STRATEGY: {strategy.upper()} ===\n")
            f.write(f"\n\n=== USER PROMPT ===\n")
            f.write(user_prompt)

        last_error = None
        messages = [{"role": "user", "content": user_prompt}]

        for attempt in range(MAX_RETRIES):
            print(f"    LLM call (attempt {attempt + 1}/{MAX_RETRIES})...")

            response = client.messages.create(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                thinking=THINKING_CONFIG,
                system=SYSTEM_PROMPT,
                messages=messages,
            )

            raw_text = _extract_text(response)

            # Save response
            response_path = os.path.join(
                cand_dir,
                f"llm_response{'_retry' + str(attempt) if attempt > 0 else ''}.json",
            )
            with open(response_path, "w") as f:
                json.dump({
                    "model": MODEL,
                    "attempt": attempt,
                    "strategy": strategy,
                    "raw_text": raw_text,
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                    "stop_reason": response.stop_reason,
                }, f, indent=2)

            try:
                text = raw_text.strip()
                if text.startswith("```"):
                    text = text.split("\n", 1)[1]
                if text.endswith("```"):
                    text = text.rsplit("```", 1)[0]
                text = text.strip()

                config_dict = json.loads(text)
                config = CurriculumConfig(**config_dict)
                print(f"    Validated: {len(config.stages)} stages, "
                      f"{sum(s.steps for s in config.stages):,} total steps")

                # Save curriculum
                with open(curriculum_path, "w") as f:
                    json.dump(config.model_dump(), f, indent=2)

                candidates.append(CandidateOutput(
                    config=config, strategy=strategy, candidate_idx=idx,
                ))
                break

            except Exception as e:
                last_error = str(e)
                print(f"    Validation failed: {last_error}")
                messages = [
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": raw_text},
                    {
                        "role": "user",
                        "content": (
                            f"Your JSON output failed validation with error:\n"
                            f"{last_error}\n\n"
                            f"Please fix the issue and output corrected JSON only."
                        ),
                    },
                ]
        else:
            raise ValueError(
                f"LLM failed to produce valid curriculum for candidate {idx} "
                f"({strategy}) after {MAX_RETRIES} attempts. "
                f"Last error: {last_error}"
            )

    return candidates
