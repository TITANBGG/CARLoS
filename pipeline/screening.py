"""
screening.py — Short candidate evaluation for multi-candidate pipeline.

Runs reduced training + quick SEMBAS scan to evaluate candidate curricula
before committing to full training. Enables comparing K candidates cheaply.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Optional

from pipeline.schema import CurriculumConfig


@dataclass
class ScreeningResult:
    """Metrics from a screening evaluation of one candidate."""
    candidate_idx: int
    speed_ceiling_mph: float
    mean_boundary_speed_mph: float
    pass_rate: float
    n_boundary_points: int
    model_path: str
    strategy: str = ""


# Reduced SEMBAS parameters for fast screening scans (~5 min vs ~30 min)
SCREENING_SEMBAS_CONFIG = {
    "initial_samples": 10,
    "target_boundary_pts": 15,
    "bisection_max_iters": 8,
}

# Default screening training budget (total steps across all stages)
DEFAULT_SCREENING_STEPS = 100_000


def _scale_curriculum_steps(
    config: CurriculumConfig, total_steps: int
) -> CurriculumConfig:
    """
    Return a copy of the curriculum with steps proportionally scaled
    to fit within total_steps.
    """
    original_total = sum(s.steps for s in config.stages)
    if original_total <= total_steps:
        return config

    ratio = total_steps / original_total
    data = config.model_dump()
    remaining = total_steps
    for i, stage in enumerate(data["stages"]):
        if i == len(data["stages"]) - 1:
            # Last stage gets whatever remains to avoid rounding drift
            stage["steps"] = max(1024, remaining)
        else:
            scaled = max(1024, int(math.floor(stage["steps"] * ratio)))
            stage["steps"] = scaled
            remaining -= scaled

    return CurriculumConfig(**data)


def _screening_bisect(evaluator, state, p_pass, p_fail, max_iters, ndim):
    """Bisection with configurable iteration count for screening."""
    import numpy as np

    clamp01 = lambda v: max(0.0, min(1.0, v))
    lo, hi = list(p_pass), list(p_fail)
    for _ in range(max_iters):
        mid = [clamp01((lo[i] + hi[i]) / 2) for i in range(ndim)]
        result = evaluator.evaluate_vector(np.array(mid))
        state.n_queries += 1
        if result:
            lo = mid
            state.pass_pts.append(mid)
        else:
            hi = mid
            state.fail_pts.append(mid)
        if math.sqrt(sum((hi[i] - lo[i]) ** 2 for i in range(ndim))) < 0.02:
            break
    bp = [(lo[i] + hi[i]) / 2 for i in range(ndim)]
    state.boundary_pts.append(bp)
    spd = 10.0 + bp[2] * 65.0
    print(f"    -> boundary #{len(state.boundary_pts)}: "
          f"speed={spd:.1f}mph")
    return bp


def run_screening_scan(
    model_path: str, output_path: str, mode: str = "standard",
    candidate_idx: int = 0,
) -> dict:
    """Run a quick SEMBAS scan with reduced parameters.

    Each candidate gets a different scan seed so boundary exploration
    covers different regions of the scenario space.
    """
    import random

    import numpy as np
    from rlagent.run_sembas_scan import (
        Evaluator,
        ScanState,
        latin_hypercube,
        query,
        MASTER_SEED,
        NDIM,
    )

    scan_seed = MASTER_SEED + candidate_idx * 7919
    evaluator = Evaluator(model_path, mode=mode, seed=scan_seed)
    state = ScanState()

    initial_n = SCREENING_SEMBAS_CONFIG["initial_samples"]
    target_bdry = SCREENING_SEMBAS_CONFIG["target_boundary_pts"]
    bisect_iters = SCREENING_SEMBAS_CONFIG["bisection_max_iters"]

    # Phase 1: Reduced initial sampling
    print(f"  [Screening] Phase 1: {initial_n} initial samples (seed={scan_seed})")
    low_speed_seeds = [
        [1.0, 0.0, 0.000],
        [0.5, 0.0, 0.010],
        [0.0, 1.0, 0.050],
    ]
    for x in low_speed_seeds[:min(len(low_speed_seeds), initial_n)]:
        query(evaluator, state, x)
    remaining_samples = initial_n - min(len(low_speed_seeds), initial_n)
    if remaining_samples > 0:
        for x in latin_hypercube(remaining_samples, NDIM, seed=candidate_idx):
            query(evaluator, state, x)

    if not state.pass_pts or not state.fail_pts:
        print("  [Screening] WARNING: No pass/fail separation found")
        results = {
            "speed_ceiling_mph": 0.0,
            "mean_boundary_speed_mph": 0.0,
            "max_pass_speed_mph": 0.0,
            "pass_rate": len(state.pass_pts) / max(state.n_queries, 1),
            "n_queries": state.n_queries,
            "boundary_points_normalized": [],
            "pass_points_normalized": [list(p) for p in state.pass_pts],
            "fail_points_normalized": [list(p) for p in state.fail_pts],
        }
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        return results

    # Phase 2: Bisection with reduced iterations
    print(f"  [Screening] Phase 2: Bisection (max {bisect_iters} iters)")
    rng = random.Random(scan_seed + 1)
    pairs = [(pp, fp) for pp in state.pass_pts for fp in state.fail_pts]
    rng.shuffle(pairs)
    max_bdry = min(target_bdry, len(pairs))
    for pp, fp in pairs[:max_bdry]:
        _screening_bisect(evaluator, state, pp, fp, bisect_iters, NDIM)

    # Phase 3: Boundary walk (reduced target)
    print(f"  [Screening] Phase 3: Boundary walk (target: {target_bdry})")
    rng = random.Random(scan_seed + 2)
    seeds = list(state.boundary_pts)
    walk_attempts = 0
    while len(state.boundary_pts) < target_bdry and walk_attempts < target_bdry * 3:
        walk_attempts += 1
        if not seeds:
            break
        seed = seeds[rng.randrange(len(seeds))]
        perturbed = [max(0.0, min(1.0, v + rng.gauss(0, 0.05))) for v in seed]
        is_pass = query(evaluator, state, perturbed)
        if is_pass:
            if state.fail_pts:
                fp = min(state.fail_pts,
                         key=lambda f: sum((a - b) ** 2
                                           for a, b in zip(perturbed, f)))
                _screening_bisect(evaluator, state, perturbed, fp,
                                  bisect_iters, NDIM)
        else:
            if state.pass_pts:
                pp = min(state.pass_pts,
                         key=lambda p: sum((a - b) ** 2
                                           for a, b in zip(perturbed, p)))
                _screening_bisect(evaluator, state, pp, perturbed,
                                  bisect_iters, NDIM)

    # Compute metrics
    boundary_speeds = [10.0 + bp[2] * 65.0 for bp in state.boundary_pts]
    pass_speeds = [10.0 + pp[2] * 65.0 for pp in state.pass_pts]

    speed_ceiling = max(boundary_speeds) if boundary_speeds else 0.0
    mean_boundary = float(np.mean(boundary_speeds)) if boundary_speeds else 0.0
    max_pass = max(pass_speeds) if pass_speeds else 0.0

    print(f"  [Screening] Done: {len(state.boundary_pts)} boundary pts, "
          f"ceiling={speed_ceiling:.1f} mph")

    results = {
        "speed_ceiling_mph": speed_ceiling,
        "mean_boundary_speed_mph": mean_boundary,
        "max_pass_speed_mph": max_pass,
        "pass_rate": len(state.pass_pts) / max(state.n_queries, 1),
        "n_queries": state.n_queries,
        "boundary_points_normalized": [list(bp) for bp in state.boundary_pts],
        "pass_points_normalized": [list(p) for p in state.pass_pts],
        "fail_points_normalized": [list(f) for f in state.fail_pts],
    }
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    return results


def screen_candidate(
    config: CurriculumConfig,
    checkpoint_path: str,
    output_dir: str,
    candidate_idx: int,
    screening_steps: int = DEFAULT_SCREENING_STEPS,
    strategy: str = "",
    mode: str = "standard",
) -> ScreeningResult:
    """
    Screen a candidate curriculum with reduced training + quick SEMBAS scan.

    Parameters
    ----------
    config : CurriculumConfig
        The candidate curriculum to evaluate.
    checkpoint_path : str
        Model checkpoint to train from.
    output_dir : str
        Directory for this candidate's outputs.
    candidate_idx : int
        Index of this candidate (0, 1, 2, ...).
    screening_steps : int
        Total training steps budget for screening.
    strategy : str
        Strategy label (e.g., "aggressive", "conservative", "exploratory").
    mode : str
        Observation mode: "standard" (13D) or "framestack" (52D).

    Returns
    -------
    ScreeningResult
        Screening evaluation metrics.
    """
    from pipeline.curriculum_executor import run_curriculum

    os.makedirs(output_dir, exist_ok=True)

    # Scale curriculum to screening budget
    scaled_config = _scale_curriculum_steps(config, screening_steps)

    # Save the scaled curriculum for reference
    with open(os.path.join(output_dir, "curriculum_screening.json"), "w") as f:
        json.dump(scaled_config.model_dump(), f, indent=2)

    # Run reduced training
    model_path = os.path.join(output_dir, "model_screening.zip")
    if os.path.exists(model_path):
        print(f"  [Candidate {candidate_idx}] Screening training already done")
    else:
        print(f"  [Candidate {candidate_idx}] Screening training "
              f"({screening_steps:,} steps)...")
        frame_stack = (mode == "framestack")
        final_path = run_curriculum(
            config=scaled_config,
            checkpoint_path=checkpoint_path,
            output_dir=output_dir,
            run_prefix=f"screen_c{candidate_idx}",
            frame_stack=frame_stack,
        )
        # Rename to screening model path
        if final_path != model_path:
            os.rename(final_path, model_path)

    # Run quick SEMBAS scan
    scan_path = os.path.join(output_dir, "screening_scan.json")
    if os.path.exists(scan_path):
        print(f"  [Candidate {candidate_idx}] Screening scan already done")
        with open(scan_path) as f:
            scan_data = json.load(f)
    else:
        print(f"  [Candidate {candidate_idx}] Running screening SEMBAS scan...")
        scan_data = run_screening_scan(model_path, scan_path, mode=mode,
                                       candidate_idx=candidate_idx)

    return ScreeningResult(
        candidate_idx=candidate_idx,
        speed_ceiling_mph=scan_data.get("speed_ceiling_mph", 0.0),
        mean_boundary_speed_mph=scan_data.get("mean_boundary_speed_mph", 0.0),
        pass_rate=scan_data.get("pass_rate", 0.0),
        n_boundary_points=len(scan_data.get("boundary_points_normalized", [])),
        model_path=model_path,
        strategy=strategy,
    )
