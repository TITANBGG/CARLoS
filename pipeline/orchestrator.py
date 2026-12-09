"""
orchestrator.py — Main loop for the LLM down-selection pipeline.

Supports both single-track (--candidates 1) and multi-candidate
(--candidates K) modes. Multi-candidate mode generates K curricula,
screens them with short training + quick SEMBAS scans, selects winners
via advance/conditional/eliminate, then full-trains the best.

CLI entry point:
    python -m pipeline.orchestrator \
        --run-dir pipeline_runs/run_001 \
        --checkpoint models/ppo_exph_final.zip \
        --scan exph_boundary_scan.json \
        --candidates 3

Supports:
  - Warm-start: provide existing checkpoint + boundary scan
  - Resumption: detects completed iterations in run directory
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# Load .env file if present
_env_path = os.path.join(ROOT_DIR, ".env")
if os.path.exists(_env_path):
    with open(_env_path) as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _key, _, _val = _line.partition("=")
                os.environ.setdefault(_key.strip(), _val.strip())

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from pipeline.convergence import (
    ConvergenceConfig,
    IterationResult,
    best_model,
    check_convergence,
)
from pipeline.curriculum_executor import run_curriculum
from pipeline.llm_agent import generate_candidates, generate_curriculum
from pipeline.schema import CurriculumConfig
from pipeline.screening import ScreeningResult, screen_candidate
from pipeline.selection import (
    SelectionConfig,
    SelectionOutcome,
    load_selection,
    save_selection,
    select_candidates,
)


# ---------------------------------------------------------------------------
# SEMBAS scan wrapper
# ---------------------------------------------------------------------------

def run_sembas_scan(
    model_path: str, output_path: str, mode: str = "standard"
) -> dict:
    """Run a SEMBAS boundary scan and return the results dict."""
    from rlagent.run_sembas_scan import run_scan

    run_scan(model_path, output_path, mode=mode)
    with open(output_path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Iteration directory management
# ---------------------------------------------------------------------------

def iter_dir(run_dir: str, iteration: int) -> str:
    return os.path.join(run_dir, f"iteration_{iteration:03d}")


def is_iteration_complete(run_dir: str, iteration: int) -> bool:
    """Check if an iteration directory has a completed boundary scan.

    For multi-candidate mode, checks for winner/boundary_scan.json.
    Falls back to legacy single-track boundary_scan.json.
    """
    d = iter_dir(run_dir, iteration)
    winner_scan = os.path.join(d, "winner", "boundary_scan.json")
    legacy_scan = os.path.join(d, "boundary_scan.json")
    return os.path.exists(winner_scan) or os.path.exists(legacy_scan)


def _get_scan_path(d: str) -> str:
    """Return the boundary scan path for an iteration directory."""
    winner_scan = os.path.join(d, "winner", "boundary_scan.json")
    if os.path.exists(winner_scan):
        return winner_scan
    return os.path.join(d, "boundary_scan.json")


def _get_model_path(d: str) -> str:
    """Return the model path for an iteration directory."""
    winner_model = os.path.join(d, "winner", "model_final.zip")
    if os.path.exists(winner_model):
        return winner_model
    return os.path.join(d, "model_final.zip")


def load_iteration_result(run_dir: str, iteration: int) -> IterationResult:
    """Load results from a completed iteration."""
    d = iter_dir(run_dir, iteration)
    scan_path = _get_scan_path(d)
    model_path = _get_model_path(d)

    with open(scan_path) as f:
        scan = json.load(f)

    # Load selection info if present
    selection_path = os.path.join(d, "selection.json")
    n_candidates_screened = None
    winning_strategy = None
    if os.path.exists(selection_path):
        with open(selection_path) as f:
            sel = json.load(f)
        n_candidates_screened = len(sel.get("decisions", []))
        for dec in sel.get("decisions", []):
            if dec["decision"] == "advance":
                winning_strategy = dec.get("strategy", "")
                break

    return IterationResult(
        iteration=iteration,
        speed_ceiling_mph=scan.get("speed_ceiling_mph", 0),
        mean_boundary_speed_mph=scan.get("mean_boundary_speed_mph", 0),
        pass_rate=scan.get("pass_rate", 0),
        n_boundary_points=len(scan.get("boundary_points_normalized", [])),
        model_path=model_path,
        n_candidates_screened=n_candidates_screened,
        winning_strategy=winning_strategy,
    )


def save_curriculum(d: str, config: CurriculumConfig) -> None:
    with open(os.path.join(d, "curriculum.json"), "w") as f:
        json.dump(config.model_dump(), f, indent=2)


def load_curriculum(d: str) -> CurriculumConfig:
    with open(os.path.join(d, "curriculum.json")) as f:
        return CurriculumConfig(**json.load(f))


# ---------------------------------------------------------------------------
# History for LLM context
# ---------------------------------------------------------------------------

def build_history(
    run_dir: str, up_to_iteration: int
) -> list[dict]:
    """Build LLM-friendly history from completed iterations."""
    history = []
    for i in range(up_to_iteration):
        if not is_iteration_complete(run_dir, i):
            continue
        d = iter_dir(run_dir, i)
        scan_path = _get_scan_path(d)
        with open(scan_path) as f:
            scan = json.load(f)

        curriculum = None
        # Check winner dir first, then legacy location
        for cpath in [
            os.path.join(d, "winner", "curriculum.json"),
            os.path.join(d, "curriculum.json"),
        ]:
            if os.path.exists(cpath):
                with open(cpath) as f:
                    curriculum = json.load(f)
                break

        entry = {
            "iteration": i,
            "speed_ceiling_mph": scan.get("speed_ceiling_mph", 0),
            "pass_rate": scan.get("pass_rate", 0),
            "curriculum": curriculum,
        }

        # Include selection info if present
        selection_path = os.path.join(d, "selection.json")
        if os.path.exists(selection_path):
            with open(selection_path) as f:
                sel = json.load(f)
            entry["n_candidates_screened"] = len(sel.get("decisions", []))
            for dec in sel.get("decisions", []):
                if dec["decision"] == "advance":
                    entry["winning_strategy"] = dec.get("strategy", "")
                    break

        history.append(entry)
    return history


# ---------------------------------------------------------------------------
# Single-track iteration (backward-compatible, --candidates 1)
# ---------------------------------------------------------------------------

def _run_single_track_iteration(
    run_dir: str,
    iteration: int,
    scan_data: dict,
    train_from: str,
    history: list[IterationResult],
    api_key: str | None,
    mode: str = "standard",
) -> tuple[IterationResult, str]:
    """Run one single-track iteration (original behavior)."""
    d = iter_dir(run_dir, iteration)
    os.makedirs(d, exist_ok=True)

    llm_history = build_history(run_dir, iteration)

    # Generate curriculum
    curriculum_path = os.path.join(d, "curriculum.json")
    if os.path.exists(curriculum_path):
        print("  Loading existing curriculum...")
        config = load_curriculum(d)
    else:
        print("  Generating curriculum with LLM...")
        config = generate_curriculum(
            scan_data=scan_data,
            history=llm_history,
            iteration=iteration,
            output_dir=d,
            api_key=api_key,
        )
        save_curriculum(d, config)

    # Train
    frame_stack = (mode == "framestack")
    model_final = os.path.join(d, "model_final.zip")
    if os.path.exists(model_final):
        print("  Training already complete, skipping...")
    else:
        run_curriculum(
            config=config,
            checkpoint_path=train_from,
            output_dir=d,
            run_prefix=f"iter{iteration}",
            frame_stack=frame_stack,
        )

    # SEMBAS scan
    scan_output = os.path.join(d, "boundary_scan.json")
    if os.path.exists(scan_output):
        print("  Loading existing boundary scan...")
        with open(scan_output) as f:
            new_scan = json.load(f)
    else:
        print("  Running SEMBAS scan on new model...")
        new_scan = run_sembas_scan(model_final, scan_output, mode=mode)

    result = IterationResult(
        iteration=iteration,
        speed_ceiling_mph=new_scan.get("speed_ceiling_mph", 0),
        mean_boundary_speed_mph=new_scan.get("mean_boundary_speed_mph", 0),
        pass_rate=new_scan.get("pass_rate", 0),
        n_boundary_points=len(new_scan.get("boundary_points_normalized", [])),
        model_path=model_final,
    )
    return result, scan_output


# ---------------------------------------------------------------------------
# Multi-candidate iteration
# ---------------------------------------------------------------------------

def _run_multi_candidate_iteration(
    run_dir: str,
    iteration: int,
    scan_data: dict,
    train_from: str,
    history: list[IterationResult],
    n_candidates: int,
    screening_steps: int,
    api_key: str | None,
    mode: str = "standard",
    max_curriculum_steps: int = 2_000_000,
) -> tuple[IterationResult, str]:
    """Run one multi-candidate iteration with screening and selection."""
    d = iter_dir(run_dir, iteration)
    candidates_dir = os.path.join(d, "candidates")
    winner_dir = os.path.join(d, "winner")
    os.makedirs(d, exist_ok=True)

    selection_path = os.path.join(d, "selection.json")
    winner_scan_path = os.path.join(winner_dir, "boundary_scan.json")

    # --- Step 1: Generate K candidate curricula ---
    llm_history = build_history(run_dir, iteration)

    print(f"\n  Step 1: Generating {n_candidates} candidate curricula...")
    candidate_outputs = generate_candidates(
        scan_data=scan_data,
        history=llm_history,
        iteration=iteration,
        output_dir=candidates_dir,
        n_candidates=n_candidates,
        api_key=api_key,
    )

    # --- Step 2: Screen all candidates ---
    print(f"\n  Step 2: Screening {n_candidates} candidates...")
    screening_results: list[ScreeningResult] = []

    for cand in candidate_outputs:
        cand_dir = os.path.join(candidates_dir, f"candidate_{cand.candidate_idx}")

        # Check if screening already done
        scan_file = os.path.join(cand_dir, "screening_scan.json")
        if os.path.exists(scan_file):
            print(f"  [Candidate {cand.candidate_idx}] Screening already complete")
            with open(scan_file) as f:
                scan = json.load(f)
            sr = ScreeningResult(
                candidate_idx=cand.candidate_idx,
                speed_ceiling_mph=scan.get("speed_ceiling_mph", 0),
                mean_boundary_speed_mph=scan.get("mean_boundary_speed_mph", 0),
                pass_rate=scan.get("pass_rate", 0),
                n_boundary_points=len(scan.get("boundary_points_normalized", [])),
                model_path=os.path.join(cand_dir, "model_screening.zip"),
                strategy=cand.strategy,
            )
        else:
            sr = screen_candidate(
                config=cand.config,
                checkpoint_path=train_from,
                output_dir=cand_dir,
                candidate_idx=cand.candidate_idx,
                screening_steps=screening_steps,
                strategy=cand.strategy,
                mode=mode,
            )
        screening_results.append(sr)

        print(f"    Candidate {cand.candidate_idx} ({cand.strategy}): "
              f"ceiling={sr.speed_ceiling_mph:.1f} mph, "
              f"pass_rate={sr.pass_rate:.1%}")

    # --- Step 3: Select winners ---
    print(f"\n  Step 3: Selecting candidates...")
    if os.path.exists(selection_path):
        print("  Loading existing selection...")
        outcome = load_selection(selection_path)
    else:
        outcome = select_candidates(screening_results)
        save_selection(selection_path, outcome)

    # Print decisions
    for dec in outcome.decisions:
        symbol = {"advance": "+", "conditional": "~", "eliminate": "x"}
        print(f"    [{symbol.get(dec.decision, '?')}] Candidate {dec.candidate_idx} "
              f"({dec.strategy}): {dec.decision.upper()} — {dec.reason}")

    # --- Step 4: Full-train the best winner ---
    best_idx = outcome.best_idx
    best_cand = next(c for c in candidate_outputs if c.candidate_idx == best_idx)
    best_strategy = best_cand.strategy

    print(f"\n  Step 4: Full training winner (candidate {best_idx}, "
          f"{best_strategy})...")
    os.makedirs(winner_dir, exist_ok=True)

    # Cap curriculum steps if needed
    from pipeline.screening import _scale_curriculum_steps
    train_config = best_cand.config
    total_steps = sum(s.steps for s in train_config.stages)
    if total_steps > max_curriculum_steps:
        print(f"  Capping curriculum from {total_steps:,} to {max_curriculum_steps:,} steps")
        train_config = _scale_curriculum_steps(train_config, max_curriculum_steps)

    # Copy winning curriculum to winner dir
    winner_curriculum_path = os.path.join(winner_dir, "curriculum.json")
    if not os.path.exists(winner_curriculum_path):
        with open(winner_curriculum_path, "w") as f:
            json.dump(train_config.model_dump(), f, indent=2)

    # Full training
    frame_stack = (mode == "framestack")
    winner_model = os.path.join(winner_dir, "model_final.zip")
    if os.path.exists(winner_model):
        print("  Full training already complete, skipping...")
    else:
        run_curriculum(
            config=train_config,
            checkpoint_path=train_from,
            output_dir=winner_dir,
            run_prefix=f"iter{iteration}_winner",
            frame_stack=frame_stack,
        )

    # --- Step 5: Full SEMBAS scan on winner ---
    if os.path.exists(winner_scan_path):
        print("  Loading existing boundary scan...")
        with open(winner_scan_path) as f:
            new_scan = json.load(f)
    else:
        print("  Running full SEMBAS scan on winner...")
        new_scan = run_sembas_scan(winner_model, winner_scan_path, mode=mode)

    result = IterationResult(
        iteration=iteration,
        speed_ceiling_mph=new_scan.get("speed_ceiling_mph", 0),
        mean_boundary_speed_mph=new_scan.get("mean_boundary_speed_mph", 0),
        pass_rate=new_scan.get("pass_rate", 0),
        n_boundary_points=len(new_scan.get("boundary_points_normalized", [])),
        model_path=winner_model,
        n_candidates_screened=n_candidates,
        winning_strategy=best_strategy,
    )
    return result, winner_scan_path


# ---------------------------------------------------------------------------
# Main pipeline loop
# ---------------------------------------------------------------------------

def run_pipeline(
    run_dir: str,
    checkpoint_path: str,
    scan_path: str | None = None,
    max_iterations: int = 10,
    n_candidates: int = 3,
    screening_steps: int = 100_000,
    api_key: str | None = None,
    mode: str = "standard",
    max_curriculum_steps: int = 2_000_000,
) -> None:
    """
    Run the full LLM down-selection pipeline.

    Parameters
    ----------
    run_dir : str
        Output directory for the run.
    checkpoint_path : str
        Starting model checkpoint.
    scan_path : str, optional
        Existing boundary scan JSON for warm-start.
        If None, runs a SEMBAS scan on the checkpoint first.
    max_iterations : int
        Maximum pipeline iterations.
    n_candidates : int
        Number of candidate curricula per iteration.
        1 = single-track (original behavior), 3 = multi-candidate.
    screening_steps : int
        Total training steps for screening each candidate.
    api_key : str, optional
        Anthropic API key. If None, reads from ANTHROPIC_API_KEY env var.
    mode : str
        Observation mode: "standard" (13D) or "framestack" (52D).
    """
    os.makedirs(run_dir, exist_ok=True)
    conv_config = ConvergenceConfig(max_iterations=max_iterations)

    print(f"Pipeline mode: {'multi-candidate' if n_candidates > 1 else 'single-track'}"
          f" (K={n_candidates})")

    # Detect resumption: find completed iterations
    history: list[IterationResult] = []
    start_iter = 0
    while is_iteration_complete(run_dir, start_iter):
        result = load_iteration_result(run_dir, start_iter)
        history.append(result)
        start_iter += 1

    if history:
        best = best_model(history)
        print(f"Resuming from iteration {start_iter} "
              f"(best ceiling: {best.speed_ceiling_mph:.1f} mph)")
        current_scan_path = _get_scan_path(
            iter_dir(run_dir, history[-1].iteration)
        )
    else:
        # Handle iteration 0: need an initial scan
        d0 = iter_dir(run_dir, 0)
        os.makedirs(d0, exist_ok=True)

        if scan_path and os.path.exists(scan_path):
            # Warm-start: copy existing scan
            current_scan_path = os.path.join(d0, "boundary_scan.json")
            shutil.copy2(scan_path, current_scan_path)

            # Also link the checkpoint
            model_link = os.path.join(d0, "model_final.zip")
            if not os.path.exists(model_link):
                os.symlink(os.path.abspath(checkpoint_path), model_link)

            with open(current_scan_path) as f:
                scan_data = json.load(f)
            result = IterationResult(
                iteration=0,
                speed_ceiling_mph=scan_data.get("speed_ceiling_mph", 0),
                mean_boundary_speed_mph=scan_data.get("mean_boundary_speed_mph", 0),
                pass_rate=scan_data.get("pass_rate", 0),
                n_boundary_points=len(scan_data.get("boundary_points_normalized", [])),
                model_path=os.path.abspath(checkpoint_path),
            )
            history.append(result)
            start_iter = 1
            print(f"Warm-start: speed ceiling = {result.speed_ceiling_mph:.1f} mph")
        else:
            # Run initial SEMBAS scan
            print("Running initial SEMBAS scan...")
            current_scan_path = os.path.join(d0, "boundary_scan.json")
            scan_data = run_sembas_scan(checkpoint_path, current_scan_path, mode=mode)
            result = IterationResult(
                iteration=0,
                speed_ceiling_mph=scan_data.get("speed_ceiling_mph", 0),
                mean_boundary_speed_mph=scan_data.get("mean_boundary_speed_mph", 0),
                pass_rate=scan_data.get("pass_rate", 0),
                n_boundary_points=len(scan_data.get("boundary_points_normalized", [])),
                model_path=checkpoint_path,
            )
            history.append(result)
            start_iter = 1
            print(f"Initial scan: speed ceiling = {result.speed_ceiling_mph:.1f} mph")

    # Main loop
    for iteration in range(start_iter, max_iterations):
        print(f"\n{'='*70}")
        print(f"  PIPELINE ITERATION {iteration}"
              f"  (K={n_candidates})")
        print(f"{'='*70}")

        # 1. Check convergence
        converged, reason = check_convergence(history, conv_config)
        if converged:
            print(f"\nCONVERGED: {reason}")
            break

        # 2. Load latest scan data
        with open(current_scan_path) as f:
            scan_data = json.load(f)

        # 3. Determine checkpoint to train from (best-model branching)
        best = best_model(history)
        train_from = best.model_path
        print(f"  Training from best model: {train_from} "
              f"(ceiling: {best.speed_ceiling_mph:.1f} mph)")

        # 4. Run iteration (single-track or multi-candidate)
        if n_candidates <= 1:
            result, current_scan_path = _run_single_track_iteration(
                run_dir=run_dir,
                iteration=iteration,
                scan_data=scan_data,
                train_from=train_from,
                history=history,
                api_key=api_key,
                mode=mode,
            )
        else:
            result, current_scan_path = _run_multi_candidate_iteration(
                run_dir=run_dir,
                iteration=iteration,
                scan_data=scan_data,
                train_from=train_from,
                history=history,
                n_candidates=n_candidates,
                screening_steps=screening_steps,
                api_key=api_key,
                mode=mode,
                max_curriculum_steps=max_curriculum_steps,
            )

        history.append(result)

        # Progress report
        prev_ceiling = history[-2].speed_ceiling_mph if len(history) >= 2 else 0
        delta = result.speed_ceiling_mph - prev_ceiling
        print(f"\n  Iteration {iteration} complete:")
        print(f"    Speed ceiling: {result.speed_ceiling_mph:.1f} mph "
              f"({delta:+.1f} mph)")
        print(f"    Pass rate: {result.pass_rate:.1%}")
        print(f"    Boundary points: {result.n_boundary_points}")
        if result.n_candidates_screened and result.n_candidates_screened > 1:
            print(f"    Candidates screened: {result.n_candidates_screened}")
            print(f"    Winning strategy: {result.winning_strategy}")

    # Final summary
    print(f"\n{'='*70}")
    print("  PIPELINE COMPLETE")
    print(f"{'='*70}")
    best = best_model(history)
    print(f"  Best model: {best.model_path}")
    print(f"  Speed ceiling: {best.speed_ceiling_mph:.1f} mph")
    print(f"  Total iterations: {len(history)}")

    # Save summary
    summary = {
        "run_dir": run_dir,
        "total_iterations": len(history),
        "n_candidates_per_iteration": n_candidates,
        "best_iteration": best.iteration,
        "best_speed_ceiling_mph": best.speed_ceiling_mph,
        "best_model_path": best.model_path,
        "history": [
            {
                "iteration": r.iteration,
                "speed_ceiling_mph": r.speed_ceiling_mph,
                "pass_rate": r.pass_rate,
                "model_path": r.model_path,
                "n_candidates_screened": r.n_candidates_screened,
                "winning_strategy": r.winning_strategy,
            }
            for r in history
        ],
    }
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="CARLoS LLM Down-Selection Pipeline"
    )
    parser.add_argument(
        "--run-dir", required=True,
        help="Output directory for this run (e.g., pipeline_runs/run_001)"
    )
    parser.add_argument(
        "--checkpoint", required=True,
        help="Starting model checkpoint (.zip)"
    )
    parser.add_argument(
        "--scan", default=None,
        help="Existing SEMBAS boundary scan JSON for warm-start"
    )
    parser.add_argument(
        "--max-iterations", type=int, default=10,
        help="Maximum pipeline iterations (default: 10)"
    )
    parser.add_argument(
        "--candidates", type=int, default=3,
        help="Number of candidate curricula per iteration (default: 3, "
             "use 1 for single-track mode)"
    )
    parser.add_argument(
        "--screening-steps", type=int, default=100_000,
        help="Total training steps for screening each candidate (default: 100000)"
    )
    parser.add_argument(
        "--api-key", default=None,
        help="Anthropic API key (default: ANTHROPIC_API_KEY env var)"
    )
    parser.add_argument(
        "--mode", choices=["standard", "framestack"], default="standard",
        help="Observation mode: standard (13D) or framestack (52D)"
    )
    parser.add_argument(
        "--max-curriculum-steps", type=int, default=2_000_000,
        help="Max total steps per full-training curriculum (default: 2000000)"
    )
    args = parser.parse_args()

    run_pipeline(
        run_dir=args.run_dir,
        checkpoint_path=args.checkpoint,
        scan_path=args.scan,
        max_iterations=args.max_iterations,
        n_candidates=args.candidates,
        screening_steps=args.screening_steps,
        api_key=args.api_key,
        mode=args.mode,
        max_curriculum_steps=args.max_curriculum_steps,
    )


if __name__ == "__main__":
    main()
