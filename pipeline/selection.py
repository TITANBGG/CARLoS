"""
selection.py — Advance/conditional/eliminate logic for candidate selection.

After screening K candidates, selects which ones proceed to full training:
  - ADVANCE: best candidate (highest speed ceiling) always advances
  - CONDITIONAL: 2nd place advances if within threshold of 1st
  - ELIMINATE: all others discarded
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import List

from pipeline.screening import ScreeningResult


@dataclass
class SelectionConfig:
    """Thresholds for candidate selection."""
    conditional_gap_mph: float = 2.0


@dataclass
class CandidateDecision:
    """Selection decision for a single candidate."""
    candidate_idx: int
    decision: str  # "advance", "conditional", "eliminate"
    speed_ceiling_mph: float
    gap_from_best_mph: float
    reason: str
    strategy: str = ""


@dataclass
class SelectionOutcome:
    """Full selection result for one iteration's candidates."""
    decisions: List[CandidateDecision] = field(default_factory=list)
    advanced: List[int] = field(default_factory=list)
    eliminated: List[int] = field(default_factory=list)

    @property
    def best_idx(self) -> int:
        """Index of the best (always-advanced) candidate."""
        for d in self.decisions:
            if d.decision == "advance":
                return d.candidate_idx
        return self.advanced[0] if self.advanced else 0

    def to_dict(self) -> dict:
        return {
            "decisions": [
                {
                    "candidate_idx": d.candidate_idx,
                    "decision": d.decision,
                    "speed_ceiling_mph": d.speed_ceiling_mph,
                    "gap_from_best_mph": d.gap_from_best_mph,
                    "reason": d.reason,
                    "strategy": d.strategy,
                }
                for d in self.decisions
            ],
            "advanced": self.advanced,
            "eliminated": self.eliminated,
        }


def select_candidates(
    results: List[ScreeningResult],
    config: SelectionConfig = SelectionConfig(),
) -> SelectionOutcome:
    """
    Apply advance/conditional/eliminate rules to screening results.

    Rules:
      1. ADVANCE: highest speed_ceiling candidate always advances
      2. CONDITIONAL: 2nd place advances if within conditional_gap_mph of 1st
      3. ELIMINATE: all others eliminated

    Parameters
    ----------
    results : List[ScreeningResult]
        Screening results for all candidates, unordered.
    config : SelectionConfig
        Selection thresholds.

    Returns
    -------
    SelectionOutcome
        Decisions for each candidate.
    """
    if not results:
        return SelectionOutcome()

    # Single candidate: always advance
    if len(results) == 1:
        r = results[0]
        decision = CandidateDecision(
            candidate_idx=r.candidate_idx,
            decision="advance",
            speed_ceiling_mph=r.speed_ceiling_mph,
            gap_from_best_mph=0.0,
            reason="Only candidate",
            strategy=r.strategy,
        )
        return SelectionOutcome(
            decisions=[decision],
            advanced=[r.candidate_idx],
            eliminated=[],
        )

    # Sort by speed ceiling descending
    ranked = sorted(results, key=lambda r: r.speed_ceiling_mph, reverse=True)
    best_ceiling = ranked[0].speed_ceiling_mph

    outcome = SelectionOutcome()

    for rank, r in enumerate(ranked):
        gap = best_ceiling - r.speed_ceiling_mph

        if rank == 0:
            # Best candidate always advances
            decision = CandidateDecision(
                candidate_idx=r.candidate_idx,
                decision="advance",
                speed_ceiling_mph=r.speed_ceiling_mph,
                gap_from_best_mph=0.0,
                reason=f"Best speed ceiling ({r.speed_ceiling_mph:.1f} mph)",
                strategy=r.strategy,
            )
            outcome.advanced.append(r.candidate_idx)

        elif rank == 1 and gap <= config.conditional_gap_mph:
            # 2nd place conditionally advances
            decision = CandidateDecision(
                candidate_idx=r.candidate_idx,
                decision="conditional",
                speed_ceiling_mph=r.speed_ceiling_mph,
                gap_from_best_mph=gap,
                reason=(
                    f"2nd place, within threshold "
                    f"({gap:.1f} mph <= {config.conditional_gap_mph} mph)"
                ),
                strategy=r.strategy,
            )
            outcome.advanced.append(r.candidate_idx)

        else:
            # Eliminated
            decision = CandidateDecision(
                candidate_idx=r.candidate_idx,
                decision="eliminate",
                speed_ceiling_mph=r.speed_ceiling_mph,
                gap_from_best_mph=gap,
                reason=(
                    f"{'2nd' if rank == 1 else f'{rank+1}th'} place, "
                    f"gap too large ({gap:.1f} mph > {config.conditional_gap_mph} mph)"
                    if rank == 1 else
                    f"Rank {rank+1}, eliminated"
                ),
                strategy=r.strategy,
            )
            outcome.eliminated.append(r.candidate_idx)

        outcome.decisions.append(decision)

    return outcome


def save_selection(output_path: str, outcome: SelectionOutcome) -> None:
    """Save selection decisions to JSON."""
    with open(output_path, "w") as f:
        json.dump(outcome.to_dict(), f, indent=2)
    print(f"  Selection saved to {output_path}")


def load_selection(path: str) -> SelectionOutcome:
    """Load a SelectionOutcome from JSON."""
    with open(path) as f:
        data = json.load(f)
    decisions = [
        CandidateDecision(**d) for d in data["decisions"]
    ]
    return SelectionOutcome(
        decisions=decisions,
        advanced=data["advanced"],
        eliminated=data["eliminated"],
    )
