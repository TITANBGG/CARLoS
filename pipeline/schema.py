"""
schema.py — Pydantic validation for LLM-generated curriculum configs.

The LLM outputs JSON matching these schemas. Validation ensures
the curriculum is physically plausible and within training budget.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from pydantic import BaseModel, Field, field_validator, model_validator


class StageConfig(BaseModel):
    """A single training stage within a curriculum."""

    name: str = Field(..., min_length=1, max_length=64,
                      description="Human-readable stage name")
    steps: int = Field(..., gt=0, le=2_000_000,
                       description="Training steps for this stage")
    lanes: List[int] = Field(..., min_length=1,
                             description="Pool of lane widths (ft) to sample from")
    obstacles: List[int] = Field(..., min_length=1,
                                 description="Pool of obstacle counts to sample from")
    speed_range: Tuple[float, float] = Field(
        ..., description="(min, max) speed in mph for episode resets")
    oversample_frac: float = Field(
        0.0, ge=0.0, le=1.0,
        description="Fraction of episodes using oversample_range instead of speed_range")
    oversample_range: Optional[Tuple[float, float]] = Field(
        None, description="(min, max) speed in mph for oversampled episodes")
    lr: float = Field(1e-4, gt=0, le=1e-2,
                      description="Learning rate for this stage")
    ent_coef: float = Field(0.01, ge=0.0, le=0.5,
                            description="Entropy coefficient for this stage")
    rehearsal_frac: float = Field(
        0.3, ge=0.0, le=0.8,
        description="Fraction of episodes sampling from the full scenario range "
                    "to prevent catastrophic forgetting (0.3 = 30% rehearsal)")
    progressive: bool = Field(
        True,
        description="If true, ramp difficulty from easy to hard over the stage's "
                    "training steps instead of sampling the target distribution "
                    "uniformly from the start")

    @field_validator("lanes")
    @classmethod
    def validate_lanes(cls, v: List[int]) -> List[int]:
        for lw in v:
            if lw < 10 or lw > 14:
                raise ValueError(
                    f"Lane width {lw} out of range [10, 14]")
        return v

    @field_validator("obstacles")
    @classmethod
    def validate_obstacles(cls, v: List[int]) -> List[int]:
        for n in v:
            if n < 4 or n > 10:
                raise ValueError(
                    f"Obstacle count {n} out of range [4, 10]")
        return v

    @field_validator("speed_range")
    @classmethod
    def validate_speed_range(cls, v: Tuple[float, float]) -> Tuple[float, float]:
        lo, hi = v
        if lo < 10.0 or hi > 75.0:
            raise ValueError(
                f"Speed range ({lo}, {hi}) outside [10, 75] mph")
        if lo >= hi:
            raise ValueError(
                f"Speed range min ({lo}) must be less than max ({hi})")
        return v

    @field_validator("oversample_range")
    @classmethod
    def validate_oversample_range(
        cls, v: Optional[Tuple[float, float]]
    ) -> Optional[Tuple[float, float]]:
        if v is None:
            return v
        lo, hi = v
        if lo < 10.0 or hi > 75.0:
            raise ValueError(
                f"Oversample range ({lo}, {hi}) outside [10, 75] mph")
        if lo >= hi:
            raise ValueError(
                f"Oversample range min ({lo}) must be less than max ({hi})")
        return v

    @model_validator(mode="after")
    def check_oversample_consistency(self) -> "StageConfig":
        if self.oversample_frac > 0 and self.oversample_range is None:
            raise ValueError(
                "oversample_range is required when oversample_frac > 0")
        return self


class CurriculumConfig(BaseModel):
    """Full curriculum output from the LLM."""

    reasoning: str = Field(
        ..., min_length=10,
        description="LLM explanation of curriculum design choices")
    stages: List[StageConfig] = Field(
        ..., min_length=1, max_length=10,
        description="Ordered list of training stages")
    speed_reward_coeff: float = Field(
        0.5, ge=0.0, le=2.0,
        description="Per-step speed reward coefficient")
    max_episode_steps: int = Field(
        600, ge=100, le=2000,
        description="Maximum steps per episode")

    @model_validator(mode="after")
    def check_total_steps(self) -> "CurriculumConfig":
        total = sum(s.steps for s in self.stages)
        if total > 5_000_000:
            raise ValueError(
                f"Total training steps ({total:,}) exceeds budget of 5,000,000")
        return self
