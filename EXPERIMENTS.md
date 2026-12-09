# CARLoS Experiment Status & Operations Guide

Last updated: 2026-10-29

## Goal

Paper contribution: **SEMBAS boundary scanning as a training diagnostic** — detecting when RL fine-tuning transitions from capability expansion to capability erosion. Target: conference paper (ACM sigconf format).

## Current Best Result

**anchored_a** — L2 weight anchoring + KL constraint on fixed_b's curriculum:
- Pass rate: 25.5% → 27.1% (+1.6%)
- Total delta: +82 mph across 35 configs
- Improved: 6/35, Regressed: 6/35, Same: 23/35
- anchor_coef=0.5, target_kl=0.01
- NOTE: This result is layout-memorization (deterministic obstacle seeds)

## Key Findings

### Layout Memorization (anchored_b checkpoint analysis)
- Training layouts (seed=42): peaks at 28.0% pass rate (step 200K)
- Validation layouts (seed=137): peaks at 19.8% (step 40K), drops to 17.4% by step 140K
- **Layout inflation**: evaluating only on training layouts overstates capability by ~60%
- Broadening (Stage 1) partially recovers validation from ~17.4% to ~19.2%

### Random Obstacles Prevent Learning (with 13D observations)
- anchored_e (100% random): -16 mph delta — no improvement
- anchored_f (70/30 det/random): -6 mph — even 30% random kills improvement
- anchored_g (1.2M steps random, easy→hard): -18 mph — more training time doesn't help
- **Root cause**: 13D obs (12 rays + speed) has no scenario context; agent can only improve by memorizing specific obstacle layouts

### 15D Observation Augmentation — All Approaches Failed
- augmented_a (from scratch, 1M steps): 17.2% pass — below baseline, not enough training
- augmented_ft_a (fine-tune, full anchor): -14 mph — anchor prevents learning new features
- augmented_ft_b (fine-tune, selective anchor): -218 mph — free dims cause catastrophic forgetting
- **Conclusion**: Grafting new observation dimensions onto a trained MLP policy is non-trivial. Full anchoring prevents learning, but freeing the new weights destabilizes the policy.

## What's Running

### original_repro_a — Run original scripts directly (PID 723811)
- **Purpose**: Definitive test — if original scripts still produce ~25.5%, variance is the issue. Uses ExpGEnv/ExpHEnv classes directly, two-phase save/load (resets optimizer).
- ExpG (1M) → save → load → ExpH (1.5M) = 2.5M total
- Started: 2026-11-02, ~10-15 hours expected

### faithful_seed{1,2,3} — Multi-seed faithful reproductions (PIDs 723812-723814)
- Same as scratch_faithful_a but with explicit random seeds (1, 2, 3)
- If any hits ~25%, it's just RL variance. If none do, something deeper is off.
- 2.5M steps each, ~10-15 hours expected

### finetune_corrected_a — Fine-tune baseline with correct hyperparams (PID 723816)
- **Fastest path to results**: Fine-tune existing 25.5% baseline with random obs + CORRECTED settings
- Reward pool (3 dicts), speed_coeff=0.5, no seeding, L2 anchor(0.5)
- 350K steps, ~3-4 hours expected

## Completed Experiments

| Experiment | Strategy | Pass Rate | Delta | Key Finding |
|-----------|----------|-----------|-------|-------------|
| fixed_b | focused + broadening, det obstacles | 26.8% | +60 | First positive result |
| progressive_a | rehearsal + progressive ramp | 19.3% | -164 | Rehearsal fails |
| progressive_d | rehearsal, no broadening | 12.1% | -392 | Narrow overfitting |
| progressive_e | rehearsal (RNG fixed) | 3.0% | worst | Rehearsal confirmed bad |
| **anchored_a** | **L2 anchor(0.5), det obs** | **27.1%** | **+82** | **Best result (memorization)** |
| anchored_b | checkpoint analysis (36 ckpts × 2 seeds) | — | — | Train-val divergence |
| anchored_c | anchor_coef=1.0 | 25.5% | +0 | Too tight, no learning |
| anchored_d | anchor_coef=0.25 | 27.1% | +50 | Less effective than 0.5 |
| anchored_e | 100% random obstacles | 25.2% | -16 | Can't learn from random (13D) |
| anchored_f | 70/30 det/random mix | 25.2% | -6 | Even 30% random kills it |
| anchored_g | 1.2M steps, random, easy→hard | 25.1% | -18 | More time doesn't help (13D) |
| augmented_a | 15D obs, from scratch, 1M steps | 17.2% | N/A | Below baseline — not enough training |
| augmented_ft_a | 15D fine-tune, full anchor | 25.2% | -14 | Anchor blocks new feature learning |
| augmented_ft_b | 15D fine-tune, selective anchor | 18.5% | -218 | Free dims → catastrophic forgetting |
| multi_seed_a | K=5 seeds, anchored fine-tune | 14.8% | -348 | Multi-seed + anchor = worse than baseline |
| scratch_random_a | From scratch, random obs, 5M steps | 13.1% | -376 | **WRONG HYPERPARAMS** — speed_coeff=1.5 caused std blowup |
| scratch_faithful_a | Faithful repro (correct params), 2.5M | 13.6% | -358 | Correct params, std converged (~3.55), still underperforms — RL variance? |

### Critical Discovery (2026-11-01)
The original baseline (`ppo_exph_final.zip`) was trained with **random obstacles from day one** (no seed passed to CarlosGymEnv). It reached 25.5% in 2.5M steps. Our from-scratch experiments failed because of wrong hyperparameters:
1. **speed_reward_coeff=1.5** (original: 0.5→0.8) — caused action std blowup to 15+ (should be ~3.5)
2. **Fixed reward** (original: pool of 3, including collision=-50) — weak collision penalty
3. **Seeding bug** — `random.seed()` in env reset corrupted global RNG
4. **Wrong obstacle pools** — we used [4-10], original used even-only [4,6,8,10]

`scratch_faithful_a` is the corrected reproduction matching original training exactly.

## Key Files

```
~/CARLoS/
├── models/ppo_exph_final.zip              # Baseline model (13D)
├── pipeline_runs/
│   ├── anchored_ppo.py                    # AnchoredPPO class (L2 + KL)
│   ├── selective_anchored_ppo.py          # SelectiveAnchoredPPO (free input dims)
│   ├── run_anchored.py                    # Training script (det obstacles)
│   ├── run_anchored_randomobs.py          # Training script (random obstacles)
│   ├── run_anchored_mixedobs.py           # Training script (mixed obstacles)
│   ├── run_augmented_baseline.py          # 15D from-scratch training
│   ├── run_augmented_finetune.py          # 15D fine-tune, full anchor
│   ├── run_augmented_finetune_selective.py # 15D fine-tune, selective anchor
│   ├── run_checkpoint_analysis.py         # Fine-grained checkpoint eval
│   ├── run_fixed_reward.py                # Original training script
│   ├── anchored_a/                        # BEST RESULT (+82 mph)
│   ├── anchored_b/checkpoint_evals/       # Per-checkpoint eval data
│   ├── augmented_ft_a/                    # 15D fine-tune full anchor (-14 mph)
│   ├── augmented_ft_b/                    # 15D fine-tune selective (-218 mph)
│   └── fixed_b/                           # Previous best (+60 mph)
├── rlagent/
│   ├── carlos_gym_env.py                  # Core env
│   └── run_sembas_scan.py                 # SEMBAS evaluator
└── .env                                   # API keys — NEVER COMMIT
```

~/SEMBAS-Paper/
├── template.tex                           # ACM sigconf paper draft
└── references.bib                         # Bibliography

## Security

- `.env` contains `ANTHROPIC_API_KEY` — NEVER commit
- `.gitignore` excludes: `.env`, `.venv/`, `pipeline_runs/`, `poster/*.png`, `poster/*.pdf`
