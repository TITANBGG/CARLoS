"""
sembas_evaluator.py — Deterministic black-box evaluator for SEMBAS.

SEMBAS sends n-dimensional scenario vectors and needs a callable that maps
each vector to a binary PASS/FAIL label, returning the same label every time
for the same input.  This module wraps CarlosGymEnv + a pre-trained SB3 PPO
policy into exactly that interface.

Determinism strategy
--------------------
CarlosGymEnv is non-deterministic by default because:
  1. __init__ places obstacles at random lateral offsets (uses random/np.random).
  2. reset() calls sim_random_reset(), which draws longitude, latitude,
     dir_angle_offset, and initial speed from random/np.random.

We achieve determinism by:
  1. Deriving a per-scenario seed from (master_seed, lane_width, num_obstacles)
     so each unique scenario configuration gets a unique but reproducible RNG
     state for obstacle placement and spawn position.  This avoids the
     pathological case where a single master seed produces obstacle layouts
     that consistently cause failures across all grid cells.
  2. Passing the per-scenario seed to CarlosGymEnv.__init__ and env.reset().
  3. Explicitly overriding vehicle.speed_fps after reset — sim_random_reset()
     draws a random speed even with a fixed seed; pinning speed independently
     makes it an orthogonal axis of the scenario space.

Usage
-----
    evaluator = ScenarioEvaluator("checkpoints/ppo_Stage3_Hard_282272_steps")
    result = evaluator.evaluate(lane_width_ft=12, num_obstacles=6,
                                initial_speed_mph=30)  # True = PASS
    result = evaluator.evaluate_vector(np.array([0.5, 0.5, 0.3]))  # normalised
"""

import json
import os
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO

from rlagent.carlos_gym_env import CarlosGymEnv
from rlagent.speed_proportional_steering import SpeedProportionalSteeringEnv


# =============================================================================
# SpeedAwareEnv — extends the 12D sensor observation with normalised vehicle
# speed.  Required when evaluating SAC checkpoints from train_sac_speed_obs.py,
# which were trained on a 13D observation.  Use speed_aware=True in
# ScenarioEvaluator.__init__() to activate this wrapper.
# =============================================================================

_MAX_SPEED_MPH = 75.0


class SpeedAwareEnv(gym.ObservationWrapper):
    """Extends 12D sensor observation with normalised vehicle speed (→ 13D)."""

    def __init__(self, env):
        super().__init__(env)
        orig = env.observation_space
        low = np.append(orig.low, 0.0)
        high = np.append(orig.high, 1.0)
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

    def observation(self, obs):
        speed_norm = min(
            self.env.unwrapped.vehicle.speed_mph / _MAX_SPEED_MPH, 1.0
        )
        return np.append(obs, speed_norm).astype(np.float32)


class ExtendedNormSensorEnv(gym.ObservationWrapper):
    """
    Extended sensor range + normalised obs + speed appended (→ 13D).

    Patches sensor_length on every sensor in the array to sensor_length_ft,
    then normalises each reading: obs[i] = raw_dist_ft / sensor_length_ft.
    Appends normalised speed as obs[12].

    Required for evaluating ExpE checkpoints (train_expe_extended_sensors.py).
    """

    def __init__(self, env, sensor_length_ft: float = 300.0):
        super().__init__(env)
        self.sensor_length_ft = sensor_length_ft
        # Patch the sensor array
        for sensor in env.unwrapped.sensor_array.sensors:
            sensor.sensor_length = sensor_length_ft
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(13,), dtype=np.float32
        )

    def observation(self, obs_raw):
        norm = np.array(obs_raw, dtype=np.float32) / self.sensor_length_ft
        speed_norm = float(np.clip(
            self.env.unwrapped.vehicle.speed_mph / _MAX_SPEED_MPH, 0.0, 1.0
        ))
        return np.append(norm, speed_norm).astype(np.float32)


class ScenarioEvaluator:
    """
    Deterministic wrapper around CarlosGymEnv for SEMBAS boundary exploration.

    Each call to evaluate() creates a fresh env, seeds it, fixes the initial
    vehicle speed, runs one full episode with a deterministic policy, and
    returns a binary pass/fail label.  The same (scenario, seed) pair always
    returns the same label.
    """

    def __init__(self, model_path: str, seed: int = 42, algo_class=None,
                 speed_aware: bool = False, sps: bool = False,
                 sensor_length_ft: float = None):
        """
        Parameters
        ----------
        model_path : str
            Path to a pre-trained SB3 checkpoint (.zip).  The .zip extension
            is optional; SB3 appends it automatically if absent.
        seed : int
            Master RNG seed applied at the start of every evaluate() call.
            Changing it shifts all labels uniformly (useful for robustness
            checks) while preserving within-seed determinism.
        algo_class : SB3 algorithm class, optional
            The SB3 algorithm class to use for loading the checkpoint (e.g.
            ``stable_baselines3.PPO``, ``DDPG``, ``SAC``).  Defaults to PPO.
        speed_aware : bool, optional
            If True, wraps CarlosGymEnv with SpeedAwareEnv (13D obs:
            12 sensors + normalised speed).  Required for SAC and ExpD
            checkpoints.  Default: False.
        sensor_length_ft : float, optional
            If set, uses ExtendedNormSensorEnv instead of SpeedAwareEnv.
            Patches each sensor to this range (ft), normalises readings to
            [0,1], and appends normalised speed → 13D obs.  Required for
            ExpE checkpoints (train_expe_extended_sensors.py).
            Overrides speed_aware when set.  Default: None (120 ft, raw).
        """
        self.seed = seed
        self.speed_aware = speed_aware
        self.sps = sps
        self.sensor_length_ft = sensor_length_ft
        if algo_class is None:
            algo_class = PPO

        # Build a representative env so SB3 can validate observation space
        # at checkpoint load time.
        if sensor_length_ft is not None:
            # ExpE: extended sensors + normalised 13D obs
            rep_env = ExtendedNormSensorEnv(CarlosGymEnv(), sensor_length_ft)
            self.model = algo_class.load(model_path, env=rep_env)
        elif speed_aware:
            # ExpD / SAC: plain 12D sensors + speed appended → 13D
            rep_env = SpeedAwareEnv(CarlosGymEnv())
            self.model = algo_class.load(model_path, env=rep_env)
        else:
            # Stage3 / SPS-PPO: plain 12D raw sensors
            self.model = algo_class.load(model_path)
        self.env = None  # evaluate() builds a fresh env per call

    # ──────────────────────────────────────────────────────────────────────
    def evaluate(
        self,
        lane_width_ft: float,
        num_obstacles: float,
        initial_speed_mph: float,
    ) -> bool:
        """
        Run one deterministic episode and return pass/fail.

        A fresh CarlosGymEnv is created for each call so that obstacle layout,
        start position, and speed are all controlled by the caller rather than
        carried over from a previous episode.

        Parameters
        ----------
        lane_width_ft : float
            Lane width in feet.  Rounded to the nearest integer before being
            passed to CarlosGymEnv (the env stores it as an integer).
            Nominal range: [10, 14] ft.
        num_obstacles : float
            Number of static obstacles placed in the lane.  Rounded to the
            nearest integer.  Nominal range: [4, 10].
        initial_speed_mph : float
            Vehicle speed at episode start in mph.  Overrides the random speed
            that sim_random_reset() would otherwise choose.
            Nominal range: [10, 75] mph.

        Returns
        -------
        bool
            True  = PASS: agent survived all max_steps (200) without failure.
            False = FAIL: episode ended early due to collision, lane violation,
                          or vehicle stopping.
        """
        lane_width = int(round(lane_width_ft))
        n_obs = int(round(num_obstacles))

        # Per-scenario seed: mix the master seed with the integer scenario
        # parameters so each (lane_width, n_obs) pair gets a unique but
        # reproducible RNG state.  Using a single master seed for every call
        # can produce obstacle layouts that are pathologically hard for all
        # grid cells simultaneously.
        env_seed = (self.seed * 31337 + lane_width * 997 + n_obs * 101) % (2 ** 31)

        # Create a fresh env.  Passing env_seed= here ensures that the two
        # random.choice() calls inside __init__ (lateral offsets and radii for
        # obstacle placement) are seeded before they execute, making the
        # obstacle layout identical for every call with the same parameters.
        base_env = CarlosGymEnv(
            seed=env_seed,
            lane_width_ft=lane_width,
            num_obstacles=n_obs,
        )

        # Apply observation wrapper based on experiment type.
        if self.sensor_length_ft is not None:
            # ExpE: extended sensors, normalised [0,1] obs, speed appended → 13D
            env = ExtendedNormSensorEnv(base_env, self.sensor_length_ft)
        elif self.speed_aware:
            # ExpD / SAC: raw 12D sensors + speed appended → 13D
            env = SpeedAwareEnv(base_env)
        else:
            # Baseline / SPS-PPO: raw 12D sensors
            env = base_env

        # Wrap with SpeedProportionalSteeringEnv for SPS-trained checkpoints.
        if self.sps:
            env = SpeedProportionalSteeringEnv(env)

        # env.reset() re-seeds random/np.random then calls sim_random_reset(),
        # which draws longitude, latitude, dir_angle_offset, and an initial
        # speed from the RNG.  Same env_seed → identical start pose every time.
        obs, _ = env.reset(seed=env_seed)

        # sim_random_reset() chose a random speed from [10, 75] mph.
        # Override it with the caller-specified speed so that initial_speed
        # is an independent, controllable axis of the scenario space.
        # vehicle.speed_fps is the live attribute read by update_sim_status()
        # on the very first step, so setting it here takes effect immediately.
        # Access via unwrapped so it works both with and without the wrapper.
        env.unwrapped.vehicle.speed_fps = env.unwrapped.vehicle.mph_to_fps(
            float(np.clip(initial_speed_mph, 0.1, 150.0))
        )

        # Run episode.  deterministic=True removes stochastic policy noise so
        # the action sequence is fully determined by the observation sequence,
        # which is itself deterministic given the seeded env state above.
        terminated = truncated = False
        while not (terminated or truncated):
            action, _ = self.model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)

        env.close()

        # terminated = safety event (FAIL); truncated = max_steps reached (PASS)
        return bool(truncated)

    # ──────────────────────────────────────────────────────────────────────
    def evaluate_vector(self, x: np.ndarray) -> bool:
        """
        Evaluate a normalised scenario point from the [0, 1]^3 SEMBAS space.

        SEMBAS operates in a unit hypercube; this method denormalises each
        coordinate to its physical range before calling evaluate().

        Denormalisation mapping
        -----------------------
        x[0] → lane_width_ft  = 10 + x[0] * 4        range [10, 14] ft
        x[1] → num_obstacles  = round(4 + x[1] * 6)  range [4, 10]
        x[2] → initial_speed  = 10 + x[2] * 65       range [10, 75] mph

        Parameters
        ----------
        x : np.ndarray, shape (3,)
            Normalised scenario coordinates, each in [0, 1].

        Returns
        -------
        bool
            True = PASS, False = FAIL (see evaluate()).
        """
        lane_width    = 10.0 + float(x[0]) * 4.0
        num_obstacles = 4.0  + float(x[1]) * 6.0
        speed         = 10.0 + float(x[2]) * 65.0
        return self.evaluate(lane_width, num_obstacles, speed)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Locate the PPO Stage 3 Hard checkpoint relative to this file.
    # Directory layout assumed:
    #   <project_root>/rlagent/sembas_evaluator.py   ← __file__
    #   <project_root>/checkpoints/ppo_Stage3_Hard_282272_steps.zip
    _ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    MODEL_PATH = os.path.join(_ROOT, "checkpoints", "ppo_Stage3_Hard_282272_steps")

    print(f"Loading model: {MODEL_PATH}")
    evaluator = ScenarioEvaluator(MODEL_PATH, seed=42)

    # 3×3×3 grid sweep over the normalised scenario space.
    # Each axis samples [0.0, 0.5, 1.0] → [min, mid, max] of each parameter:
    #   lane_width : 10 ft,  12 ft,  14 ft
    #   num_obs    :  4 obs,  7 obs, 10 obs
    #   speed      : 10 mph, 42.5 mph, 75 mph
    grid = [0.0, 0.5, 1.0]
    labels = []
    json_rows = []

    print(f"\n{'='*65}")
    print(f"{'SEMBAS Grid Sweep  —  3×3×3 normalised scenario space':^65}")
    print(f"{'='*65}")
    print(f"  {'lane_width':>10}  {'obstacles':>9}  {'speed_mph':>9}  {'result':>6}")
    print(f"  {'-'*10}  {'-'*9}  {'-'*9}  {'-'*6}")

    for xi in grid:
        for xj in grid:
            for xk in grid:
                x = np.array([xi, xj, xk])
                label = evaluator.evaluate_vector(x)

                lw = 10.0 + xi * 4.0
                no = round(4.0 + xj * 6.0)
                sp = 10.0 + xk * 65.0
                tag = "PASS" if label else "FAIL"
                labels.append(label)
                json_rows.append({
                    "lane_width": lw,
                    "num_obstacles": no,
                    "speed": sp,
                    "pass": label,
                })

                print(f"  {lw:>8.0f} ft  {no:>7} obs  {sp:>7.1f}     {tag:>6}")

    n_pass  = sum(labels)
    n_total = len(labels)
    print(f"  {'-'*10}  {'-'*9}  {'-'*9}  {'-'*6}")
    print(f"\nSummary: {n_pass}/{n_total} PASS  ({100 * n_pass / n_total:.1f}%)\n")

    # Save results for downstream SEMBAS analysis.
    out_path = os.path.join(_ROOT, "rlagent", "grid_sweep_results.json")
    with open(out_path, "w") as f:
        json.dump(json_rows, f, indent=2)
    print(f"Results saved to {out_path}")
