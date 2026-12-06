from scipy.integrate import OdeSolver
from src.plant.kinetics import reactor_odes, compute_quality_outputs
from collections import deque
from pathlib import Path
import logging
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from src.plant.params import ReactorParams


logger = logging.getLogger(__name__)


class PolymerizationPlant:
    """
    Simulink-style dynamic block for the continuous MMA polymerization CSTR.

    Generates:
      1. Exact ground-truth states and quality metrics (X_m_true, M_n_true)
      2. Fast (1-second) noisy primary sensor measurements (T_meas, Tj_meas)
      3. Slow, delayed (20-minute) offline lab quality assays (Mn_lab)
    """

    STATE_DIM = 6
    INPUT_DIM = 3
    # Per-second process-noise std devs for [C_m, C_i, T, T_j, mu_0, mu_1]
    PROCESS_STD = np.array([5e-4, 2e-6, 0.02, 0.01, 5e-8, 5e-4])

    def __init__(self, params: ReactorParams, x0: np.ndarray, seed: int = 42):
        if not isinstance(params, ReactorParams):
            raise TypeError(f"Expected ReactorParams instance, got {type(params).__name__}")

        x0_arr = np.asarray(x0, dtype=float)
        if x0_arr.shape != (self.STATE_DIM,):
            raise ValueError(
                f"Initial state x0 must have shape ({self.STATE_DIM},), got {x0_arr.shape}")
        if not np.all(np.isfinite(x0_arr)):
            raise ValueError("Initial state x0 contains NaN or Inf values.")
        if np.any(x0_arr < 0.0):
            raise ValueError(f"Initial state x0 must be non-negative, got {x0_arr}")

        self.params = params
        self.x = x0_arr.copy()
        self.t = 0.0
        self.step_count = 0
        self.rng = np.random.default_rng(seed)

        # Ring buffer to hold historical true M_n values for realistic lab analysis dead-time
        self._mn_history: deque[float] = deque(maxlen=params.lab_sample_interval_s + 1)

    def step(self, u: np.ndarray, dt: float = 1.0) -> dict[str, float]:
        """Advance the reactor state forward by dt seconds under input u = [F_m, F_i, T_cw0]."""
        if dt <= 0.0:
            raise ValueError(f"Time step dt must be strictly positive, got {dt}")

        u_arr = np.asarray(u, dtype=float)
        if u_arr.shape != (self.INPUT_DIM,):
            raise ValueError(
                f"Input vector u must have shape ({self.INPUT_DIM},), got {u_arr.shape}"
            )
        if not np.all(np.isfinite(u_arr)) or np.any(u_arr <= 0.0):
            raise ValueError(f"Input vector u must contain strictly positive finite values, got {u_arr}")

        t_next = self.t + dt

        try:
            sol = solve_ivp(
                fun=reactor_odes,
                t_span=(self.t, t_next),
                y0=self.x,
                args=(u_arr, self.params),
                method="BDF",
                rtol=1e-6,
                atol=1e-8,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Unexpected integration exception at t={self.t:.1f}s: {exc}") from exc

        if not sol.success or sol.y.shape == 0:
            raise RuntimeError(
                f"BDF ODE solver failed to converge at t={self.t:.1f}s: {sol.message}")

        x_next = sol.y[:, -1]

        # Additive process noise, scaled to the new operating point (residence time ~1.5 h).
        # Old values (C_i: 1e-4/s, i.e. ~50% of C_i ~ 0.01 kmol/m^3 after a few minutes) swamped the slow states.
        x_next = x_next + self.rng.normal(0.0, self.PROCESS_STD)

        if not np.all(np.isfinite(x_next)):
            raise FloatingPointError(
                f"Non-finite state encountered at t={t_next:.1f}s: {x_next}")

        # Guard against microscopic negative numerical overshoot in concentrations/moments
        x_next[0] = max(0.0, x_next[0])  # C_m
        x_next[1] = max(0.0, x_next[1])  # C_i
        x_next[4] = max(0.0, x_next[4])  # mu_0
        x_next[5] = max(0.0, x_next[5])  # mu_1

        self.x = x_next
        self.t = t_next
        self.step_count += 1

        # 1. Compute exact unmeasured ground-truth quality indicators
        quality = compute_quality_outputs(x=self.x, u=u_arr, params=self.params)
        X_m_true = quality["X_m"]
        M_n_true = quality["M_n"]
        self._mn_history.append(M_n_true)

        # 2. Simulate fast (1-second) noisy primary sensors
        C_m, C_i, T_true, T_j_true, mu_0, mu_1 = self.x
        T_meas = T_true + self.rng.normal(0.0, self.params.sigma_T)
        Tj_meas = T_j_true + self.rng.normal(0.0, self.params.sigma_Tj)

        # 3. Simulate delayed, sparse offline lab assay (arrives every lab_sample_interval_s)
        interval = self.params.lab_sample_interval_s
        # _mn_history[0] is the true M_n from one full interval ago, i.e. when the sample was drawn
        if self.step_count % interval == 0 and len(self._mn_history) > interval:
            delayed_true_mn = self._mn_history[0]
            Mn_lab = delayed_true_mn * (1.0 + self.rng.normal(0.0, self.params.sigma_Mn_rel))
        else:
            Mn_lab = np.nan

        return {
            "time_s": float(self.t),
            # Inputs
            "F_m": float(u_arr[0]),
            "F_i": float(u_arr[1]),
            "T_cw0": float(u_arr[2]),
            # Ground-truth states & quality (hidden from soft sensor during operation)
            "C_m_true": float(C_m),
            "C_i_true": float(C_i),
            "T_true": float(T_true),
            "Tj_true": float(T_j_true),
            "mu_0_true": float(mu_0),
            "mu_1_true": float(mu_1),
            "X_m_true": float(X_m_true),
            "M_n_true": float(M_n_true),
            # Fast 1-second noisy primary sensors
            "T_meas": float(T_meas),
            "Tj_meas": float(Tj_meas),
            # Delayed offline lab sample
            "Mn_lab": float(Mn_lab),
        }


def find_steady_state(params: ReactorParams, u: np.ndarray | None = None, x_guess: np.ndarray | None = None,
                      n_residence_times: float = 30.0) -> np.ndarray:
    """Noise-free steady state of reactor_odes at input u (default: nominal), found by long BDF integration.

    Used to start the plant (and the EKF, with the nominal model) at a consistent operating point instead of
    the old arbitrary x0, whose very low C_i made every run start with a long initiator build-up transient.
    """
    if u is None:
        u = np.array([params.F_m_nom, params.F_i_nom, params.T_cw0], dtype=float)
    if x_guess is None:
        C_m_feed = params.F_m_nom * params.C_m_in / (params.F_m_nom + params.F_i_nom)
        x_guess = np.array([0.6 * C_m_feed, 0.01, 360.0, 350.0, 5e-3, 3.0], dtype=float)
    tau = params.V / (u[0] + u[1])
    sol = solve_ivp(reactor_odes, (0.0, n_residence_times * tau), x_guess, args=(np.asarray(u, float), params),
                    method="BDF", rtol=1e-9, atol=1e-12)
    if not sol.success:
        raise RuntimeError(f"Steady-state search failed: {sol.message}")
    x_ss = sol.y[:, -1]
    rhs = reactor_odes(0.0, x_ss, np.asarray(u, float), params)
    # Residual scaled by tau and state size: close to zero means the states have settled
    if np.max(np.abs(rhs * tau / np.maximum(np.abs(x_ss), 1e-12))) > 1e-4:
        raise RuntimeError("Steady state not reached; operating point may be oscillatory/unstable.")
    return x_ss


def generate_rich_input_profile(total_seconds: int,params: ReactorParams, seed: int = 42,) -> np.ndarray:
    """
    Create a multi-regime plant operating schedule u(t) = [F_m, F_i, T_cw0]:
      - Phase 1 (0 - 30 min): Nominal steady-state settling
      - Phase 2 (30 - 90 min): +30% step increase in initiator flow F_i (triggers gel effect)
      - Phase 3 (90 - 150 min): -20% drop in F_i + gradual +4.5 K cooling-water drift
      - Phase 4 (150+ min): Sinusoidal monomer feed fluctuations
    """
    if total_seconds <= 0:
        raise ValueError(f"total_seconds must be positive, got {total_seconds}")

    rng = np.random.default_rng(seed)
    u_profile = np.zeros((total_seconds, PolymerizationPlant.INPUT_DIM), dtype=float)

    # Small multiplicative jitter on the feeds so the inputs are never perfectly flat
    for k in range(total_seconds):
        F_m = params.F_m_nom * (1.0 + rng.normal(0.0, 0.005))
        F_i = params.F_i_nom * (1.0 + rng.normal(0.0, 0.005))
        T_cw0 = params.T_cw0

        if 1800 <= k < 5400:
            F_i *= 1.30
        elif 5400 <= k < 9000:
            F_i *= 0.80
            ramp_progress = (k - 5400) / (9000 - 5400)
            T_cw0 += 4.5 * ramp_progress
        elif k >= 9000:
            F_m *= 1.0 + 0.08 * np.sin(2.0 * np.pi * (k - 9000) / 1800.0)
            T_cw0 += 1.5

        u_profile[k] = [F_m, F_i, T_cw0]

    return u_profile


def run_simulation(total_seconds: int = 14400,enable_gel_effect: bool = True,seed: int = 42,output_csv: str | Path | None = "data/raw/mma_plant_train.csv",
) -> pd.DataFrame:
    """Run the full virtual plant simulation and optionally save results to CSV."""
    params = ReactorParams(enable_gel_effect=enable_gel_effect)
    # Start at the true plant's nominal steady state (Phase 1 = steady operation)
    x0 = find_steady_state(params)

    plant = PolymerizationPlant(params=params, x0=x0, seed=seed)
    u_profile = generate_rich_input_profile(total_seconds=total_seconds, params=params, seed=seed)

    records: list[dict[str, float]] = []
    for k in range(total_seconds):
        records.append(plant.step(u=u_profile[k], dt=1.0))

    df = pd.DataFrame(records)

    if output_csv is not None:
        out_path = Path(output_csv)
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(out_path, index=False)
            logger.info("Saved %d rows (%.1f hrs) to %s", len(df), total_seconds / 3600.0, out_path)
        except OSError as exc:
            raise OSError(f"Failed to write simulation CSV to {out_path}: {exc}") from exc

    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    df_train = run_simulation(total_seconds=14400,enable_gel_effect=True, seed=42,output_csv="data/raw/mma_plant_train.csv",)

    df_test = run_simulation(
        total_seconds=7200,
        enable_gel_effect=True,
        seed=99,
        output_csv="data/raw/mma_plant_test.csv",
    )

    print("\n--- Training Run Summary ---")
    print(f"Reactor Temp (T_true):   {df_train['T_true'].min():.2f} K -> {df_train['T_true'].max():.2f} K")
    print(f"Conversion (X_m_true):   {df_train['X_m_true'].min():.3f} -> {df_train['X_m_true'].max():.3f}")
    print(f"Mol. Weight (M_n_true):  {df_train['M_n_true'].min():.0f} -> {df_train['M_n_true'].max():.0f} kg/kmol")
    print(f"Lab Samples Collected:   {df_train['Mn_lab'].notna().sum()} assays")
