from collections import deque
from typing import Callable
import logging
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from src.plant.params import ReactorParams
from src.plant.kinetics import reactor_odes, compute_quality_outputs
from src.estimator.jacobian import compute_numerical_jacobian

logger = logging.getLogger(__name__)


class MultiRateEKF:
    """
    Continuous-Discrete Multi-Rate Extended Kalman Filter (CD-EKF) for the
    continuous MMA polymerization CSTR.

    Fuses:
      1. Nonlinear process dynamics (pure first-principles ODEs or Hybrid ODE + SciML)
      2. Fast (1-second) noisy primary sensors: T_meas, Tj_meas
      3. Slow, dead-time delayed (20-minute) lab quality assay: Mn_lab
    """

    STATE_DIM = 6
    INPUT_DIM = 3

    def __init__(
        self,
        params: ReactorParams,
        x0: np.ndarray,
        P0: np.ndarray,
        Q: np.ndarray,
        rhs_fn: Callable[[float, np.ndarray, np.ndarray, ReactorParams], np.ndarray] = reactor_odes,
    ):
        if not isinstance(params, ReactorParams):
            raise TypeError(f"Expected ReactorParams instance, got {type(params).__name__}")

        self.params = params
        self.rhs_fn = rhs_fn

        self.x = self._validate_vector(x0, self.STATE_DIM, "x0").copy()
        self.P = self._validate_matrix(P0, self.STATE_DIM, "P0").copy()
        self.Q = self._validate_matrix(Q, self.STATE_DIM, "Q").copy()

        self.t = 0.0
        self.step_count = 0

        # Measurement covariance for fast temperature sensors [T_meas, Tj_meas]
        self.R_fast = np.diag([params.sigma_T**2, params.sigma_Tj**2])

        # Constant observation matrix H_fast (2x6) mapping states [2, 3] -> [T, Tj]
        self.H_fast = np.zeros((2, self.STATE_DIM), dtype=float)
        self.H_fast[0, 2] = 1.0
        self.H_fast[1, 3] = 1.0

        # Ring buffer for Sample-State Recalculation of the delayed lab assay. Entry i holds the posterior
        # (x, P) after step i plus the inputs/measurements used to reach it, so the filter can be rolled back
        # to the lab sampling instant, corrected there, and re-run forward to the present.
        self._history: deque[dict] = deque(maxlen=params.lab_sample_interval_s + 1)
        # Seed entry for the initial state; no input or measurement produced it
        self._history.append({"x": self.x.copy(), "P": self.P.copy(), "u": None, "T": np.nan, "Tj": np.nan, "dt": 0.0})

    @staticmethod
    def _validate_vector(vec: np.ndarray, dim: int, name: str) -> np.ndarray:
        """Return vec as a float array after checking its shape and that it is finite."""
        arr = np.asarray(vec, dtype=float)
        if arr.shape != (dim,):
            raise ValueError(f"{name} must have shape ({dim},), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains NaN or Inf values.")
        return arr

    @staticmethod
    def _validate_matrix(mat: np.ndarray, dim: int, name: str) -> np.ndarray:
        """Return mat as a float array after checking it is dim x dim and finite."""
        arr = np.asarray(mat, dtype=float)
        if arr.shape != (dim, dim):
            raise ValueError(f"{name} must have shape ({dim}, {dim}), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains NaN or Inf values.")
        return arr


    def _joseph_covariance_update(
        self,
        P_prior: np.ndarray,
        K: np.ndarray,
        H: np.ndarray,
        R: np.ndarray,
    ) -> np.ndarray:
        """Joseph-form covariance update guaranteeing symmetry and positive semi-definiteness."""
        I_KH = np.eye(self.STATE_DIM) - K @ H
        P_post = I_KH @ P_prior @ I_KH.T + K @ R @ K.T
        return 0.5 * (P_post + P_post.T)

    def predict(self, u: np.ndarray, dt: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """
        EKF Time Update (t_{k-1} -> t_k):
          1. Propagate state mean via stiff BDF ODE integration
          2. Linearize dynamics via central finite-difference Jacobian A_k
          3. Propagate error covariance P_{k|k-1} = F_k P_{k-1|k-1} F_k^T + Q
        """
        if dt <= 0.0:
            raise ValueError(f"Time step dt must be strictly positive, got {dt}")
        u_arr = self._validate_vector(u, self.INPUT_DIM, "u")

        t_next = self.t + dt

        sol = solve_ivp(
            fun=self.rhs_fn,
            t_span=(self.t, t_next),
            y0=self.x,
            args=(u_arr, self.params),
            method="BDF",
            rtol=1e-6,
            atol=1e-8,
        )

        if not sol.success or sol.y.shape == 0:
            raise RuntimeError(f"EKF predict ODE solver failed at t={self.t:.1f}s: {sol.message}")

        x_prior = self._clamp_physical_states(sol.y[:, -1])

        # Compute continuous-time Jacobian A_k = df/dx and discretize F_k = I + A_k * dt
        A_k = compute_numerical_jacobian(
            rhs_fn=self.rhs_fn,
            x=self.x,  # linearise at the start-of-step state, not x_prior
            u=u_arr,
            params=self.params,
            t=self.t,
        )
        # Exact discretisation: I + A*dt is unstable once |lambda|*dt > 2 (k_d ~ 55-75 1/s at ~540 K)
        F_k = expm(A_k * dt)

        P_prior = F_k @ self.P @ F_k.T + self.Q
        P_prior = 0.5 * (P_prior + P_prior.T)

        self.x = x_prior
        self.P = P_prior
        self.t = t_next
        self.step_count += 1

        return self.x.copy(), self.P.copy()

    def update_fast_sensors(
        self,
        T_meas: float,
        Tj_meas: float,
        reject_faulty: bool = False,
    ) -> dict[str, float]:
        """
        EKF Measurement Update for 1-second primary sensors [T_meas, Tj_meas].
        Returns innovation vector and Normalized Innovation Squared (NIS) statistic.
        """
        if not (np.isfinite(T_meas) and np.isfinite(Tj_meas)):
            logger.warning("Non-finite fast sensor reading at t=%.1fs; skipping update.", self.t)
            return {"nis_fast": np.nan, "innov_T": np.nan, "innov_Tj": np.nan, "fast_accepted": 0.0}

        y_fast = np.array([T_meas, Tj_meas], dtype=float)
        y_pred = self.H_fast @ self.x
        innov = y_fast - y_pred

        S_fast = self.H_fast @ self.P @ self.H_fast.T + self.R_fast
        S_inv = np.linalg.inv(S_fast)
        nis_fast = float(innov.T @ S_inv @ innov)

        # Gated sample: report the statistics but leave the state and covariance alone
        if reject_faulty:
            return {
                "nis_fast": nis_fast,
                "innov_T": float(innov[0]),
                "innov_Tj": float(innov[1]),
                "fast_accepted": 0.0,
            }

        K_fast = self.P @ self.H_fast.T @ S_inv
        self.x = self._clamp_physical_states(self.x + K_fast @ innov)
        self.P = self._joseph_covariance_update(self.P, K_fast, self.H_fast, self.R_fast)

        return {
            "nis_fast": nis_fast,
            "innov_T": float(innov[0]),
            "innov_Tj": float(innov[1]),
            "fast_accepted": 1.0,
        }

    
    def step(
        self,
        u: np.ndarray,
        T_meas: float,
        Tj_meas: float,
        Mn_lab: float = np.nan,
        dt: float = 1.0,
        reject_fast_fault: bool = False,
        fault_watchdog=None,
    ) -> dict[str, float]:
        """Execute one complete Predict -> Fast Update -> Delayed Lab Update cycle."""
        self.predict(u=u, dt=dt)
        fast_diag = self.update_fast_sensors(
            T_meas=T_meas, Tj_meas=Tj_meas, reject_faulty=reject_fast_fault
        )
        # Record posterior + the data that produced it (needed to replay after a delayed lab update)
        self._history.append({"x": self.x.copy(), "P": self.P.copy(), "u": np.asarray(u, float).copy(),
                              "T": np.nan if reject_fast_fault else T_meas,
                              "Tj": np.nan if reject_fast_fault else Tj_meas, "dt": dt})
        lab_diag = self.update_lab_assay(Mn_lab=Mn_lab)

        quality_est = compute_quality_outputs(x=self.x, u=u, params=self.params)
        C_m_est, C_i_est, T_est, Tj_est, mu_0_est, mu_1_est = self.x

        return {
            "time_s": float(self.t),
            "C_m_est": float(C_m_est),
            "C_i_est": float(C_i_est),
            "T_est": float(T_est),
            "Tj_est": float(Tj_est),
            "mu_0_est": float(mu_0_est),
            "mu_1_est": float(mu_1_est),
            "X_m_est": quality_est["X_m"],
            "M_n_est": quality_est["M_n"],
            "M_n_std": float(self._estimate_mn_std()),
            **fast_diag,
            **lab_diag,
        }

    # Physically valid bounds for MMA polymerization states:
    # [C_m, C_i, T, T_j, mu_0, mu_1]
    MIN_MU0 = 1e-6  # Prevents 1/mu_0 singularity; operating mu_0 is ~5e-3, so this floor is never active normally

    def _clamp_physical_states(self, x_vec: np.ndarray) -> np.ndarray:
        """Enforce physical non-negativity and numerical conditioning bounds on all 6 states."""
        x_clamped = x_vec.copy()
        x_clamped[0] = np.clip(x_clamped[0], 0.0, self.params.C_m_in)        # C_m [kmol/m^3] (cannot exceed feed)
        x_clamped[1] = np.clip(x_clamped[1], 0.0, self.params.C_i_in)        # C_i [kmol/m^3] (cannot exceed feed)
        x_clamped[2] = np.clip(x_clamped[2], 250.0, 600.0)                   # T [K]
        x_clamped[3] = np.clip(x_clamped[3], 250.0, 600.0)                   # T_j [K]
        x_clamped[4] = max(self.MIN_MU0, x_clamped[4])                       # mu_0 [kmol/m^3]
        x_clamped[5] = max(0.0, x_clamped[5])                                # mu_1 [kmol/m^3]
        return x_clamped

    def update_lab_assay(self, Mn_lab: float) -> dict[str, float]:
        """
        Delayed lab assay update by Sample-State Recalculation.

        Mn_lab arriving now was sampled `lab_sample_interval_s` steps ago. The filter is rolled back to the
        posterior stored at that instant, the standard EKF update with h(x) = M_m * mu_1 / mu_0 is applied
        there (H and P consistent with each other), and the stored inputs and T/Tj measurements are replayed
        forward to the present. This replaces the previous shortcut, which evaluated H at the old state but
        used the *current* P, ignoring the cross-covariance between the two instants.
        """
        if np.isnan(Mn_lab) or not np.isfinite(Mn_lab) or Mn_lab <= 0.0:
            return {"innov_Mn": np.nan, "lab_updated": 0.0}

        interval = self.params.lab_sample_interval_s
        if len(self._history) <= interval:
            logger.warning("Lab sample at t=%.1fs older than stored history; skipping.", self.t)
            return {"innov_Mn": np.nan, "lab_updated": 0.0}

        hist = list(self._history)          # hist[-1] = current step, hist[0] = sampling instant
        x_s, P_s = hist[0]["x"].copy(), hist[0]["P"].copy()

        # Measurement model h(x) = M_m * mu_1 / mu_0, linearised at the sample-time state
        mu_0_s = max(x_s[4], self.MIN_MU0)
        mu_1_s = max(x_s[5], 0.0)
        innov_Mn = float(Mn_lab - self.params.M_m * mu_1_s / mu_0_s)

        H_lab = np.zeros((1, self.STATE_DIM), dtype=float)
        H_lab[0, 4] = -self.params.M_m * mu_1_s / mu_0_s**2
        H_lab[0, 5] = self.params.M_m / mu_0_s
        R_lab = np.array([[(self.params.sigma_Mn_rel * Mn_lab) ** 2]], dtype=float)

        S_lab = float((H_lab @ P_s @ H_lab.T + R_lab)[0, 0])
        if S_lab <= 0.0 or not np.isfinite(S_lab):
            logger.warning("Ill-conditioned lab innovation covariance at t=%.1fs; skipping lab update.", self.t)
            return {"innov_Mn": innov_Mn, "lab_updated": 0.0}

        K_lab = (P_s @ H_lab.T) / S_lab
        x_s = self._clamp_physical_states(x_s + K_lab[:, 0] * innov_Mn)
        P_s = self._joseph_covariance_update(P_s, K_lab, H_lab, R_lab)

        # Replay the filter from the sampling instant to now with the corrected sample state
        t_now, n_now = self.t, self.step_count
        self.x, self.P = x_s, P_s
        # Rewind the clock so the replayed predict() calls land back on t_now
        self.t = t_now - sum(h["dt"] for h in hist[1:])
        new_hist = [{**hist[0], "x": x_s.copy(), "P": P_s.copy()}]
        for h in hist[1:]:
            self.predict(u=h["u"], dt=h["dt"])
            # Steps whose fast update was rejected stay rejected in the replay
            if np.isfinite(h["T"]) and np.isfinite(h["Tj"]):
                self.update_fast_sensors(T_meas=h["T"], Tj_meas=h["Tj"])
            new_hist.append({**h, "x": self.x.copy(), "P": self.P.copy()})
        self.t, self.step_count = t_now, n_now
        self._history.clear()
        self._history.extend(new_hist)

        return {"innov_Mn": innov_Mn, "lab_updated": 1.0}

    def _estimate_mn_std(self) -> float:
        """First-order uncertainty propagation (1-sigma confidence band) for M_n."""
        mu_0 = max(self.x[4], self.MIN_MU0)
        mu_1 = max(self.x[5], 0.0)
        H_lab = np.zeros((1, self.STATE_DIM), dtype=float)
        H_lab[0, 4] = -self.params.M_m * (mu_1 / (mu_0**2))
        H_lab[0, 5] = self.params.M_m / mu_0
        var_mn = float((H_lab @ self.P @ H_lab.T)[0, 0])
        return float(np.sqrt(max(var_mn, 0.0)))

    


# Default EKF tuning for the pure first-principles baseline (tuned on the TRAIN set only).
# Standard deviations, state order [C_m, C_i, T, T_j, mu_0, mu_1]:
#  - P0: initial guess is the *nominal-model* steady state, which is ~0.25 below the true conversion
#        (that gap is the unmodelled gel effect), so C_m / mu_0 / mu_1 start with wide uncertainty.
#  - Q:  plant process noise plus an allowance for nominal-model mismatch on the slow states.
FP_EKF_P0_STD = np.array([1.5, 3e-3, 1.0, 1.0, 2e-3, 1.5])
FP_EKF_Q_STD = np.array([1e-4, 1e-6, 0.3, 0.02, 2e-6, 2e-3])  # large T term absorbs gel-effect heat mismatch
# (small C_m/C_i terms stop the filter from "explaining" the extra heat by moving C_m the wrong way)


def run_fp_ekf_baseline(
    data_csv: str = "data/raw/mma_plant_test.csv",
    output_csv: str | None = "data/processed/fp_ekf_baseline.csv",
    p0_std: np.ndarray | None = None,
    q_std: np.ndarray | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Run the Pure First-Principles EKF (gel effect disabled) on virtual plant data
    to establish our mechanistic baseline and save results for benchmarking.
    """
    from pathlib import Path
    from src.plant.simulator import find_steady_state

    df = pd.read_csv(data_csv)
    nominal_params = ReactorParams(enable_gel_effect=False)

    # Initial estimate: what an engineer would know without the true plant -> steady state of the
    # *nominal* (gel-free) model at the first recorded inputs, with T and T_j taken from the sensors.
    u0 = df[["F_m", "F_i", "T_cw0"]].iloc[0].to_numpy(dtype=float)
    x0_est = find_steady_state(nominal_params, u=u0)
    x0_est[2] = df["T_meas"].iloc[0]
    x0_est[3] = df["Tj_meas"].iloc[0]

    P0 = np.diag((FP_EKF_P0_STD if p0_std is None else np.asarray(p0_std, float)) ** 2)
    Q = np.diag((FP_EKF_Q_STD if q_std is None else np.asarray(q_std, float)) ** 2)

    ekf = MultiRateEKF(params=nominal_params, x0=x0_est, P0=P0, Q=Q, rhs_fn=reactor_odes)

    results = []
    for row in df.itertuples(index=False):
        u_k = np.array([row.F_m, row.F_i, row.T_cw0], dtype=float)
        est = ekf.step(
            u=u_k,
            T_meas=row.T_meas,
            Tj_meas=row.Tj_meas,
            Mn_lab=row.Mn_lab,
            dt=1.0,
        )
        results.append(est)

    est_df = pd.DataFrame(results)
    merged = pd.concat([df, est_df.drop(columns=["time_s"])], axis=1)

    rmse_mn = np.sqrt(np.mean((merged["M_n_true"] - merged["M_n_est"]) ** 2))
    rmse_xm = np.sqrt(np.mean((merged["X_m_true"] - merged["X_m_est"]) ** 2))
    if verbose:
        print(f"Pure First-Principles EKF Baseline -> RMSE(M_n): {rmse_mn:,.1f} kg/kmol | RMSE(X_m): {rmse_xm:.4f}")

    if output_csv:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(out_path, index=False)
        print(f"Saved Pure FP EKF baseline predictions to {out_path}")

    return merged



if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run_fp_ekf_baseline(
        data_csv="data/raw/mma_plant_test.csv",
        output_csv="data/processed/fp_ekf_baseline.csv",
    )
