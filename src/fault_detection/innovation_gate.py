from dataclasses import dataclass
from pathlib import Path
import logging
import numpy as np
import pandas as pd
import torch

from src.plant.params import ReactorParams
from src.plant.simulator import PolymerizationPlant, find_steady_state
from src.estimator.ekf import MultiRateEKF, FP_EKF_P0_STD, FP_EKF_Q_STD
from src.sciml.residual_nn import HybridODEWrapper
from src.sciml.baseline_lstm import BlackBoxLSTM, _build_subsampled_window
from utils.plotting import plot_fault_detection_stress_test

logger = logging.getLogger(__name__)


@dataclass
class FaultStatus:
    """Watchdog verdict for one time step."""
    is_faulty: bool
    fault_type: str
    isolated_sensor: str
    nis_value: float
    ewma_nis: float


class SensorFaultWatchdog:
    """Chi-square innovation watchdog for the two fast temperature transmitters.

    Flags spikes (NIS over the gate for several steps in a row), slow drift (EWMA of NIS plus an
    open-loop thermal reference) and frozen sensors (repeated identical readings), and isolates
    which transmitter is at fault.
    """
    CHI2_THRESHOLD_99 = 9.21034  # chi2, 2 dof, 99 %

    def __init__(
        self,
        nis_threshold: float = 16.0,
        persistence_steps: int = 3,
        ewma_alpha: float = 0.08,
        ewma_threshold: float = 8.5,
        drift_shadow_limit_k: float = 2.2,
        frozen_limit: int = 10,
    ):
        self.nis_threshold = nis_threshold
        self.persistence_steps = persistence_steps
        self.ewma_alpha = ewma_alpha
        self.ewma_threshold = ewma_threshold
        self.drift_shadow_limit_k = drift_shadow_limit_k
        self.frozen_limit = frozen_limit

        # Start the EWMA at the expected NIS for 2 dof rather than at zero
        self.ewma_nis = 2.0
        self._streak = 0
        self._was_faulty = False
        self._last_T: float | None = None
        self._last_Tj: float | None = None
        self._frz_T = 0
        self._frz_Tj = 0
        self._T_shadow: float | None = None

    def update_shadow_reference(self, rhs_fn, x_ref: np.ndarray, u: np.ndarray, params: ReactorParams, dt: float = 1.0) -> None:
        """Advance an open-loop thermal reference T_shadow immune to slow sensor drift."""
        if self._T_shadow is None:
            self._T_shadow = float(x_ref[2])
        # Use the filter's other states but our own T, so a drifting sensor can't drag the reference along
        x_sh = x_ref.copy()
        x_sh[2] = self._T_shadow
        dx = rhs_fn(0.0, x_sh, u, params)
        self._T_shadow = float(self._T_shadow + dx[2] * dt)  # one explicit Euler step

    def evaluate(self, ekf: MultiRateEKF, T_meas: float, Tj_meas: float) -> FaultStatus:
        """Score the latest readings against the filter's prediction and classify any fault."""
        if not (np.isfinite(T_meas) and np.isfinite(Tj_meas)):
            self._was_faulty = True
            return FaultStatus(True, "NON_FINITE", "BOTH", np.nan, self.ewma_nis)

        # Count consecutive identical readings on each channel
        self._frz_T = self._frz_T + 1 if (self._last_T is not None and abs(T_meas - self._last_T) < 1e-10) else 0
        self._frz_Tj = self._frz_Tj + 1 if (self._last_Tj is not None and abs(Tj_meas - self._last_Tj) < 1e-10) else 0
        self._last_T, self._last_Tj = float(T_meas), float(Tj_meas)
        t_frz, tj_frz = self._frz_T >= self.frozen_limit, self._frz_Tj >= self.frozen_limit

        # Innovation and its covariance, computed here so the EKF itself is not touched
        innov = np.array([T_meas, Tj_meas], dtype=float) - (ekf.H_fast @ ekf.x)
        S = ekf.H_fast @ ekf.P @ ekf.H_fast.T + ekf.R_fast
        nis = float(innov.T @ np.linalg.solve(S, innov))
        # Per-channel z-scores, only used to decide which transmitter to blame
        z_T, z_Tj = abs(innov[0]) / np.sqrt(max(S[0, 0], 1e-12)), abs(innov[1]) / np.sqrt(max(S[1, 1], 1e-12))

        # Drift check against the open-loop reference, which the EKF would otherwise absorb
        shadow_err_T = abs(T_meas - self._T_shadow) if self._T_shadow is not None else 0.0
        t_drifting = shadow_err_T > self.drift_shadow_limit_k

        # Isolation: both channels, then each one on its own, else whichever has the larger z-score
        if (z_T > 3.0 and z_Tj > 3.0) or (t_frz and tj_frz):
            iso = "BOTH"
        elif z_T > 3.0 or t_frz or t_drifting:
            iso = "T_meas"
        elif z_Tj > 3.0 or tj_frz:
            iso = "Tj_meas"
        else:
            iso = "T_meas" if z_T >= z_Tj else "Tj_meas"

        # Debounce: the NIS must stay above the gate for persistence_steps samples
        self._streak = self._streak + 1 if nis > self.nis_threshold else 0
        # Reset the EWMA once a fault clears so the old spike doesn't keep it high
        if nis <= self.nis_threshold and not t_drifting and self._was_faulty:
            self.ewma_nis = 2.0

        if self._streak >= self.persistence_steps:
            self._was_faulty = True
            return FaultStatus(True, "SPIKE_NIS", iso, nis, self.ewma_nis)
        if t_frz or tj_frz:
            self._was_faulty = True
            return FaultStatus(True, "FROZEN_SENSOR", iso, nis, self.ewma_nis)

        # Slow drift shows up as a sustained rise in the averaged NIS
        self.ewma_nis = self.ewma_alpha * nis + (1.0 - self.ewma_alpha) * self.ewma_nis
        if self.ewma_nis > self.ewma_threshold or t_drifting:
            self._was_faulty = True
            return FaultStatus(True, "DRIFT_EWMA", iso, nis, self.ewma_nis)

        self._was_faulty = False
        if self._T_shadow is not None:
            # Gently anchor shadow reference only during confirmed healthy operation
            self._T_shadow = 0.995 * self._T_shadow + 0.005 * float(ekf.x[2])
        return FaultStatus(False, "HEALTHY", "NONE", nis, self.ewma_nis)


def generate_grade_transition_run(total_seconds: int = 7200, seed: int = 123) -> pd.DataFrame:
    """Plant run with a grade shift at 25 min (F_i +65 %, T_cw0 +5 K) and a partial step back at 75 min."""
    p = ReactorParams(enable_gel_effect=True)
    u0 = np.array([p.F_m_nom, p.F_i_nom, p.T_cw0], dtype=float)
    plant = PolymerizationPlant(params=p, x0=find_steady_state(p, u0), seed=seed)
    rng, rows = np.random.default_rng(seed), []
    for k in range(total_seconds):
        fm, fi, tcw = p.F_m_nom * (1 + rng.normal(0, 0.004)), p.F_i_nom * (1 + rng.normal(0, 0.004)), p.T_cw0
        if 1500 <= k < 4500:
            fi, tcw = fi * 1.65, tcw + 5.0
        elif k >= 4500:
            fi, tcw = fi * 1.25, tcw + 2.0
        rows.append(plant.step(np.array([fm, fi, tcw], dtype=float), dt=1.0))
    return pd.DataFrame(rows)


def run_fault_injection_stress_test(
    hybrid_ckpt: str | Path = "models/hybrid_residual.pt",
    lstm_ckpt: str | Path = "models/blackbox_lstm.pt",
    out_plot: str | Path = "notebooks/fault_detection_stress_test.png",
) -> pd.DataFrame:
    """Inject spike, drift and freeze faults into a grade-transition run and compare the
    FP-EKF, the LSTM and the hybrid EKF with and without the watchdog.
    """
    df = generate_grade_transition_run(7200, seed=123)
    df["T_corrupt"], df["Tj_corrupt"] = df["T_meas"].copy(), df["Tj_meas"].copy()

    # Fault windows: +15 K spike on T, 0.015 K/s ramp on T, then Tj stuck at its first value
    m_spk = (df["time_s"] >= 1800) & (df["time_s"] < 2700)
    m_drf = (df["time_s"] >= 3300) & (df["time_s"] < 4200)
    m_frz = (df["time_s"] >= 4800) & (df["time_s"] < 5700)
    df.loc[m_spk, "T_corrupt"] += 15.0
    df.loc[m_drf, "T_corrupt"] += 0.015 * (df.loc[m_drf, "time_s"] - 3300.0)
    df.loc[m_frz, "Tj_corrupt"] = float(df.loc[m_frz, "Tj_meas"].iloc[0])

    wrapper = HybridODEWrapper.load(hybrid_ckpt)
    nom = ReactorParams(enable_gel_effect=False)
    lag_s = int(getattr(nom, "lab_delay_s", nom.lab_sample_interval_s))
    u0 = np.array([df["F_m"].iloc[0], df["F_i"].iloc[0], df["T_cw0"].iloc[0]], dtype=float)
    x0 = find_steady_state(nom, u0)
    x0[2], x0[3] = df["T_corrupt"].iloc[0], df["Tj_corrupt"].iloc[0]

    P0 = np.diag(np.asarray(FP_EKF_P0_STD, dtype=float) ** 2)
    Q_hyb = np.diag(np.asarray([1e-4, 1e-5, 0.12, 0.05, 2e-6, 2e-3], dtype=float) ** 2)
    # Three filters on the same corrupted data: FP baseline, unguarded hybrid, guarded hybrid
    ekf_fp = MultiRateEKF(nom, x0.copy(), P0.copy(), np.diag(np.asarray(FP_EKF_Q_STD, dtype=float) ** 2))
    ekf_unp = MultiRateEKF(nom, x0.copy(), P0.copy(), Q_hyb.copy(), rhs_fn=wrapper.hybrid_odes)
    ekf_grd = MultiRateEKF(nom, x0.copy(), P0.copy(), Q_hyb.copy(), rhs_fn=wrapper.hybrid_odes)
    wd = SensorFaultWatchdog()

    fp_m, unp_m, grd_m, nis_v, flg = [], [], [], [], []
    for r in df.itertuples(index=False):
        uk = np.array([r.F_m, r.F_i, r.T_cw0], dtype=float)
        fp_m.append(ekf_fp.step(uk, r.T_corrupt, r.Tj_corrupt, r.Mn_lab, 1.0)["M_n_est"])
        unp_m.append(ekf_unp.step(uk, r.T_corrupt, r.Tj_corrupt, r.Mn_lab, 1.0)["M_n_est"])

        # Guarded hybrid: a quarantined channel is replaced by the filter's own prediction
        wd.update_shadow_reference(wrapper.hybrid_odes, ekf_grd.x, uk, nom, dt=1.0)
        st = wd.evaluate(ekf_grd, r.T_corrupt, r.Tj_corrupt)
        tc = float(ekf_grd.x[2]) if (st.is_faulty and st.isolated_sensor in ("T_meas", "BOTH")) else r.T_corrupt
        tjc = float(ekf_grd.x[3]) if (st.is_faulty and st.isolated_sensor in ("Tj_meas", "BOTH")) else r.Tj_corrupt
        grd_m.append(ekf_grd.step(uk, tc, tjc, r.Mn_lab, 1.0)["M_n_est"])
        nis_v.append(st.nis_value)
        flg.append(st.is_faulty)

    df["M_n_fp_corrupt"], df["M_n_hybrid_unprotected"], df["M_n_hybrid_guarded"] = fp_m, unp_m, grd_m
    df["nis_value"], df["fault_detected"] = nis_v, flg

    # LSTM baseline is optional and sees the same corrupted sensors
    if Path(lstm_ckpt).exists():
        ck = torch.load(lstm_ckpt, map_location="cpu", weights_only=False)
        mdl = BlackBoxLSTM(int(ck["input_dim"]), int(ck["hidden_dim"]), int(ck["num_layers"]))
        mdl.load_state_dict(ck["state_dict"])
        mdl.eval()
        xn = (df[["F_m", "F_i", "T_cw0", "T_corrupt", "Tj_corrupt"]].to_numpy(np.float32) - ck["x_mean"]) / ck["x_std"]
        ns, stp = int(ck["window_seconds"]) // int(ck["stride_s"]), int(ck["stride_s"])
        wins = np.asarray([_build_subsampled_window(xn, k, ns, stp) for k in range(len(df))], dtype=np.float32)
        with torch.no_grad():
            df["M_n_lstm_corrupt"] = mdl(torch.from_numpy(wins)).numpy() * ck["y_std"] + ck["y_mean"]

    # Score only after the first lab result could have arrived
    post = df[df["time_s"] >= lag_s]
    # False positive rate over samples with no injected fault
    fpr = float(df.loc[(~(m_spk | m_drf | m_frz)) & (df["time_s"] >= lag_s), "fault_detected"].mean() * 100.0)
    # Time to detect each fault, measured from its onset
    ttd = lambda m, t0: f"{float(df.loc[m & df['fault_detected'], 'time_s'].iloc[0]) - t0:.1f}s" if (m & df["fault_detected"]).any() else "MISSED"
    rmse = lambda col: float(np.sqrt(np.mean((post["M_n_true"] - post[col]) ** 2)))

    print(f"\nFPR: {fpr:.2f}% | TTD Spike: {ttd(m_spk, 1800)} | Drift: {ttd(m_drf, 3300)} | Freeze: {ttd(m_frz, 4800)}")
    print(f"1. Pure FP-EKF RMSE:          {rmse('M_n_fp_corrupt'):,.1f} kg/kmol")
    if "M_n_lstm_corrupt" in df.columns:
        print(f"2. Pure Black-Box LSTM RMSE:  {rmse('M_n_lstm_corrupt'):,.1f} kg/kmol")
    print(f"3. Unprotected Hybrid RMSE:   {rmse('M_n_hybrid_unprotected'):,.1f} kg/kmol")
    print(f"4. Guarded Hybrid [OURS]:     {rmse('M_n_hybrid_guarded'):,.1f} kg/kmol")

    plot_fault_detection_stress_test(df=df, nis_threshold=wd.nis_threshold, out_path=out_plot)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run_fault_injection_stress_test()
