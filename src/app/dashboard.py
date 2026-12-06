"""
R-101 Digital Twin SCADA Control Room (Step 5).

Live, stateful co-simulation of the MMA polymerization CSTR:

    PolymerizationPlant (true plant, gel effect ON)
        -> fault injector (spike / drift / freeze on the 1 Hz transmitters)
        -> SensorFaultWatchdog -> Hybrid SciML-EKF (nominal ODEs + ResidualMLP, guarded)
        -> Pure first-principles EKF baseline (nominal ODEs only)
        -> Pure black-box LSTM baseline (online sensors only, no lab assimilation)

Launch from the repository root:

    streamlit run src/app/dashboard.py

The simulation engine (`DigitalTwinEngine`) has no Streamlit dependency, so it can be stepped
headless from tests. The UI is built only when the file is executed by `streamlit run`.
"""
from __future__ import annotations

import base64
import importlib.util
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # `streamlit run src/app/dashboard.py` only puts src/app on sys.path

import torch  # noqa: E402

from src.plant.params import ReactorParams  # noqa: E402
from src.plant.simulator import PolymerizationPlant, find_steady_state  # noqa: E402
from src.estimator.ekf import MultiRateEKF, FP_EKF_P0_STD, FP_EKF_Q_STD  # noqa: E402
from src.sciml.residual_nn import HybridODEWrapper  # noqa: E402
from src.sciml.baseline_lstm import BlackBoxLSTM, _build_subsampled_window  # noqa: E402


def _load_innovation_gate():
    """Import SensorFaultWatchdog from src/fault_detection or, as shipped, src/fault-detection.

    A folder name with a hyphen is not an importable Python package, so fall back to loading the file by path.
    """
    try:  # innovation_gate imports utils.plotting (matplotlib + seaborn) only for its offline stress-test figure
        import utils.plotting  # noqa: F401
    except ImportError:
        import types
        stub = types.ModuleType("utils.plotting")
        stub.plot_fault_detection_stress_test = lambda *a, **k: None
        sys.modules["utils.plotting"] = stub
    try:
        from src.fault_detection import innovation_gate as module  # type: ignore[import-not-found]
        return module
    except ModuleNotFoundError:
        pass
    for folder in ("fault_detection", "fault-detection"):
        path = ROOT / "src" / folder / "innovation_gate.py"
        if path.exists():
            name = "src.fault_detection.innovation_gate"
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module  # needed before exec so @dataclass can resolve the module
            spec.loader.exec_module(module)
            return module
    raise ImportError("innovation_gate.py not found in src/fault_detection or src/fault-detection")


_gate = _load_innovation_gate()
SensorFaultWatchdog = _gate.SensorFaultWatchdog
FaultStatus = _gate.FaultStatus

torch.set_num_threads(1)  # the nets are tiny; thread start-up costs more than it saves at 1 sample per call

# --------------------------------------------------------------------------------------------------------------
# Scenario constants (match src/fault-detection/innovation_gate.py stress test)
# --------------------------------------------------------------------------------------------------------------
HYBRID_CKPT = ROOT / "models" / "hybrid_residual.pt"
LSTM_CKPT = ROOT / "models" / "blackbox_lstm.pt"
HERO_IMAGE = Path(__file__).resolve().parent / "assets" / "reactor_twin.png"

# Q of the guarded hybrid EKF in run_fault_injection_stress_test (wider T/Tj terms than HYBRID_EKF_Q_STD in
# train_hybrid.py, which keeps the filter honest through the grade shift)
HYBRID_Q_STD = np.array([1e-4, 1e-5, 0.12, 0.05, 2e-6, 2e-3], dtype=float)
INPUT_NOISE_REL = 0.004       # same feed jitter as generate_grade_transition_run
GRADE_FI_GAIN = 1.65          # campaign grade shift: +65 % initiator
GRADE_DTCW = 5.0              # ... and +5 K tempered cooling water
SPIKE_K = 15.0                # TT-101 thermocouple spike
DRIFT_K_PER_S = 0.015         # TT-101 calibration drift
RMSE_WARMUP_S = 60
# Re-commissioning a transmitter after a fault: re-open the EKF's 1-sigma uncertainty on that channel so the first
# healthy reading re-anchors it (otherwise the quarantined state drifts and the gate never re-opens, see README note)
RECOMMISSION_STD = {2: 3.0, 3: 1.5}  # state index -> K
TIME_BASE = pd.Timestamp("2026-01-01 00:00:00")

TAG_OF_SENSOR = {"T_meas": "TT-101", "Tj_meas": "TT-102", "BOTH": "TT-101 + TT-102", "NONE": "—"}
FAULT_WORD = {"SPIKE_NIS": "SPIKE", "DRIFT_EWMA": "DRIFT", "FROZEN_SENSOR": "STUCK-AT", "NON_FINITE": "NON-FINITE"}


# --------------------------------------------------------------------------------------------------------------
# Models (loaded once per process; wrapped in st.cache_resource by the UI)

def _load_lstm_checkpoint(path: Path) -> dict:
    """Load the LSTM checkpoint: strict load first, trusted fallback for older/newer torch."""
    from contextlib import nullcontext

    safe_globals = getattr(torch.serialization, "safe_globals", None)
    if safe_globals is not None:
        core = getattr(np, "_core", None) or np.core
        rec = core.multiarray._reconstruct
        allowed = [
            (rec, "numpy.core.multiarray._reconstruct"),
            (rec, "numpy._core.multiarray._reconstruct"),
            np.ndarray,
            np.dtype,
        ]
        dtypes = getattr(np, "dtypes", None)
        if dtypes is not None:
            allowed += [getattr(dtypes, n) for n in ("Float32DType", "Float64DType", "Int64DType")
                        if hasattr(dtypes, n)]
        context = safe_globals(allowed)
    else:
        context = nullcontext()

    try:
        with context:
            return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # Trusted local checkpoint written by baseline_lstm.py
        return torch.load(path, map_location="cpu", weights_only=False)

def load_models() -> dict:
    """Build parameter sets, steady states and the trained networks (once per process)."""
    true_p = ReactorParams(enable_gel_effect=True)
    nom_p = ReactorParams(enable_gel_effect=False)
    u_nom = np.array([true_p.F_m_nom, true_p.F_i_nom, true_p.T_cw0], dtype=float)
    models = {
        "true_params": true_p,
        "nom_params": nom_p,
        "u_nom": u_nom,
        "x_true_ss": find_steady_state(true_p, u_nom),
        "x_nom_ss": find_steady_state(nom_p, u_nom),
        "wrapper": HybridODEWrapper.load(HYBRID_CKPT),
        "lstm": None,
    }
    if LSTM_CKPT.exists():
        ck = _load_lstm_checkpoint(LSTM_CKPT)
        net = BlackBoxLSTM(int(ck["input_dim"]), int(ck["hidden_dim"]), int(ck["num_layers"]))
        net.load_state_dict(ck["state_dict"])
        net.eval()
        models["lstm"] = {
            "net": net,
            "cols": list(ck.get("feature_cols", BlackBoxLSTM.FEATURE_COLS)),
            "x_mean": np.asarray(ck["x_mean"], dtype=np.float32),
            "x_std": np.asarray(ck["x_std"], dtype=np.float32),
            "y_mean": float(ck["y_mean"]),
            "y_std": float(ck["y_std"]),
            "n_steps": int(ck["window_seconds"]) // int(ck["stride_s"]),
            "stride": int(ck["stride_s"]),
        }
    return models


# --------------------------------------------------------------------------------------------------------------
# Simulation engine
# --------------------------------------------------------------------------------------------------------------
class DigitalTwinEngine:
    """Steps plant, fault injector, watchdog, Hybrid SciML-EKF, FP-EKF and LSTM together at 1 Hz."""

    def __init__(self, models: dict, seed: int = 2026, guard_fp: bool = False):
        self.models = models
        self.p: ReactorParams = models["true_params"]
        self.nom: ReactorParams = models["nom_params"]
        self.lab_interval = int(self.p.lab_sample_interval_s)
        # Offset from the plant seed so the input jitter is independent of the process noise
        self.rng = np.random.default_rng(seed + 1)

        self.plant = PolymerizationPlant(params=self.p, x0=models["x_true_ss"].copy(), seed=seed)

        # Estimator start: steady state of the gel-free nominal model, T/Tj from a first sensor reading
        # (no plant knowledge, as in run_fp_ekf_baseline / evaluate_hybrid_ekf_on_test).
        x0 = models["x_nom_ss"].copy()
        x0[2] = self.plant.x[2] + self.rng.normal(0.0, self.p.sigma_T)
        x0[3] = self.plant.x[3] + self.rng.normal(0.0, self.p.sigma_Tj)
        P0 = np.diag(np.asarray(FP_EKF_P0_STD, dtype=float) ** 2)
        self.ekf_hybrid = MultiRateEKF(self.nom, x0.copy(), P0.copy(), np.diag(HYBRID_Q_STD ** 2),
                                       rhs_fn=models["wrapper"].hybrid_odes)
        self.ekf_fp = MultiRateEKF(self.nom, x0.copy(), P0.copy(), np.diag(np.asarray(FP_EKF_Q_STD, float) ** 2))
        self.watchdog = SensorFaultWatchdog()
        self.watchdog_fp = SensorFaultWatchdog()  # used only when guard_fp is on
        self.guard_fp = guard_fp
        self.recommission_on_clear = True

        self.lstm = models.get("lstm")
        # Normalised LSTM feature history; doubled in size whenever it fills up
        self._feat = np.zeros((4096, 5), dtype=np.float32)
        self._n_feat = 0

        # Disturbances and faults
        self.grade_shift = False
        self.spike = False
        self.drift = False
        self.freeze = False
        self._drift_t0 = 0.0
        self._freeze_val: float | None = None

        self.records: list[dict] = []
        self.events: list[tuple[float, str, str]] = []  # (t, level, text)
        self.status = FaultStatus(False, "HEALTHY", "NONE", float("nan"), self.watchdog.ewma_nis)
        self.last_lab_t = -1e9
        self.last_lab_innov = float("nan")
        self.last_lab_value = float("nan")
        self.last_tick_ms = 0.0
        self.log(0.0, "info", "Digital twin initialised at the plant's nominal steady state")
        self.tick()

    # ---------------------------------------------------------------- operator actions
    @property
    def t(self) -> float:
        return float(self.plant.t)

    def log(self, t: float, level: str, text: str) -> None:
        self.events.append((t, level, text))
        if len(self.events) > 400:
            del self.events[:100]

    def set_grade_shift(self, on: bool) -> None:
        if on != self.grade_shift:
            self.grade_shift = on
            self.log(self.t, "warn" if on else "info",
                     "Campaign grade shift ON: F_i +65 %, T_cw0 +5 K" if on else "Campaign grade shift OFF: nominal recipe")

    def _new_watchdog(self, old) -> "SensorFaultWatchdog":
        """Fresh watchdog with the same tuning (drift_shadow_limit_k keeps its default)."""
        return SensorFaultWatchdog(nis_threshold=old.nis_threshold, persistence_steps=old.persistence_steps,
                                   ewma_alpha=old.ewma_alpha, ewma_threshold=old.ewma_threshold,
                                   frozen_limit=old.frozen_limit)

    def recommission(self, state_idx: int) -> None:
        """Operator returns a repaired transmitter to service.

        While a channel is quarantined the EKF runs open loop on it, so its estimate drifts away from the plant;
        when the sensor is healthy again the innovation is still large and the debounced NIS gate stays latched.
        Re-arm the watchdog and re-open that channel's covariance so the next healthy sample re-anchors the filter.
        """
        if not self.recommission_on_clear:
            return
        tag = "TT-101" if state_idx == 2 else "TT-102"
        if self.status.is_faulty:
            self.watchdog = self._new_watchdog(self.watchdog)
            self.status = FaultStatus(False, "HEALTHY", "NONE", float("nan"), self.watchdog.ewma_nis)
        if self.watchdog_fp.ewma_nis != 2.0 or self.watchdog_fp._streak:
            self.watchdog_fp = self._new_watchdog(self.watchdog_fp)
        var = RECOMMISSION_STD[state_idx] ** 2
        for ekf in (self.ekf_hybrid, self.ekf_fp):
            ekf.P[state_idx, state_idx] = max(ekf.P[state_idx, state_idx], var)
        self.log(self.t, "ok", f"{tag} returned to service: watchdog re-armed, EKF uncertainty re-opened")

    def set_spike(self, on: bool) -> None:
        if on != self.spike:
            self.spike = on
            self.log(self.t, "crit" if on else "info", f"TT-101 +{SPIKE_K:.0f} K spike {'injected' if on else 'removed'}")
            if not on:
                self.recommission(2)

    def set_drift(self, on: bool) -> None:
        if on != self.drift:
            self.drift = on
            self._drift_t0 = self.t
            self.log(self.t, "crit" if on else "info",
                     f"TT-101 calibration drift {'+%.3f K/s injected' % DRIFT_K_PER_S if on else 'removed'}")
            if not on:
                self.recommission(2)

    def set_freeze(self, on: bool) -> None:
        if on != self.freeze:
            self.freeze = on
            self._freeze_val = None
            self.log(self.t, "crit" if on else "info", f"TT-102 stuck-at {'injected' if on else 'removed'}")
            if not on:
                self.recommission(3)

    def clear_faults(self) -> None:
        self.set_spike(False)
        self.set_drift(False)
        self.set_freeze(False)
        self.log(self.t, "ok", "All sensor faults cleared, transmitters restored")

    @property
    def any_fault_injected(self) -> bool:
        return self.spike or self.drift or self.freeze

    def steps_to_next_lab(self) -> int:
        """Seconds until the next lab result; the first one only arrives after two intervals."""
        k = self.plant.step_count
        nxt = max(2 * self.lab_interval, (k // self.lab_interval + 1) * self.lab_interval)
        return nxt - k

    # ---------------------------------------------------------------- stepping
    def _inputs(self) -> np.ndarray:
        """Feed and coolant inputs for this tick, with the grade shift applied when active."""
        fm = self.p.F_m_nom * (1.0 + self.rng.normal(0.0, INPUT_NOISE_REL))
        fi = self.p.F_i_nom * (1.0 + self.rng.normal(0.0, INPUT_NOISE_REL))
        tcw = self.p.T_cw0
        if self.grade_shift:
            fi *= GRADE_FI_GAIN
            tcw += GRADE_DTCW
        return np.array([fm, fi, tcw], dtype=float)

    @staticmethod
    def _guarded(status, ekf: MultiRateEKF, T: float, Tj: float) -> tuple[float, float]:
        """Replace an isolated channel by the filter's own prediction (same as the guarded hybrid in Step 4)."""
        if not status.is_faulty:
            return T, Tj
        T_use = float(ekf.x[2]) if status.isolated_sensor in ("T_meas", "BOTH") else T
        Tj_use = float(ekf.x[3]) if status.isolated_sensor in ("Tj_meas", "BOTH") else Tj
        return T_use, Tj_use

    def _lstm_predict(self, u: np.ndarray, T: float, Tj: float) -> float:
        """Append this tick's features and run the LSTM on its lookback window."""
        if self.lstm is None:
            return float("nan")
        vals = {"F_m": u[0], "F_i": u[1], "T_cw0": u[2], "T_meas": T, "Tj_meas": Tj}
        row = (np.array([vals[c] for c in self.lstm["cols"]], dtype=np.float32) - self.lstm["x_mean"]) / self.lstm["x_std"]
        if self._n_feat >= len(self._feat):
            self._feat = np.concatenate([self._feat, np.zeros_like(self._feat)])
        self._feat[self._n_feat] = row
        self._n_feat += 1
        win = _build_subsampled_window(self._feat[: self._n_feat], self._n_feat - 1, self.lstm["n_steps"], self.lstm["stride"])
        with torch.no_grad():
            y = self.lstm["net"](torch.from_numpy(np.ascontiguousarray(win[None], dtype=np.float32))).item()
        return float(y * self.lstm["y_std"] + self.lstm["y_mean"])

    def tick(self) -> dict:
        """Advance plant, faults, watchdog and all three estimators by one second."""
        t_wall = time.perf_counter()
        u = self._inputs()
        out = self.plant.step(u=u, dt=1.0)
        t = out["time_s"]

        # Faults act on the transmitter signals only; the plant itself is untouched
        T_c, Tj_c = out["T_meas"], out["Tj_meas"]
        if self.spike:
            T_c += SPIKE_K
        if self.drift:
            T_c += DRIFT_K_PER_S * (t - self._drift_t0)
        if self.freeze:
            if self._freeze_val is None:
                self._freeze_val = Tj_c
            Tj_c = self._freeze_val

        # The hybrid EKF only sees what the watchdog lets through
        prev = self.status
        status = self.watchdog.evaluate(self.ekf_hybrid, T_c, Tj_c)
        T_h, Tj_h = self._guarded(status, self.ekf_hybrid, T_c, Tj_c)
        hy = self.ekf_hybrid.step(u=u, T_meas=T_h, Tj_meas=Tj_h, Mn_lab=out["Mn_lab"], dt=1.0)

        if self.guard_fp:
            st_fp = self.watchdog_fp.evaluate(self.ekf_fp, T_c, Tj_c)
            T_f, Tj_f = self._guarded(st_fp, self.ekf_fp, T_c, Tj_c)
        else:
            T_f, Tj_f = T_c, Tj_c
        fp = self.ekf_fp.step(u=u, T_meas=T_f, Tj_meas=Tj_f, Mn_lab=out["Mn_lab"], dt=1.0)

        mn_lstm = self._lstm_predict(u, T_c, Tj_c)

        # Log state changes only, not every faulty tick
        if status.is_faulty and not prev.is_faulty:
            self.log(t, "crit", f"WATCHDOG TRIP: {FAULT_WORD.get(status.fault_type, status.fault_type)} on "
                                f"{TAG_OF_SENSOR.get(status.isolated_sensor, status.isolated_sensor)} quarantined "
                                f"(NIS {status.nis_value:,.1f}, EWMA {status.ewma_nis:.2f})")
        elif prev.is_faulty and not status.is_faulty:
            self.log(t, "ok", "Watchdog clear: transmitters back in the fast update")
        if hy["lab_updated"] > 0:
            self.last_lab_t = t
            self.last_lab_innov = hy["innov_Mn"]
            self.last_lab_value = out["Mn_lab"]
            self.log(t, "lab", f"QC lab M_n = {out['Mn_lab']:,.0f} (sampled {self.lab_interval // 60} min ago), "
                               f"rollback & replay applied, innovation {hy['innov_Mn']:+,.0f}")
        self.status = status

        rec = {
            "t": t, "F_m": out["F_m"], "F_i": out["F_i"], "T_cw0": out["T_cw0"],
            "X_m_true": out["X_m_true"], "M_n_true": out["M_n_true"],
            "T_true": out["T_true"], "Tj_true": out["Tj_true"],
            "T_meas": out["T_meas"], "Tj_meas": out["Tj_meas"], "T_corrupt": T_c, "Tj_corrupt": Tj_c,
            "Mn_lab": out["Mn_lab"],
            "inj_spike": self.spike, "inj_drift": self.drift, "inj_freeze": self.freeze, "grade": self.grade_shift,
            "wd_faulty": status.is_faulty, "wd_type": status.fault_type, "wd_iso": status.isolated_sensor,
            "nis": status.nis_value, "ewma": status.ewma_nis,
            "hy_Mn": hy["M_n_est"], "hy_std": hy["M_n_std"], "hy_Xm": hy["X_m_est"], "hy_T": hy["T_est"],
            "hy_Tj": hy["Tj_est"], "hy_lab": hy["lab_updated"],
            "fp_Mn": fp["M_n_est"], "fp_std": fp["M_n_std"], "fp_Xm": fp["X_m_est"], "fp_nis": fp["nis_fast"],
            "lstm_Mn": mn_lstm,
        }
        self.records.append(rec)
        self.last_tick_ms = (time.perf_counter() - t_wall) * 1e3
        return rec

    def advance(self, n: int, progress: Callable[[int, int], None] | None = None) -> None:
        for i in range(int(n)):
            self.tick()
            if progress is not None and (i % 20 == 0 or i == n - 1):
                progress(i + 1, n)

    # ---------------------------------------------------------------- analytics
    @property
    def last(self) -> dict:
        return self.records[-1]

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame.from_records(self.records)

    def scoreboard(self, df: pd.DataFrame, window_s: float | None) -> dict[str, dict[str, float]]:
        """M_n RMSE and MAPE per model over the last window_s seconds, or the whole run if None."""
        d = df[df["t"] >= RMSE_WARMUP_S]
        if window_s is not None:
            d = d[d["t"] > df["t"].iloc[-1] - window_s]
        out = {}
        for key, col in (("hybrid", "hy_Mn"), ("fp", "fp_Mn"), ("lstm", "lstm_Mn")):
            e = (d[col] - d["M_n_true"]).to_numpy()
            e = e[np.isfinite(e)]
            if len(e) == 0:
                out[key] = {"rmse": float("nan"), "mape": float("nan")}
            else:
                truth = d.loc[np.isfinite(d[col]), "M_n_true"].to_numpy()
                out[key] = {"rmse": float(np.sqrt(np.mean(e ** 2))), "mape": float(np.mean(np.abs(e / truth)) * 100)}
        return out


def segments(t: np.ndarray, mask: np.ndarray) -> list[tuple[float, float]]:
    """Contiguous [start, end] time spans where mask is True."""
    spans, start = [], None
    for ti, m in zip(t, mask):
        if m and start is None:
            start = ti
        elif not m and start is not None:
            spans.append((start, prev_t))  # prev_t was set on the previous iteration
            start = None
        prev_t = ti
    if start is not None:
        spans.append((start, t[-1]))
    return spans


def fmt_clock(seconds: float) -> str:
    """Seconds as HH:MM:SS."""
    s = int(round(seconds))
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def mix_hex(c1: str, c2: str, f: float) -> str:
    """Linear blend of two #RRGGBB colours; f = 0 gives c1, f = 1 gives c2."""
    f = min(max(f, 0.0), 1.0)
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * f):02X}" for x, y in zip(a, b))


def conversion_color(x_m: float) -> str:
    """Cool cyan at X_m = 0.2 -> violet -> viscous amber at X_m = 0.75."""
    f = (x_m - 0.2) / 0.55
    return mix_hex("#22D3EE", "#8B5CF6", f * 2) if f < 0.5 else mix_hex("#8B5CF6", "#F59E0B", (f - 0.5) * 2)


# --------------------------------------------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Inter:wght@400;600;800&display=swap');
:root{--bg:#060B19;--card:rgba(15,23,42,0.78);--edge:rgba(56,189,248,0.22);--cyan:#38BDF8;--ok:#10B981;--warn:#F59E0B;
--crit:#EF4444;--txt:#E2E8F0;--mute:#94A3B8;--mono:'JetBrains Mono','Fira Code',ui-monospace,monospace;}
html,body,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:
 radial-gradient(1200px 600px at 15% -10%,rgba(56,189,248,0.10),transparent 60%),
 radial-gradient(900px 500px at 100% 0%,rgba(139,92,246,0.08),transparent 60%),var(--bg)!important;color:var(--txt);
 font-family:'Inter',system-ui,sans-serif;}
[data-testid="stAppViewContainer"]::before{content:"";position:fixed;inset:0;pointer-events:none;z-index:0;
 background-image:linear-gradient(rgba(56,189,248,0.035) 1px,transparent 1px),linear-gradient(90deg,rgba(56,189,248,0.035) 1px,transparent 1px);
 background-size:42px 42px;}
[data-testid="stHeader"]{background:transparent!important;height:0;}
[data-testid="stToolbar"]{right:12px;}
.block-container,[data-testid="stMainBlockContainer"]{padding:1.0rem 1.6rem 2rem 1.6rem!important;max-width:100%!important;}
h1,h2,h3,h4{font-family:'Inter',sans-serif!important;letter-spacing:.02em;color:var(--txt)!important;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,rgba(8,15,32,0.97),rgba(6,11,25,0.97))!important;
 border-right:1px solid var(--edge);}
[data-testid="stSidebar"] *{color:var(--txt);}
[data-testid="stSidebar"] .side-h{font:700 11px var(--mono);letter-spacing:.18em;color:var(--cyan);margin:14px 0 6px;
 border-bottom:1px solid var(--edge);padding-bottom:4px;text-transform:uppercase;}
[data-testid="stSidebar"] .side-note{font:400 11px var(--mono);color:var(--mute);line-height:1.5;}
.stButton>button,.stDownloadButton>button{width:100%;background:linear-gradient(180deg,rgba(30,41,59,.9),rgba(15,23,42,.9))!important;
 color:var(--txt)!important;border:1px solid var(--edge)!important;border-radius:10px!important;font:600 12.5px var(--mono)!important;
 letter-spacing:.03em;transition:all .15s ease;box-shadow:inset 0 1px 0 rgba(255,255,255,.04);}
.stButton>button:hover{border-color:var(--cyan)!important;box-shadow:0 0 14px rgba(56,189,248,.35)!important;color:#fff!important;}
.stButton>button[kind="primary"]{background:linear-gradient(180deg,rgba(14,116,144,.95),rgba(8,47,73,.95))!important;border-color:var(--cyan)!important;}
[data-testid="stCheckbox"] label p,[data-testid="stToggle"] label p,.stRadio label p{font:600 12.5px var(--mono)!important;}
[data-testid="stMetric"]{background:var(--card);border:1px solid var(--edge);border-radius:14px;padding:10px 14px;backdrop-filter:blur(12px);}
.stTabs [data-baseweb="tab-list"]{gap:6px;border-bottom:1px solid var(--edge);}
.stTabs [data-baseweb="tab"]{background:rgba(15,23,42,.6);border:1px solid var(--edge);border-bottom:none;border-radius:10px 10px 0 0;
 padding:8px 16px;font:600 12.5px var(--mono);color:var(--mute);}
.stTabs [data-baseweb="tab"] p,.stTabs button[role="tab"] p,.stTabs button[role="tab"]{opacity:1!important;}
.stTabs [data-baseweb="tab"] p{color:#CBD5E1!important;font:600 12.5px var(--mono)!important;}
.stTabs [aria-selected="true"] p{color:var(--cyan)!important;}
.stTabs button[role="tab"] *{color:#CBD5E1!important;opacity:1!important}
.stTabs button[role="tab"][aria-selected="true"] *{color:#38BDF8!important}
.stTabs [aria-selected="true"]{color:var(--cyan)!important;box-shadow:0 -2px 0 var(--cyan) inset;background:rgba(14,40,64,.7);}
.stTabs [data-baseweb="tab-highlight"]{background:var(--cyan)!important;}
.num,.mono{font-family:var(--mono)!important;font-variant-numeric:tabular-nums;}
@keyframes pulse-red{0%{box-shadow:0 0 0 0 rgba(239,68,68,.65);border-color:#EF4444}70%{box-shadow:0 0 0 14px rgba(239,68,68,0);border-color:#FCA5A5}100%{box-shadow:0 0 0 0 rgba(239,68,68,0);border-color:#EF4444}}
@keyframes pulse-gold{0%{box-shadow:0 0 0 0 rgba(245,158,11,.55)}70%{box-shadow:0 0 0 12px rgba(245,158,11,0)}100%{box-shadow:0 0 0 0 rgba(245,158,11,0)}}
@keyframes breathe{0%,100%{opacity:.55}50%{opacity:1}}
@keyframes blink{0%,49%{opacity:1}50%,100%{opacity:.25}}
@keyframes flow{to{stroke-dashoffset:-36}}
@keyframes spin3d{0%{transform:scaleX(1)}25%{transform:scaleX(.08)}50%{transform:scaleX(-1)}75%{transform:scaleX(.08)}100%{transform:scaleX(1)}}
@keyframes wave{0%{transform:translateX(0)}100%{transform:translateX(-120px)}}
@keyframes tag-flash{0%,100%{fill:rgba(239,68,68,.95);stroke:#FECACA}50%{fill:rgba(127,29,29,.9);stroke:#EF4444}}
@keyframes tag-gold{0%,100%{fill:rgba(245,158,11,.9)}50%{fill:rgba(120,53,15,.9)}}
@keyframes bubble{0%{transform:translateY(0);opacity:0}15%{opacity:.8}100%{transform:translateY(-150px);opacity:0}}
/* header */
.hdr{position:relative;display:flex;align-items:center;justify-content:space-between;gap:18px;padding:14px 20px;border-radius:16px;
 background:var(--card);border:1px solid var(--edge);backdrop-filter:blur(12px);overflow:hidden;margin-bottom:12px;}
.hdr .hero{position:absolute;inset:0;background-size:cover;background-position:center;opacity:.28;
 mask-image:linear-gradient(90deg,transparent 0%,#000 45%,#000 70%,transparent 100%);}
.hdr .ttl{position:relative;font:800 20px 'Inter';letter-spacing:.06em;}
.hdr .ttl span{color:var(--cyan);}
.hdr .sub{position:relative;font:500 11.5px var(--mono);color:var(--mute);letter-spacing:.12em;margin-top:3px;}
.hdr .clock{position:relative;text-align:right;font-family:var(--mono);font-variant-numeric:tabular-nums;}
.hdr .clock .big{font-size:26px;font-weight:700;color:#fff;text-shadow:0 0 14px rgba(56,189,248,.55);}
.chip{display:inline-block;padding:2px 9px;margin-left:6px;border-radius:999px;font:700 10.5px var(--mono);letter-spacing:.1em;
 border:1px solid var(--edge);color:var(--cyan);background:rgba(8,47,73,.5);}
.chip.live{color:#A7F3D0;border-color:rgba(16,185,129,.5);background:rgba(6,78,59,.45)}
.chip.live::before{content:"● ";animation:blink 1s infinite;}
.chip.pause{color:#FDE68A;border-color:rgba(245,158,11,.5);background:rgba(120,53,15,.35)}
.chip.grade{color:#FDE68A;border-color:rgba(245,158,11,.6);}
/* banner */
.banner{display:flex;align-items:center;gap:14px;padding:12px 18px;border-radius:12px;margin:0 0 12px;
 font:700 14px var(--mono);letter-spacing:.08em;border:1px solid;}
.banner .ico{font-size:18px}
.banner .rt{margin-left:auto;font-weight:500;font-size:11.5px;opacity:.85;font-variant-numeric:tabular-nums;}
.banner.ok{color:#A7F3D0;background:linear-gradient(90deg,rgba(6,78,59,.55),rgba(15,23,42,.6));border-color:rgba(16,185,129,.55);
 box-shadow:0 0 24px rgba(16,185,129,.12) inset;}
.banner.ok .ico{color:var(--ok);animation:breathe 2.4s infinite}
.banner.crit{color:#FEE2E2;background:linear-gradient(90deg,rgba(127,29,29,.8),rgba(69,10,10,.75));border-color:#EF4444;
 animation:pulse-red 1.1s infinite;}
.banner.crit .ico{animation:blink .6s infinite}
.banner.lab{color:#FEF3C7;background:linear-gradient(90deg,rgba(120,53,15,.75),rgba(15,23,42,.6));border-color:#F59E0B;
 animation:pulse-gold 1.6s infinite;}
.banner.warn{color:#FDE68A;background:linear-gradient(90deg,rgba(113,63,18,.6),rgba(15,23,42,.6));border-color:rgba(245,158,11,.6);}
/* KPI ribbon */
.kpis{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px;margin-bottom:12px;}
.kpi{position:relative;background:var(--card);border:1px solid var(--edge);border-radius:14px;padding:12px 14px 10px;
 backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);overflow:hidden;}
.kpi::after{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:var(--accent,var(--cyan));box-shadow:0 0 12px var(--accent,var(--cyan));}
.kpi .lbl{font:700 10.5px var(--mono);letter-spacing:.14em;color:var(--mute);text-transform:uppercase;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.kpi .val{font:700 26px var(--mono);font-variant-numeric:tabular-nums;color:#fff;margin-top:4px;white-space:nowrap;}
.kpi .val small{font-size:13px;color:var(--mute);font-weight:500;margin-left:4px}
.kpi .sub{font:500 11.5px var(--mono);font-variant-numeric:tabular-nums;color:var(--mute);margin-top:2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.kpi.crit{border-color:#EF4444;animation:pulse-red 1.1s infinite;--accent:#EF4444}
.kpi.warn{--accent:#F59E0B;border-color:rgba(245,158,11,.55)}
.kpi.ok{--accent:#10B981}
.kpi .bar{height:4px;border-radius:2px;background:rgba(148,163,184,.15);margin-top:7px;overflow:hidden}
.kpi .bar>i{display:block;height:100%;background:var(--accent,var(--cyan));box-shadow:0 0 8px var(--accent,var(--cyan));}
/* panels */
.panel{background:var(--card);border:1px solid var(--edge);border-radius:16px;padding:10px 12px;backdrop-filter:blur(12px);}
.panel-h{font:700 11px var(--mono);letter-spacing:.18em;color:var(--cyan);text-transform:uppercase;margin:2px 4px 8px;display:flex;justify-content:space-between}
.panel-h span{color:var(--mute);letter-spacing:.06em;font-weight:500}
/* P&ID */
.pid svg{width:100%;height:auto;display:block}
.pid .flow{fill:none;stroke-width:4;stroke-linecap:round;stroke-dasharray:12 6;animation-name:flow;animation-timing-function:linear;animation-iteration-count:infinite;}
.pid .pipe{fill:none;stroke:rgba(148,163,184,.22);stroke-width:9;stroke-linecap:round;stroke-linejoin:round}
.pid .blade{transform-box:fill-box;transform-origin:center;animation:spin3d .9s linear infinite;}
.pid .wave{animation:wave 3.2s linear infinite}
.pid .bub{animation:bubble 4s ease-in infinite}
.pid .tag circle.ring{fill:rgba(8,47,73,.9);stroke:#38BDF8;stroke-width:2;filter:url(#glow)}
.pid .tag.ok circle.ring{stroke:#10B981}
.pid .tag.q circle.ring{animation:tag-flash .55s steps(1) infinite;stroke-width:3}
.pid .tag.lab circle.ring{animation:tag-gold 1s infinite;stroke:#F59E0B}
.pid .tag text{font-family:'JetBrains Mono',monospace;fill:#E2E8F0;text-anchor:middle;font-variant-numeric:tabular-nums}
.pid .tag:hover circle.ring{stroke-width:4}
.pid .lbl{font:600 11px 'JetBrains Mono',monospace;fill:#94A3B8;letter-spacing:.06em}
.pid .val{font:700 12.5px 'JetBrains Mono',monospace;fill:#E2E8F0;font-variant-numeric:tabular-nums}
.pid .qtxt{font:800 11px 'JetBrains Mono',monospace;fill:#FCA5A5;letter-spacing:.12em;animation:blink .55s steps(1) infinite}
/* scoreboard & journal */
.sb{width:100%;border-collapse:collapse;font-family:var(--mono);font-variant-numeric:tabular-nums;font-size:12.5px}
.sb th{color:var(--mute);font-weight:600;text-align:right;padding:6px 8px;border-bottom:1px solid var(--edge);letter-spacing:.08em;font-size:10.5px}
.sb th:first-child,.sb td:first-child{text-align:left}
.sb td{padding:7px 8px;text-align:right;border-bottom:1px solid rgba(56,189,248,.08)}
.sb tr.best td{color:#A7F3D0}
.sb tr.best td:first-child::after{content:"  ◆ BEST";color:#10B981;font-size:10px;letter-spacing:.1em}
.sb .dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:8px;vertical-align:middle}
.sbbar{height:5px;border-radius:3px;background:rgba(148,163,184,.12);margin-top:4px}
.sbbar i{display:block;height:100%;border-radius:3px}
.jr{font:500 11.5px var(--mono);font-variant-numeric:tabular-nums;max-height:310px;overflow-y:auto;}
.jr div{padding:4px 6px;border-bottom:1px solid rgba(56,189,248,.07);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.jr b{color:var(--mute);font-weight:500;margin-right:8px}
.jr .crit{color:#FCA5A5}.jr .warn{color:#FDE68A}.jr .lab{color:#FCD34D}.jr .ok{color:#A7F3D0}.jr .info{color:#CBD5E1}
.foot{font:500 10.5px var(--mono);color:#64748B;margin-top:8px;letter-spacing:.05em}
</style>
"""

COLORS = {"true": "#E2E8F0", "hybrid": "#38BDF8", "fp": "#F59E0B", "lstm": "#A78BFA", "lab": "#FACC15",
          "corrupt": "#EF4444", "tj": "#34D399", "nis": "#38BDF8", "ewma": "#F472B6"}


def _phase(duration_s: float) -> str:
    """Negative animation-delay from wall clock so CSS animations keep their phase across Streamlit re-renders."""
    return f"animation-duration:{duration_s:.2f}s;animation-delay:-{time.time() % duration_s:.2f}s"


def render_pid(eng: DigitalTwinEngine) -> str:
    """Animated P&ID of the reactor, returned as an inline SVG string."""
    r = eng.last
    st_ = eng.status
    p = eng.p
    x_true = r["X_m_true"]
    liquid = conversion_color(r["hy_Xm"])
    liquid_top = mix_hex(liquid, "#FFFFFF", 0.18)
    # Flow animation speed scales with flow rate (shorter period = faster)
    d_fm = float(np.clip(1.6 / (r["F_m"] / p.F_m_nom), 0.35, 4.0))
    d_fi = float(np.clip(1.6 / (r["F_i"] / p.F_i_nom), 0.35, 4.0))
    d_cw = 1.1
    cw_col = mix_hex("#38BDF8", "#F59E0B", (r["T_cw0"] - p.T_cw0) / 8.0)
    level_y = 300 - 175 * float(np.clip((r["hy_Xm"] - 0.15) / 0.7, 0.0, 1.0))  # top of liquid (vessel interior 125..355)
    level_y = float(np.clip(level_y, 150, 300))

    def tag_state(sensor: str) -> str:
        if st_.is_faulty and st_.isolated_sensor in (sensor, "BOTH"):
            return "q"
        return "ok"

    s101, s102 = tag_state("T_meas"), tag_state("Tj_meas")
    lab_recent = eng.t - eng.last_lab_t <= 90
    s201 = "lab" if lab_recent else "ok"
    cd = eng.steps_to_next_lab()

    # ISA-style instrument bubble with the live reading above it
    def tag(x, y, name, line2, state, title):
        q = state == "q"
        txt = (f'<text x="{x}" y="{y + 44}" class="qtxt">QUARANTINED</text>' if q else "")
        return (f'<g class="tag {state}"><title>{title}</title>'
                f'<circle class="ring" cx="{x}" cy="{y}" r="27"/>'
                f'<line x1="{x - 27}" y1="{y}" x2="{x + 27}" y2="{y}" stroke="rgba(226,232,240,.35)" stroke-width="1"/>'
                f'<text x="{x}" y="{y - 6}" font-size="11" font-weight="700">{name.split("-")[0]}</text>'
                f'<text x="{x}" y="{y + 15}" font-size="11" font-weight="700">{name.split("-")[1]}</text>'
                f'<text x="{x}" y="{y - 36}" font-size="12" font-weight="700" fill="#E2E8F0">{line2}</text>{txt}</g>')

    T_disp = f"{r['T_corrupt']:.2f} K"
    Tj_disp = f"{r['Tj_corrupt']:.2f} K"
    lab_disp = f"{eng.last_lab_value / 1000:,.1f} k" if np.isfinite(eng.last_lab_value) else "--.- k"
    bubbles = "".join(
        f'<circle class="bub" cx="{395 + 23 * i}" cy="345" r="{2 + (i % 3)}" fill="rgba(255,255,255,.35)" '
        f'style="{_phase(4.0 + 0.7 * (i % 4))};animation-delay:-{(time.time() + i * 0.9) % 4:.2f}s"/>'
        for i in range(6))
    impeller_period = 0.9

    svg = f"""
<div class="pid"><svg viewBox="0 0 920 470" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="R-101 P&amp;ID">
<defs>
  <filter id="glow" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="3" result="b"/>
    <feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
  <linearGradient id="liq" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{liquid_top}" stop-opacity=".95"/>
    <stop offset="1" stop-color="{liquid}" stop-opacity=".85"/></linearGradient>
  <linearGradient id="steel" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#1E293B"/><stop offset=".5" stop-color="#334155"/>
    <stop offset="1" stop-color="#1E293B"/></linearGradient>
  <linearGradient id="jkt" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="{cw_col}" stop-opacity=".18"/>
    <stop offset=".5" stop-color="{cw_col}" stop-opacity=".06"/><stop offset="1" stop-color="{cw_col}" stop-opacity=".18"/></linearGradient>
  <clipPath id="vessel"><rect x="372" y="122" width="176" height="236" rx="40"/></clipPath>
</defs>
<!-- feed lines -->
<path class="pipe" d="M30 70 H415 V120"/><path class="flow" d="M30 70 H415 V120" stroke="#38BDF8" style="{_phase(d_fm)}"/>
<path class="pipe" d="M30 104 H390 V120"/><path class="flow" d="M30 104 H390 V120" stroke="#F472B6" style="{_phase(d_fi)}"/>
<text x="34" y="58" class="lbl">MONOMER FEED F_m</text><text x="200" y="58" class="val">{r['F_m'] * 3.6e6:6.1f} L/h</text>
<text x="34" y="124" class="lbl">INITIATOR FEED F_i</text><text x="200" y="124" class="val">{r['F_i'] * 3.6e6:6.2f} L/h{' ▲ +65%' if eng.grade_shift else ''}</text>
<!-- cooling water -->
<path class="pipe" d="M900 335 H574"/><path class="flow" d="M900 335 H574" stroke="{cw_col}" style="{_phase(d_cw)}"/>
<path class="pipe" d="M574 150 H900"/><path class="flow" d="M574 150 H900" stroke="{mix_hex(cw_col, '#EF4444', .35)}" style="{_phase(d_cw)}"/>
<text x="742" y="323" class="lbl">CW SUPPLY T_cw0</text><text x="742" y="360" class="val">{r['T_cw0']:.2f} K{' ▲ +5 K' if eng.grade_shift else ''}</text>
<text x="742" y="138" class="lbl">CW RETURN</text>
<!-- product outlet -->
<path class="pipe" d="M460 372 V430 H900"/><path class="flow" d="M460 372 V430 H900" stroke="{liquid}" style="{_phase(2.4)}"/>
<text x="742" y="455" class="lbl">PMMA PRODUCT → QC</text>
<!-- jacket -->
<rect x="352" y="160" width="216" height="212" rx="46" fill="url(#jkt)" stroke="{cw_col}" stroke-opacity=".55" stroke-width="2"/>
<!-- vessel -->
<rect x="368" y="118" width="184" height="244" rx="44" fill="url(#steel)" stroke="#64748B" stroke-width="2.5"/>
<g clip-path="url(#vessel)">
  <rect x="360" y="{level_y:.1f}" width="200" height="260" fill="url(#liq)"/>
  <g class="wave" style="{_phase(3.2)}"><path d="M360 {level_y:.1f} q15 -7 30 0 t30 0 t30 0 t30 0 t30 0 t30 0 t30 0 t30 0 t30 0 t30 0 V{level_y + 12:.1f} H360 Z"
     fill="{liquid_top}" opacity=".7"/></g>
  {bubbles}
</g>
<text x="506" y="{level_y + 30:.1f}" text-anchor="middle" class="val" style="fill:#0B1220;font-size:12px">X_m</text>
<text x="506" y="{level_y + 46:.1f}" text-anchor="middle" class="val" style="fill:#0B1220;font-size:12px">{r['hy_Xm']:.3f}</text>
<!-- agitator -->
<rect x="436" y="22" width="48" height="30" rx="6" fill="#0F172A" stroke="#38BDF8" stroke-width="1.5"/>
<text x="460" y="42" text-anchor="middle" class="lbl" style="fill:#38BDF8">M-101</text>
<line x1="460" y1="52" x2="460" y2="318" stroke="#CBD5E1" stroke-width="4"/>
<g transform="translate(460 318)"><g class="blade" style="{_phase(impeller_period)}">
  <rect x="-46" y="-6" width="92" height="12" rx="6" fill="#CBD5E1"/><rect x="-6" y="-10" width="12" height="20" rx="3" fill="#94A3B8"/></g></g>
<g transform="translate(460 228)"><g class="blade" style="{_phase(impeller_period)}">
  <rect x="-34" y="-5" width="68" height="10" rx="5" fill="#94A3B8"/></g></g>
<text x="460" y="112" text-anchor="middle" class="lbl" style="fill:#E2E8F0;font-size:13px">R-101</text>
<!-- instrument tags -->
<line x1="304" y1="236" x2="368" y2="236" stroke="#64748B" stroke-dasharray="4 3"/>
{tag(277, 236, "TT-101", T_disp, s101, f"TT-101 reactor temperature | raw {r['T_meas']:.2f} K | to EKF {r['T_corrupt']:.2f} K | hybrid T_est {r['hy_T']:.2f} K")}
<line x1="568" y1="268" x2="634" y2="268" stroke="#64748B" stroke-dasharray="4 3"/>
{tag(661, 268, "TT-102", Tj_disp, s102, f"TT-102 jacket temperature | raw {r['Tj_meas']:.2f} K | to EKF {r['Tj_corrupt']:.2f} K")}
<line x1="610" y1="430" x2="610" y2="410" stroke="#64748B" stroke-dasharray="4 3"/>
{tag(610, 383, "AT-201", f"M_n {lab_disp}", s201, f"AT-201 QC lab M_n analyzer | 20 min dead time | next result in {cd // 60:02d}:{cd % 60:02d}")}
<text x="584" y="465" class="lbl" style="fill:#FACC15">NEXT ASSAY {cd // 60:02d}:{cd % 60:02d}</text>
<text x="30" y="455" class="lbl">TRUE X_m {x_true:.3f} · HYBRID X_m {r['hy_Xm']:.3f} · FILL TONE = HYBRID CONVERSION</text>
</svg></div>"""
    return svg


def kpi_card(label: str, value: str, sub: str, state: str = "", unit: str = "", bar: float | None = None) -> str:
    bar_html = f'<div class="bar"><i style="width:{100 * min(max(bar, 0), 1):.1f}%"></i></div>' if bar is not None else ""
    return (f'<div class="kpi {state}"><div class="lbl">{label}</div>'
            f'<div class="val num">{value}<small>{unit}</small></div><div class="sub num">{sub}</div>{bar_html}</div>')


def render_kpis(eng: DigitalTwinEngine) -> str:
    r = eng.last
    st_ = eng.status
    wd = eng.watchdog
    cd = eng.steps_to_next_lab()
    mn, sd = r["hy_Mn"], r["hy_std"]
    err = (mn - r["M_n_true"]) / r["M_n_true"] * 100
    t_state = "crit" if (st_.is_faulty and st_.isolated_sensor in ("T_meas", "BOTH")) else "ok"
    nis = r["nis"]
    nis_state = "crit" if st_.is_faulty else ("warn" if (np.isfinite(nis) and nis > wd.nis_threshold) or r["ewma"] > 0.7 * wd.ewma_threshold else "ok")
    lab_state = "warn" if cd <= 60 else ""
    cards = [
        kpi_card("Hybrid M_n Estimate (±2σ)", f"{mn:,.0f}", f"±{2 * sd:,.0f} · true {r['M_n_true']:,.0f} · Δ {err:+.1f}%",
                 "ok", " kg/kmol"),
        kpi_card("Monomer Conversion X_m", f"{r['hy_Xm']:.3f}", f"true {r['X_m_true']:.3f} · FP-EKF {r['fp_Xm']:.3f}", "",
                 "", bar=r["hy_Xm"]),
        kpi_card("Reactor Temp TT-101", f"{r['T_corrupt']:.2f}",
                 ("QUARANTINED · EKF " if t_state == "crit" else "filtered ") + f"{r['hy_T']:.2f} K · true {r['T_true']:.2f}",
                 t_state, " K"),
        kpi_card("NIS Watchdog Score", f"{nis:,.2f}" if np.isfinite(nis) else "—",
                 f"EWMA {r['ewma']:.2f}/{wd.ewma_threshold:g} · gate {wd.nis_threshold:g} · "
                 f"{FAULT_WORD.get(st_.fault_type, st_.fault_type)}", nis_state, "",
                 bar=min(nis / wd.nis_threshold, 1.0) if np.isfinite(nis) else 0),
        kpi_card("Next QC Lab Result", f"{cd // 60:02d}:{cd % 60:02d}",
                 f"AT-201 · last innov {eng.last_lab_innov:+,.0f}" if np.isfinite(eng.last_lab_innov) else "AT-201 · first assay at 40:00",
                 lab_state, " MM:SS", bar=1 - cd / eng.lab_interval if eng.t >= eng.lab_interval else eng.t / (2 * eng.lab_interval)),
    ]
    return '<div class="kpis">' + "".join(cards) + "</div>"


def render_banner(eng: DigitalTwinEngine) -> str:
    st_ = eng.status
    rt = f"T+{fmt_clock(eng.t)} · tick {eng.last_tick_ms:4.1f} ms"
    if st_.is_faulty:
        tag = TAG_OF_SENSOR.get(st_.isolated_sensor, st_.isolated_sensor)
        word = FAULT_WORD.get(st_.fault_type, st_.fault_type)
        return (f'<div class="banner crit"><span class="ico">⛔</span>CRITICAL SENSOR FAULT ISOLATED: {tag} {word} QUARANTINED '
                f'— RUNNING ON HYBRID PHYSICS<span class="rt">{rt}</span></div>')
    if eng.t - eng.last_lab_t <= 90:
        return (f'<div class="banner lab"><span class="ico">⚗</span>QC LAB ASSAY ARRIVED — EKF ROLLBACK &amp; REPLAY APPLIED '
                f'(innovation {eng.last_lab_innov:+,.0f} kg/kmol)<span class="rt">{rt}</span></div>')
    if eng.any_fault_injected:
        return (f'<div class="banner warn"><span class="ico">⚠</span>SENSOR ANOMALY PRESENT — WATCHDOG EVALUATING '
                f'(EWMA NIS {st_.ewma_nis:.2f} / {eng.watchdog.ewma_threshold:g})<span class="rt">{rt}</span></div>')
    grade = " · CAMPAIGN GRADE B" if eng.grade_shift else ""
    return (f'<div class="banner ok"><span class="ico">◉</span>SYSTEM NOMINAL — HYBRID SCML-EKF ACTIVE{grade}'
            f'<span class="rt">{rt}</span></div>')


def render_header(eng: DigitalTwinEngine, playing: bool, speed: int) -> str:
    hero = ""
    if HERO_IMAGE.exists():
        b64 = base64.b64encode(HERO_IMAGE.read_bytes()).decode()
        hero = f'<div class="hero" style="background-image:url(data:image/png;base64,{b64})"></div>'
    chips = (f'<span class="chip {"live" if playing else "pause"}">{"LIVE" if playing else "PAUSED"}</span>'
             f'<span class="chip">{speed}× TICKS/FRAME</span>'
             + ('<span class="chip grade">GRADE SHIFT</span>' if eng.grade_shift else ""))
    return (f'<div class="hdr">{hero}<div><div class="ttl">R-101 <span>DIGITAL TWIN</span> · MMA POLYMERIZATION CSTR</div>'
            f'<div class="sub">HYBRID SciML-EKF SOFT SENSOR · MULTI-RATE FUSION · CHI² INNOVATION WATCHDOG {chips}</div></div>'
            f'<div class="clock"><div class="big">T+{fmt_clock(eng.t)}</div>'
            f'<div class="sub">{datetime.now().strftime("%Y-%m-%d %H:%M:%S")} · 1 Hz PLANT</div></div></div>')


def render_scoreboard(eng: DigitalTwinEngine, df: pd.DataFrame) -> str:
    roll = eng.scoreboard(df, 1800)
    full = eng.scoreboard(df, None)
    rows = [("hybrid", "Hybrid SciML-EKF", COLORS["hybrid"]), ("fp", "Pure FP-EKF", COLORS["fp"]),
            ("lstm", "Black-Box LSTM", COLORS["lstm"])]
    finite = {k: v["rmse"] for k, v in roll.items() if np.isfinite(v["rmse"])}
    best = min(finite, key=finite.get) if finite else None
    worst = max(finite.values()) if finite else 1.0
    html = ['<table class="sb"><tr><th>MODEL</th><th>RMSE 30 MIN</th><th>RMSE RUN</th><th>MAPE RUN</th></tr>']
    for key, name, col in rows:
        a, b = roll[key], full[key]
        w = 100 * a["rmse"] / worst if np.isfinite(a["rmse"]) and worst > 0 else 0
        html.append(
            f'<tr class="{"best" if key == best else ""}"><td><span class="dot" style="background:{col};box-shadow:0 0 8px {col}"></span>{name}'
            f'<div class="sbbar"><i style="width:{w:.0f}%;background:{col}"></i></div></td>'
            f'<td>{a["rmse"]:,.0f}</td><td>{b["rmse"]:,.0f}</td><td>{b["mape"]:.2f}%</td></tr>')
    html.append("</table>")
    html.append(f'<div class="foot">M_n RMSE in kg/kmol after {RMSE_WARMUP_S}s warm-up. LSTM sees the same corrupted '
                f'transmitters and no lab data; FP-EKF is {"guarded by its own watchdog" if eng.guard_fp else "unguarded"}.</div>')
    return "".join(html)


def render_journal(eng: DigitalTwinEngine) -> str:
    items = [f'<div class="{lvl}"><b>T+{fmt_clock(t)}</b>{txt}</div>' for t, lvl, txt in reversed(eng.events[-60:])]
    return '<div class="jr">' + "".join(items) + "</div>"


# ---------------------------------------------------------------- Plotly figures
def _downsample(df: pd.DataFrame, max_pts: int = 4000) -> pd.DataFrame:
    if len(df) <= max_pts:
        return df
    step = int(math.ceil(len(df) / max_pts))
    idx = np.unique(np.r_[np.arange(0, len(df), step), len(df) - 1])
    return df.iloc[idx]


def _base_layout(fig, height: int, title: str):
    import plotly.graph_objects as go  # noqa: F401
    fig.update_layout(
        template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.45)",
        hovermode="x unified", uirevision="keep", margin=dict(l=10, r=10, t=46, b=10),
        font=dict(family="JetBrains Mono, Fira Code, monospace", size=11, color="#CBD5E1"),
        title=dict(text=title, x=0.01, y=0.985, font=dict(size=12, color="#38BDF8")),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=1, xanchor="right", bgcolor="rgba(0,0,0,0)", font=dict(size=10.5)),
        hoverlabel=dict(bgcolor="rgba(15,23,42,0.95)", bordercolor="#38BDF8", font=dict(family="JetBrains Mono", size=11)),
    )
    fig.update_xaxes(showspikes=True, spikemode="across", spikesnap="cursor", spikethickness=1, spikedash="dot",
                     spikecolor="#38BDF8", gridcolor="rgba(148,163,184,0.10)", tickformat="%H:%M", zeroline=False,
                     hoverformat="T+%H:%M:%S")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.10)", zeroline=False)
    return fig


def _rangeselector() -> dict:
    return dict(buttons=[dict(step="all", label="All"),
                         dict(count=30, label="Last 30m", step="minute", stepmode="backward"),
                         dict(count=10, label="Last 10m", step="minute", stepmode="backward")],
                bgcolor="rgba(15,23,42,0.85)", activecolor="#0E7490", bordercolor="rgba(56,189,248,0.4)", borderwidth=1,
                font=dict(color="#E2E8F0", size=10.5), x=0, y=1.0, yanchor="bottom")


def _shade(fig, ts: np.ndarray, mask: np.ndarray, color: str, row=None, col=None, label: str | None = None):
    for a, b in segments(ts, mask):
        kw = dict(x0=TIME_BASE + pd.Timedelta(seconds=float(a)), x1=TIME_BASE + pd.Timedelta(seconds=float(b) + 1),
                  fillcolor=color, line_width=0, layer="below")
        if label:
            kw.update(annotation_text=label, annotation_position="top left",
                      annotation_font=dict(size=9.5, color="#FCA5A5", family="JetBrains Mono"))
        if row is not None:
            fig.add_vrect(row=row, col=col, **kw)
        else:
            fig.add_vrect(**kw)


def fig_quality(df: pd.DataFrame):
    import plotly.graph_objects as go
    d = _downsample(df)
    x = TIME_BASE + pd.to_timedelta(d["t"], unit="s")
    fig = go.Figure()
    # Scale to the estimates, not to the wide start-up ±2σ band (P0 is deliberately loose); clip the band to the view
    vals = pd.concat([df[c] for c in ("M_n_true", "hy_Mn", "fp_Mn", "lstm_Mn", "Mn_lab")]).to_numpy()
    vals = vals[np.isfinite(vals)]
    y_lo, y_hi = float(np.min(vals)), float(np.max(vals))
    pad = max(0.08 * (y_hi - y_lo), 1500.0)
    y_lo, y_hi = y_lo - pad, y_hi + pad
    up = (d["hy_Mn"] + 2 * d["hy_std"]).clip(upper=y_hi)
    lo = (d["hy_Mn"] - 2 * d["hy_std"]).clip(lower=y_lo)
    fig.add_trace(go.Scatter(x=x, y=up, line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=lo, line=dict(width=0), fill="tonexty", fillcolor="rgba(56,189,248,0.16)",
                             name="Hybrid ±2σ", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=d["M_n_true"], name="M_n true", line=dict(color=COLORS["true"], width=2.2)))
    fig.add_trace(go.Scatter(x=x, y=d["hy_Mn"], name="Hybrid SciML-EKF", line=dict(color=COLORS["hybrid"], width=2.4)))
    fig.add_trace(go.Scatter(x=x, y=d["fp_Mn"], name="Pure FP-EKF", line=dict(color=COLORS["fp"], width=1.6, dash="dash")))
    fig.add_trace(go.Scatter(x=x, y=d["lstm_Mn"], name="Black-Box LSTM", line=dict(color=COLORS["lstm"], width=1.6, dash="dot")))
    lab = df[np.isfinite(df["Mn_lab"])]
    if len(lab):
        t_arr = lab["t"].to_numpy()
        # Plot each result at its sampling time and its arrival time, joined by a dotted line (1200 s dead time)
        t_smp = t_arr - 1200
        xa = TIME_BASE + pd.to_timedelta(t_arr, unit="s")
        xs = TIME_BASE + pd.to_timedelta(t_smp, unit="s")
        lx, ly = [], []
        for a, b, v in zip(xs, xa, lab["Mn_lab"]):
            lx += [a, b, None]
            ly += [v, v, None]
        fig.add_trace(go.Scatter(x=lx, y=ly, mode="lines", line=dict(color=COLORS["lab"], width=1, dash="dot"),
                                 name="20-min dead time", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=xs, y=lab["Mn_lab"], mode="markers", name="Mn_lab (sampled)",
                                 marker=dict(symbol="diamond-open", size=9, color=COLORS["lab"], line=dict(width=1.6))))
        fig.add_trace(go.Scatter(x=xa, y=lab["Mn_lab"], mode="markers", name="Mn_lab (arrived)",
                                 marker=dict(symbol="diamond", size=11, color=COLORS["lab"], line=dict(color="#0B1220", width=1))))
    _shade(fig, df["t"].to_numpy(), df["grade"].to_numpy(), "rgba(245,158,11,0.06)", label="GRADE SHIFT")
    _base_layout(fig, 430, "PRODUCT QUALITY · NUMBER-AVERAGE MOLECULAR WEIGHT M_n [kg/kmol]")
    fig.update_xaxes(rangeselector=_rangeselector())
    fig.update_yaxes(tickformat=",.0f", range=[y_lo, y_hi])
    return fig


def fig_thermal(df: pd.DataFrame):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    d = _downsample(df)
    x = TIME_BASE + pd.to_timedelta(d["t"], unit="s")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.58, 0.42])
    fig.add_trace(go.Scatter(x=x, y=d["T_corrupt"], name="TT-101 to EKF (T_corrupt)",
                             line=dict(color=COLORS["corrupt"], width=1), opacity=0.75), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=d["T_true"], name="T true", line=dict(color=COLORS["true"], width=2)), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=d["hy_T"], name="T hybrid est", line=dict(color=COLORS["hybrid"], width=1.6, dash="dash")), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=d["Tj_true"], name="Tj true", line=dict(color=COLORS["tj"], width=2)), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=d["Tj_corrupt"], name="TT-102 to EKF", line=dict(color="#6EE7B7", width=1, dash="dot"),
                             opacity=0.7), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=d["X_m_true"], name="X_m true", line=dict(color=COLORS["true"], width=2)), 2, 1)
    fig.add_trace(go.Scatter(x=x, y=d["hy_Xm"], name="X_m hybrid est", line=dict(color=COLORS["hybrid"], width=2.2)), 2, 1)
    fig.add_trace(go.Scatter(x=x, y=d["fp_Xm"], name="X_m FP-EKF", line=dict(color=COLORS["fp"], width=1.5, dash="dash")), 2, 1)
    inj = (df["inj_spike"] | df["inj_drift"] | df["inj_freeze"]).to_numpy()
    _shade(fig, df["t"].to_numpy(), inj, "rgba(239,68,68,0.10)", row="all", col=1)
    _base_layout(fig, 470, "THERMAL & CONVERSION DYNAMICS")
    fig.update_xaxes(rangeselector=_rangeselector(), row=1, col=1)
    fig.update_yaxes(title_text="Temperature [K]", row=1, col=1)
    fig.update_yaxes(title_text="X_m [-]", row=2, col=1)
    return fig


def fig_watchdog(df: pd.DataFrame, wd):
    import plotly.graph_objects as go
    d = _downsample(df)
    x = TIME_BASE + pd.to_timedelta(d["t"], unit="s")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=d["nis"].clip(lower=1e-3), name="NIS (hybrid)", line=dict(color=COLORS["nis"], width=1.2)))
    fig.add_trace(go.Scatter(x=x, y=d["ewma"], name="EWMA NIS", line=dict(color=COLORS["ewma"], width=2.2)))
    # Gates as traces: add_hline annotations are misplaced on log axes
    xe = [x.iloc[0], x.iloc[-1]]
    fig.add_trace(go.Scatter(x=xe, y=[wd.nis_threshold] * 2, mode="lines", name=f"NIS spike gate {wd.nis_threshold:g}",
                             line=dict(color="#EF4444", width=1.8, dash="dash"), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=xe, y=[wd.ewma_threshold] * 2, mode="lines", name=f"EWMA drift gate {wd.ewma_threshold:g}",
                             line=dict(color="#F472B6", width=1.3, dash="dot"), hoverinfo="skip"))
    ts = df["t"].to_numpy()
    inj = (df["inj_spike"] | df["inj_drift"] | df["inj_freeze"]).to_numpy()
    _shade(fig, ts, inj, "rgba(239,68,68,0.10)")
    _shade(fig, ts, df["wd_faulty"].to_numpy(), "rgba(239,68,68,0.22)", label="QUARANTINE")
    _base_layout(fig, 400, "CHI² INNOVATION WATCHDOG · NIS vs GATES (log scale)")
    fig.update_yaxes(type="log")
    fig.update_xaxes(rangeselector=_rangeselector())
    return fig


# ---------------------------------------------------------------- Streamlit app
def _st_version() -> tuple[int, int]:
    import streamlit as st
    try:
        major, minor = st.__version__.split(".")[:2]
        return int(major), int(minor)
    except ValueError:
        return (0, 0)


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="R-101 Digital Twin · SCADA", page_icon="⚗", layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)

    models_cached = st.cache_resource(show_spinner="Loading plant, steady states and SciML models…")(load_models)
    models = models_cached()

    # The engine lives in session_state so it survives Streamlit reruns
    ss = st.session_state
    if "engine" not in ss:
        ss.engine = DigitalTwinEngine(models)
        ss.playing = False
        ss.speed = "10x"
        ss.pending = 0
        ss.pending_label = ""
        for k in ("tg_grade", "tg_spike", "tg_drift", "tg_freeze", "tg_guard_fp"):
            ss[k] = False
        ss.tg_recommission = True

    def eng() -> DigitalTwinEngine:
        return ss.engine

    # ---- callbacks (run before the script body)
    def cb_play():
        ss.playing = not ss.playing

    def cb_steps(n: int, label: str):
        ss.pending, ss.pending_label = n, label

    def cb_ff():
        e = eng()
        n = 1200
        if e.steps_to_next_lab() > n:  # first assay only arrives at T+40:00
            n = e.steps_to_next_lab()
        ss.pending, ss.pending_label = n, "Fast-forwarding to the next QC lab assay"

    def cb_reset():
        ss.engine = DigitalTwinEngine(models, guard_fp=ss.tg_guard_fp)
        ss.engine.recommission_on_clear = bool(ss.tg_recommission)
        ss.playing = False
        ss.pending = 0
        for k in ("tg_grade", "tg_spike", "tg_drift", "tg_freeze"):
            ss[k] = False

    def cb_toggle(key: str):
        e, on = eng(), bool(ss[key])
        {"tg_grade": e.set_grade_shift, "tg_spike": e.set_spike, "tg_drift": e.set_drift,
         "tg_freeze": e.set_freeze}[key](on)

    def cb_guard_fp():
        eng().guard_fp = bool(ss.tg_guard_fp)

    def cb_recommission():
        eng().recommission_on_clear = bool(ss.tg_recommission)

    def cb_clear():
        eng().clear_faults()
        for k in ("tg_spike", "tg_drift", "tg_freeze"):
            ss[k] = False

    # ---- sidebar control console
    with st.sidebar:
        st.markdown('<div class="side-h">▶ Playback</div>', unsafe_allow_html=True)
        st.button("⏸  Pause Live Stream" if ss.playing else "▶  Play Live Stream", on_click=cb_play,
                  type="primary", key="btn_play")
        st.radio("Playback speed (ticks per frame)", ["1x", "10x", "30x"], key="speed", horizontal=True)
        c1, c2 = st.columns(2)
        c1.button("Step +1s", on_click=cb_steps, args=(1, "Step +1 s"), key="btn_s1")
        c2.button("Step +60s (1 Min)", on_click=cb_steps, args=(60, "Stepping +60 s"), key="btn_s60")
        st.button("⏩ Fast-Forward +20 Min (Trigger Lab Assay)", on_click=cb_ff, key="btn_ff")
        st.button("⟲ Reset Digital Twin", on_click=cb_reset, key="btn_reset")

        st.markdown('<div class="side-h">⚠ Test the whole Ooops! · Disturbances</div>', unsafe_allow_html=True)
        st.toggle("Campaign Grade Shift (+65% F_i, +5 K T_cw0)", key="tg_grade", on_change=cb_toggle, args=("tg_grade",))
        st.markdown('<div class="side-h">⚡ Sensor Fault Injection</div>', unsafe_allow_html=True)
        st.toggle("Inject +15 K Thermocouple Spike (TT-101)", key="tg_spike", on_change=cb_toggle, args=("tg_spike",))
        st.toggle("Inject Slow Calibration Drift (+0.015 K/s, TT-101)", key="tg_drift", on_change=cb_toggle, args=("tg_drift",))
        st.toggle("Freeze Jacket Transmitter (TT-102 stuck-at)", key="tg_freeze", on_change=cb_toggle, args=("tg_freeze",))
        st.button("✔ Clear All Faults / Restore Healthy Sensors", on_click=cb_clear, key="btn_clear")
        st.markdown('<div class="side-h">⚙ Benchmark options</div>', unsafe_allow_html=True)
        st.toggle("Guard FP-EKF with its own watchdog", key="tg_guard_fp", on_change=cb_guard_fp,
                  help="Off (default, as in the Step 4 stress test): faults hit the FP-EKF directly. "
                       "On: a second SensorFaultWatchdog protects it, so the comparison isolates model error.")
        st.toggle("Re-commission transmitter when a fault is cleared", key="tg_recommission", on_change=cb_recommission,
                  help="On (default): clearing a fault re-arms the watchdog and re-opens the EKF's uncertainty on that "
                       "channel. Off: the raw Step 4 behaviour, where the gate can stay latched after the sensor is healthy.")
        wd = eng().watchdog
        st.markdown(
            f'<div class="side-note">Watchdog: NIS gate {wd.nis_threshold:g} × {wd.persistence_steps} steps · '
            f'EWMA α {wd.ewma_alpha:g} gate {wd.ewma_threshold:g} · freeze after {wd.frozen_limit} identical samples. '
            f'χ²(2) 99 % = {wd.CHI2_THRESHOLD_99:.2f}.<br>Lab: every {eng().lab_interval // 60} min, '
            f'{eng().lab_interval // 60} min dead time; each arrival rolls both EKFs back and replays '
            f'{eng().lab_interval} steps (a few seconds).</div>', unsafe_allow_html=True)

    # ---- heavy batch actions with progress feedback
    if ss.pending:
        n, label = int(ss.pending), ss.pending_label
        ss.pending = 0
        if n == 1:
            eng().tick()
        else:
            bar = st.progress(0.0, text=f"{label} · 0 / {n} s")
            eng().advance(n, lambda i, tot: bar.progress(i / tot, text=f"{label} · {i} / {tot} s simulated"))
            bar.empty()

    speed = int(ss.speed.rstrip("x"))
    # Re-run the live fragment every second, but only while playing
    run_every = 1.0 if ss.playing else None

    @st.fragment(run_every=run_every)
    def live():
        e = eng()
        if ss.playing:
            e.advance(speed)
        df = e.frame()
        st.markdown(render_header(e, ss.playing, speed), unsafe_allow_html=True)
        st.markdown(render_banner(e), unsafe_allow_html=True)
        st.markdown(render_kpis(e), unsafe_allow_html=True)

        left, right = st.columns([1.35, 1.0], gap="medium")
        with left:
            st.markdown('<div class="panel"><div class="panel-h">P&amp;ID · R-101 JACKETED CSTR<span>hover tags for live values'
                        '</span></div>' + render_pid(e) + "</div>", unsafe_allow_html=True)
        with right:
            st.markdown('<div class="panel"><div class="panel-h">LIVE M_n SCOREBOARD<span>rolling 30 min · whole run</span></div>'
                        + render_scoreboard(e, df) + "</div>", unsafe_allow_html=True)
            st.markdown('<div class="panel" style="margin-top:12px"><div class="panel-h">ALARM &amp; EVENT JOURNAL'
                        '<span>newest first</span></div>' + render_journal(e) + "</div>", unsafe_allow_html=True)

        t1, t2, t3 = st.tabs(["◆ Product Quality & Lab Dead-Time", "♨ Thermal & Conversion Dynamics",
                              "⛨ NIS Watchdog & Fault Quarantine"])
        cfg = {"displaylogo": False, "scrollZoom": True}
        # width="stretch" replaces use_container_width in Streamlit >= 1.46
        stretch = {"width": "stretch"} if _st_version() >= (1, 46) else {"use_container_width": True}
        with t1:
            st.plotly_chart(fig_quality(df), **stretch, theme=None, config=cfg, key="fig_q")
        with t2:
            st.plotly_chart(fig_thermal(df), **stretch, theme=None, config=cfg, key="fig_t")
        with t3:
            a, b = st.columns([1.7, 1.0], gap="medium")
            with a:
                st.plotly_chart(fig_watchdog(df, e.watchdog), **stretch, theme=None, config=cfg, key="fig_w")
            with b:
                st.markdown('<div class="panel"><div class="panel-h">RMSE SCOREBOARD<span>M_n kg/kmol</span></div>'
                            + render_scoreboard(e, df) + "</div>", unsafe_allow_html=True)
                st_ = e.status
                st.markdown(
                    f'<div class="panel" style="margin-top:12px"><div class="panel-h">QUARANTINE STATE</div>'
                    f'<div class="mono" style="font-size:12.5px;line-height:1.9">'
                    f'STATUS&nbsp;&nbsp;&nbsp;<b style="color:{"#EF4444" if st_.is_faulty else "#10B981"}">{st_.fault_type}</b><br>'
                    f'ISOLATED&nbsp;{TAG_OF_SENSOR.get(st_.isolated_sensor, st_.isolated_sensor)}<br>'
                    f'NIS&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;{st_.nis_value:,.2f}<br>EWMA&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;{st_.ewma_nis:.3f}<br>'
                    f'QUARANTINED {int(df["wd_faulty"].sum())} s of {len(df)} s</div></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="foot">Plant: gel effect ON · Estimators: nominal (gel-free) model; hybrid adds the trained '
                    f'ResidualMLP · Frame {time.strftime("%H:%M:%S")} · {len(df):,} samples</div>', unsafe_allow_html=True)

    live()


if __name__ == "__main__":
    main()
