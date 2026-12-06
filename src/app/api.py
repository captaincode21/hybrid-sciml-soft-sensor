from pathlib import Path
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from src.plant.params import ReactorParams
from src.plant.simulator import find_steady_state
from src.estimator.ekf import MultiRateEKF, FP_EKF_P0_STD
from src.sciml.residual_nn import HybridODEWrapper
from src.fault_detection.innovation_gate import SensorFaultWatchdog

app = FastAPI(
    title="Hybrid SciML Soft Sensor & Fault Watchdog API",
    description="Real-time 1 Hz estimation of MMA Polymerization conversion (X_m) and molecular weight (M_n) with 20-min lab dead-time compensation and NIS fault isolation.",
    version="1.0.0",
)


class SensorStepRequest(BaseModel):
    F_m: float = Field(default=1.67e-5, gt=0, description="Monomer feed flowrate [m^3/s]")
    F_i: float = Field(default=1.67e-6, gt=0, description="Initiator feed flowrate [m^3/s]")
    T_cw0: float = Field(default=348.5, gt=250, description="Cooling water inlet temperature [K]")
    T_meas: float = Field(default=360.0, description="Reactor thermocouple reading [K]")
    Tj_meas: float = Field(default=355.0, description="Jacket thermocouple reading [K]")
    Mn_lab: float | None = Field(default=None, description="Optional delayed offline QC lab assay [kg/kmol]")
    dt: float = Field(default=1.0, gt=0, description="Time step [s]")


class SoftSensorResponse(BaseModel):
    time_s: float
    X_m_est: float
    M_n_est: float
    M_n_std: float
    T_est: float
    Tj_est: float
    is_faulty: bool
    fault_type: str
    isolated_sensor: str
    nis_value: float
    ewma_nis: float


class SoftSensorService:
    """Keeps the hybrid EKF and watchdog alive between requests."""
    def __init__(self, model_path: str = "models/hybrid_residual.pt"):
        ckpt = Path(model_path)
        if not ckpt.exists():
            raise FileNotFoundError(f"Trained hybrid model not found at {ckpt}")
        self.wrapper = HybridODEWrapper.load(ckpt)
        self.params = ReactorParams(enable_gel_effect=False)
        self.reset()

    def reset(self) -> None:
        """Restart the filter at the nominal steady state with a fresh watchdog."""
        u0 = np.array([self.params.F_m_nom, self.params.F_i_nom, self.params.T_cw0], dtype=float)
        x0 = find_steady_state(self.params, u0)
        P0 = np.diag(np.asarray(FP_EKF_P0_STD, dtype=float) ** 2)
        # Same Q as the guarded hybrid in the Step 4 stress test
        Q_hyb = np.diag(np.asarray([1e-4, 1e-5, 0.12, 0.05, 2e-6, 2e-3], dtype=float) ** 2)
        self.ekf = MultiRateEKF(self.params, x0=x0, P0=P0, Q=Q_hyb, rhs_fn=self.wrapper.hybrid_odes)
        self.watchdog = SensorFaultWatchdog()


# Built on startup so the model loads once, not at import time
service: SoftSensorService | None = None


@app.on_event("startup")
def startup_event() -> None:
    global service
    service = SoftSensorService()


@app.get("/", include_in_schema=False)
def root_redirect() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "online", "model": "HybridSciML-MultiRateEKF", "watchdog": "active"}


@app.post("/reset")
def reset_estimator() -> dict[str, str]:
    if service is None:
        raise HTTPException(status_code=503, detail="Soft sensor service not initialized.")
    service.reset()
    return {"status": "reset_complete"}


@app.post("/step", response_model=SoftSensorResponse)
def step_soft_sensor(payload: SensorStepRequest) -> SoftSensorResponse:
    """Advance the soft sensor by one sample and return the estimate with the watchdog status."""
    if service is None:
        raise HTTPException(status_code=503, detail="Soft sensor service not initialized.")

    u_k = np.array([payload.F_m, payload.F_i, payload.T_cw0], dtype=float)
    # Watchdog runs before the EKF update so a bad reading never reaches the filter
    service.watchdog.update_shadow_reference(service.wrapper.hybrid_odes, service.ekf.x, u_k, service.params, dt=payload.dt)
    status = service.watchdog.evaluate(service.ekf, payload.T_meas, payload.Tj_meas)

    # Swap a quarantined channel for the filter's own prediction
    T_in = float(service.ekf.x[2]) if (status.is_faulty and status.isolated_sensor in ("T_meas", "BOTH")) else payload.T_meas
    Tj_in = float(service.ekf.x[3]) if (status.is_faulty and status.isolated_sensor in ("Tj_meas", "BOTH")) else payload.Tj_meas
    mn_lab_val = float(payload.Mn_lab) if payload.Mn_lab is not None else np.nan

    est = service.ekf.step(u=u_k, T_meas=T_in, Tj_meas=Tj_in, Mn_lab=mn_lab_val, dt=payload.dt)

    return SoftSensorResponse(
        time_s=est["time_s"],
        X_m_est=est["X_m_est"],
        M_n_est=est["M_n_est"],
        M_n_std=est["M_n_std"],
        T_est=est["T_est"],
        Tj_est=est["Tj_est"],
        is_faulty=status.is_faulty,
        fault_type=status.fault_type,
        isolated_sensor=status.isolated_sensor,
        nis_value=float(status.nis_value) if np.isfinite(status.nis_value) else 0.0,  # NaN is not valid JSON
        ewma_nis=float(status.ewma_nis),
    )
