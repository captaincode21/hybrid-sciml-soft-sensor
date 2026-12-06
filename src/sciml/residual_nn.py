import logging
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.plant.params import ReactorParams
from src.plant.kinetics import reactor_odes

logger = logging.getLogger(__name__)


class ResidualMLP(nn.Module):
    """
    Compact, C-infinity smooth Multi-Layer Perceptron (Tanh) that learns the
    unmodeled nonlinear ODE derivative residuals (gel-effect mismatch).

    Inputs (9D normalized): [C_m, C_i, T, T_j, mu_0, mu_1, F_m, F_i, T_cw0]
    Outputs (4D normalized): [delta_dCm_dt, delta_dT_dt, delta_dmu0_dt, delta_dmu1_dt]
    """

    STATE_DIM = 6
    INPUT_VEC_DIM = 3
    INPUT_DIM = STATE_DIM + INPUT_VEC_DIM  # 9
    OUTPUT_DIM = 4  # Only the 4 gel-effect-coupled derivatives (C_i and T_j remain exact FP)

    def __init__(self, hidden_dim: int = 32, num_hidden_layers: int = 2):
        super().__init__()
        if hidden_dim <= 0 or num_hidden_layers <= 0:
            raise ValueError("hidden_dim and num_hidden_layers must be strictly positive.")

        layers: list[nn.Module] = []
        in_features = self.INPUT_DIM
        for _ in range(num_hidden_layers):
            layers.append(nn.Linear(in_features, hidden_dim))
            layers.append(nn.Tanh())
            in_features = hidden_dim

        out_layer = nn.Linear(in_features, self.OUTPUT_DIM)
        # Zero output layer => the network outputs exactly 0 in NORMALIZED space,
        # i.e. the physical residual equals res_mean (NOT necessarily 0, see HybridODEWrapper).
        nn.init.zeros_(out_layer.weight)
        nn.init.zeros_(out_layer.bias)
        layers.append(out_layer)

        self.net = nn.Sequential(*layers)

    def forward(self, xu_norm: torch.Tensor) -> torch.Tensor:
        return self.net(xu_norm)


class HybridODEWrapper:
    """
    Couples the nominal first-principles MMA reactor ODEs with a trained ResidualMLP,
    enforcing physical conservation masking, feature scaling, and safe NumPy/EKF interop.

    Everything runs in float64 so finite-difference Jacobians in the EKF are not
    destroyed by float32 quantization.

    Note: at initialization the physical residual is `res_mean`, so the hybrid equals
    the nominal ODEs only if res_mean == 0. After training, res_mean is the mean
    gel-effect residual, which is generally nonzero.
    """

    # Indices of the 6D state vector modified by the learned residual:
    # [0: C_m, 2: T, 4: mu_0, 5: mu_1] -> leaves [1: C_i] and [3: T_j] 100% pure physics
    ACTIVE_STATE_INDICES = (0, 2, 4, 5)

    def __init__(
        self,
        model: ResidualMLP,
        xu_mean: np.ndarray,
        xu_std: np.ndarray,
        res_mean: np.ndarray,
        res_std: np.ndarray,
        device: str = "cpu",
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device).double()
        self.model.eval()

        self.xu_mean = self._validate_scaler(xu_mean, ResidualMLP.INPUT_DIM, "xu_mean")
        self.xu_std = self._validate_scaler(xu_std, ResidualMLP.INPUT_DIM, "xu_std", positive=True)
        self.res_mean = self._validate_scaler(res_mean, ResidualMLP.OUTPUT_DIM, "res_mean")
        self.res_std = self._validate_scaler(res_std, ResidualMLP.OUTPUT_DIM, "res_std", positive=True)

        # Pre-cache tensor scalers on target device (float64)
        self._xu_mean_t = torch.tensor(self.xu_mean, dtype=torch.float64, device=self.device)
        self._xu_std_t = torch.tensor(self.xu_std, dtype=torch.float64, device=self.device)
        self._res_mean_t = torch.tensor(self.res_mean, dtype=torch.float64, device=self.device)
        self._res_std_t = torch.tensor(self.res_std, dtype=torch.float64, device=self.device)

    @staticmethod
    def _validate_scaler(
        arr: np.ndarray, dim: int, name: str, positive: bool = False
    ) -> np.ndarray:
        """Check a scaler vector's shape and values before it is used."""
        vec = np.asarray(arr, dtype=np.float64)
        if vec.shape != (dim,):
            raise ValueError(f"{name} must have shape ({dim},), got {vec.shape}")
        if not np.all(np.isfinite(vec)):
            raise ValueError(f"{name} contains NaN or Inf values.")
        if positive and np.any(vec <= 0.0):
            raise ValueError(f"{name} must be strictly positive, got {vec}")
        return vec

    # no_grad (not inference_mode) so the same code path can be reused
    # inside autograd-based tools if an exact Jacobian is wanted later.
    @torch.no_grad()
    def predict_delta_xdot(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """
        Predict the 6D unmodeled state-derivative residual vector delta_f(x, u)
        with structural conservation zeros at C_i (index 1) and T_j (index 3).
        """
        x = np.asarray(x, dtype=np.float64)
        u = np.asarray(u, dtype=np.float64)
        if x.shape != (ResidualMLP.STATE_DIM,):
            raise ValueError(f"Expected x of shape ({ResidualMLP.STATE_DIM},), got {x.shape}")
        if u.shape != (ResidualMLP.INPUT_VEC_DIM,):
            raise ValueError(f"Expected u of shape ({ResidualMLP.INPUT_VEC_DIM},), got {u.shape}")
        xu_raw = np.concatenate([x, u])

        xu_t = torch.from_numpy(xu_raw).to(self.device)
        xu_norm = (xu_t - self._xu_mean_t) / self._xu_std_t
        res_norm = self.model(xu_norm)
        res_phys = (res_norm * self._res_std_t + self._res_mean_t).cpu().numpy()

        # Scatter the 4 outputs back into the 6-state layout; C_i and T_j stay zero
        delta_xdot = np.zeros(ResidualMLP.STATE_DIM, dtype=float)
        for out_idx, state_idx in enumerate(self.ACTIVE_STATE_INDICES):
            delta_xdot[state_idx] = res_phys[out_idx]

        return delta_xdot

    def hybrid_odes(
        self,
        t: float,
        x: np.ndarray,
        u: np.ndarray,
        params: ReactorParams,
    ) -> np.ndarray:
        """
        Drop-in replacement for `reactor_odes` inside `MultiRateEKF` and `solve_ivp`:
            dx/dt = f_nominal(x, u) + M * NN_theta(x, u)
        """
        f_nom = np.asarray(reactor_odes(t, x, u, params), dtype=float)
        delta_f = self.predict_delta_xdot(x, u)
        return f_nom + delta_f

    def save(self, checkpoint_path: str | Path) -> None:
        """Save model weights, architecture hyperparameters, and scalers (atomic replace)."""
        path = Path(checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Infer hidden_dim and num_hidden_layers from Sequential structure
        linear_layers = [m for m in self.model.net if isinstance(m, nn.Linear)]
        hidden_dim = linear_layers[0].out_features
        num_hidden_layers = len(linear_layers) - 1

        # Only tensors / ints / dicts so the file loads with weights_only=True.
        payload = {
            "state_dict": self.model.state_dict(),
            "hidden_dim": int(hidden_dim),
            "num_hidden_layers": int(num_hidden_layers),
            "xu_mean": torch.tensor(self.xu_mean, dtype=torch.float64),
            "xu_std": torch.tensor(self.xu_std, dtype=torch.float64),
            "res_mean": torch.tensor(self.res_mean, dtype=torch.float64),
            "res_std": torch.tensor(self.res_std, dtype=torch.float64),
        }
        tmp_path = path.with_name(path.name + ".tmp")
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)  # atomic on the same filesystem
        logger.info("Saved HybridODEWrapper checkpoint to %s", path)

    @classmethod
    def load(cls, checkpoint_path: str | Path, device: str = "cpu") -> "HybridODEWrapper":
        """Load trained ResidualMLP and scalers from disk (no pickle execution)."""
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Hybrid model checkpoint not found: {path}")

        payload = torch.load(path, map_location=device, weights_only=True)
        model = ResidualMLP(
            hidden_dim=int(payload["hidden_dim"]),
            num_hidden_layers=int(payload["num_hidden_layers"]),
        )
        model.load_state_dict(payload["state_dict"])

        return cls(
            model=model,
            xu_mean=payload["xu_mean"].cpu().numpy(),
            xu_std=payload["xu_std"].cpu().numpy(),
            res_mean=payload["res_mean"].cpu().numpy(),
            res_std=payload["res_std"].cpu().numpy(),
            device=device,
        )


if __name__ == "__main__":
    params = ReactorParams(enable_gel_effect=False)
    x_sample = np.array([3.0, 0.01, 360.0, 352.0, 0.005, 3.0])
    u_sample = np.array([params.F_m_nom, params.F_i_nom, params.T_cw0])
    f_pure = reactor_odes(0.0, x_sample, u_sample, params)

    # 1) Zero res_mean: hybrid must equal nominal exactly.
    wrapper = HybridODEWrapper(
        model=ResidualMLP(hidden_dim=32, num_hidden_layers=2),
        xu_mean=np.zeros(9), xu_std=np.ones(9),
        res_mean=np.zeros(4), res_std=np.ones(4),
    )
    f_hyb = wrapper.hybrid_odes(0.0, x_sample, u_sample, params)
    assert np.allclose(f_pure, f_hyb), "Zero-init hybrid ODE must match nominal ODE!"

    # 2) Nonzero res_mean: residual is res_mean on active states, exactly 0 on C_i and T_j.
    rm = np.array([1e-3, 2e-2, 3e-5, 4e-3])
    wrapper2 = HybridODEWrapper(
        model=ResidualMLP(hidden_dim=32, num_hidden_layers=2),
        xu_mean=np.zeros(9), xu_std=np.ones(9),
        res_mean=rm, res_std=np.ones(4),
    )
    d = wrapper2.predict_delta_xdot(x_sample, u_sample)
    assert d[1] == 0.0 and d[3] == 0.0, "C_i and T_j must stay pure physics"
    assert np.allclose(d[list(HybridODEWrapper.ACTIVE_STATE_INDICES)], rm)

    # 3) Save/load round trip.
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        ck = Path(tmp) / "hybrid.pt"
        wrapper2.save(ck)
        w3 = HybridODEWrapper.load(ck)
        assert np.allclose(w3.predict_delta_xdot(x_sample, u_sample), d)

    print("ResidualMLP & HybridODEWrapper sanity checks passed! Max diff:",
          np.max(np.abs(f_pure - f_hyb)))
