from pathlib import Path
import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from src.plant.params import ReactorParams
from src.plant.kinetics import reactor_odes
from src.plant.simulator import find_steady_state
from src.estimator.ekf import MultiRateEKF, FP_EKF_P0_STD
from src.sciml.residual_nn import ResidualMLP, HybridODEWrapper
from utils.plotting import plot_sciml_training_diagnostics

logger = logging.getLogger(__name__)

# Tighter process noise Q for the Hybrid EKF since ResidualMLP now accounts for the gel-effect mismatch
HYBRID_EKF_Q_STD = (1e-4, 1e-5, 0.05, 0.03, 1e-6, 1e-3)


def build_residual_dataset(
    train_csv: str | Path = "data/raw/mma_plant_train.csv",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Construct clean, sawtooth-free (XU, Y_res) training pairs strictly from
    `mma_plant_train.csv` (leaving `mma_plant_test.csv` 100% untouched):
      - Evaluates exact unmodeled derivative residual:
            r_target = M^T * (f_true(x_true, u) - f_nominal(x_true, u))
        which isolates the exact continuous Trommsdorff gel-effect physics across
        [dCm/dt, dT/dt, dmu0/dt, dmu1/dt] without EKF lab-update sawtooth artifacts.
    """
    csv_path = Path(train_csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"Training dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    true_params = ReactorParams(enable_gel_effect=True)
    nominal_params = ReactorParams(enable_gel_effect=False)

    state_cols = ["C_m_true", "C_i_true", "T_true", "Tj_true", "mu_0_true", "mu_1_true"]
    input_cols = ["F_m", "F_i", "T_cw0"]

    X_true = df[state_cols].to_numpy(dtype=float)
    U_inputs = df[input_cols].to_numpy(dtype=float)
    times = df["time_s"].to_numpy(dtype=float)

    n_samples = len(df)
    raw_residual = np.zeros_like(X_true)

    # Same true state with and without the gel effect; the difference is what the net learns
    for k in range(n_samples):
        f_true = reactor_odes(times[k], X_true[k], U_inputs[k], true_params)
        f_nom = reactor_odes(times[k], X_true[k], U_inputs[k], nominal_params)
        raw_residual[k] = f_true - f_nom

    active_idx = list(HybridODEWrapper.ACTIVE_STATE_INDICES)
    XU = np.hstack([X_true, U_inputs])
    Y_res = raw_residual[:, active_idx]

    return XU, Y_res


def stratified_block_split(
    XU: np.ndarray,
    Y: np.ndarray,
    val_fraction: float = 0.2,
    block_size: int = 60,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split sequential time-series data by contiguous 60-second blocks so both
    training and validation sets cover all operating regimes evenly without
    single-second neighbor leakage.
    """
    n = len(XU)
    n_blocks = n // block_size
    rng = np.random.default_rng(seed)
    block_indices = rng.permutation(n_blocks)

    n_val_blocks = max(1, int(round(n_blocks * val_fraction)))
    val_blocks = set(block_indices[:n_val_blocks].tolist())

    train_mask = np.zeros(n, dtype=bool)
    val_mask = np.zeros(n, dtype=bool)

    for b in range(n_blocks):
        start = b * block_size
        end = start + block_size
        if b in val_blocks:
            val_mask[start:end] = True
        else:
            train_mask[start:end] = True

    return XU[train_mask], XU[val_mask], Y[train_mask], Y[val_mask]


def evaluate_hybrid_ekf_on_test(
    wrapper: HybridODEWrapper,
    test_csv: str | Path = "data/raw/mma_plant_test.csv",
    output_csv: str | Path = "data/processed/hybrid_sciml_ekf_test.csv",
) -> pd.DataFrame:
    """
    Run the trained Hybrid SciML-EKF (Nominal ODEs + ResidualMLP) on the unseen
    `mma_plant_test.csv` run and save predictions for final 3-way benchmarking.
    """
    csv_path = Path(test_csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"Test dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    nominal_params = ReactorParams(enable_gel_effect=False)

    u0 = np.array([df["F_m"].iloc[0], df["F_i"].iloc[0], df["T_cw0"].iloc[0]], dtype=float)
    x0_est = find_steady_state(nominal_params, u0)
    x0_est[2] = df["T_meas"].iloc[0]
    x0_est[3] = df["Tj_meas"].iloc[0]

    P0 = np.diag(np.asarray(FP_EKF_P0_STD, dtype=float) ** 2)
    Q = np.diag(np.asarray(HYBRID_EKF_Q_STD, dtype=float) ** 2)

    ekf = MultiRateEKF(
        params=nominal_params,
        x0=x0_est,
        P0=P0,
        Q=Q,
        rhs_fn=wrapper.hybrid_odes,
    )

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

    rmse_mn = float(np.sqrt(np.mean((merged["M_n_true"] - merged["M_n_est"]) ** 2)))
    rmse_xm = float(np.sqrt(np.mean((merged["X_m_true"] - merged["X_m_est"]) ** 2)))
    print(
        f"\n[UNSEEN TEST SET] Hybrid SciML-EKF -> "
        f"RMSE(M_n): {rmse_mn:,.1f} kg/kmol | RMSE(X_m): {rmse_xm:.4f}"
    )

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_path, index=False)
    logger.info("Saved Hybrid SciML-EKF test predictions to %s", out_path)

    return merged


def train_residual_model(
    train_csv: str | Path = "data/raw/mma_plant_train.csv",
    test_csv: str | Path = "data/raw/mma_plant_test.csv",
    checkpoint_out: str | Path = "models/hybrid_residual.pt",
    epochs: int = 200,
    batch_size: int = 128,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
) -> HybridODEWrapper:
    """Train ResidualMLP on clean gel-effect residuals, save diagnostics, and evaluate on test set."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    logger.info("Extracting clean gel-effect residual targets from %s...", train_csv)
    XU, Y_res = build_residual_dataset(train_csv=train_csv)

    XU_train, XU_val, Y_train, Y_val = stratified_block_split(
        XU, Y_res, val_fraction=0.2, block_size=60, seed=seed
    )

    xu_mean = XU_train.mean(axis=0)
    # Constant columns would give a zero std, so fall back to 1
    xu_std = np.where(XU_train.std(axis=0) < 1e-12, 1.0, XU_train.std(axis=0))
    res_mean = Y_train.mean(axis=0)
    res_std = np.where(Y_train.std(axis=0) < 1e-12, 1.0, Y_train.std(axis=0))

    XU_train_n = torch.tensor((XU_train - xu_mean) / xu_std, dtype=torch.float32)
    Y_train_n = torch.tensor((Y_train - res_mean) / res_std, dtype=torch.float32)
    XU_val_n = torch.tensor((XU_val - xu_mean) / xu_std, dtype=torch.float32)
    Y_val_n = torch.tensor((Y_val - res_mean) / res_std, dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(XU_train_n, Y_train_n), batch_size=batch_size, shuffle=True)

    model = ResidualMLP(hidden_dim=32, num_hidden_layers=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.HuberLoss(delta=1.0)

    train_losses: list[float] = []
    val_losses: list[float] = []
    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        batch_loss = 0.0
        for bx, by in train_loader:
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            batch_loss += loss.item() * len(bx)

        train_loss = batch_loss / len(XU_train_n)
        scheduler.step()

        model.eval()
        with torch.inference_mode():
            val_pred_n = model(XU_val_n)
            val_loss = float(criterion(val_pred_n, Y_val_n).item())

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # Keep the best validation weights, not the last epoch
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 40 == 0 or epoch == 1:
            logger.info(
                "Epoch %3d/%d | Train Loss: %.5f | Val Loss: %.5f",
                epoch, epochs, train_loss, val_loss,
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.inference_mode():
        y_val_pred_phys = model(XU_val_n).numpy() * res_std + res_mean

    plot_sciml_training_diagnostics(
        train_losses=train_losses,
        val_losses=val_losses,
        y_val_true=Y_val,
        y_val_pred=y_val_pred_phys,
        out_path="notebooks/sciml_residual_learning.png",
    )

    wrapper = HybridODEWrapper(
        model=model,
        xu_mean=xu_mean,
        xu_std=xu_std,
        res_mean=res_mean,
        res_std=res_std,
    )
    wrapper.save(checkpoint_out)

    # Evaluate final performance on the untouched test run
    evaluate_hybrid_ekf_on_test(wrapper=wrapper, test_csv=test_csv)
    return wrapper


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train_residual_model()