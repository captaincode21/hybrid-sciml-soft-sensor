from pathlib import Path
import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from src.plant.params import ReactorParams

logger = logging.getLogger(__name__)


class BlackBoxLSTM(nn.Module):
    """
    Pure data-driven (black-box) sequence-to-one LSTM soft sensor.
    Maps a subsampled residence-time window (~1.5 hours at 30s stride = 180 steps)
    of online sensors [F_m, F_i, T_cw0, T_meas, Tj_meas] directly to M_n
    without any first-principles physics equations.
    """

    FEATURE_COLS = ["F_m", "F_i", "T_cw0", "T_meas", "Tj_meas"]

    def __init__(
        self,
        input_dim: int = 5,
        hidden_dim: int = 32,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
        )

    def forward(self, seq_x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(seq_x)
        return self.head(out[:, -1, :]).squeeze(-1)


def _build_subsampled_window(
    X_norm: np.ndarray,
    end_idx: int,
    num_steps: int,
    stride: int,
) -> np.ndarray:
    """
    Extract a backward-looking subsampled window ending at `end_idx` with step `stride`,
    left-padding with X_norm[0] if `end_idx` is earlier than the full lookback span.
    """
    indices = end_idx - np.arange(num_steps - 1, -1, -1) * stride
    clamped_indices = np.clip(indices, 0, len(X_norm) - 1)
    return X_norm[clamped_indices]


def extract_sparse_lab_windows(
    df: pd.DataFrame,
    num_steps: int,
    stride: int,
    lag_steps: int,
    x_mean: np.ndarray,
    x_std: np.ndarray,
    y_mean: float,
    y_std: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Align each delayed offline lab assay Mn_lab(t_k) with the historical subsampled
    sensor window ending at `t_k - lag_steps` (when the sample was physically drawn).
    """
    X_raw = df[BlackBoxLSTM.FEATURE_COLS].to_numpy(dtype=np.float32)
    X_norm = (X_raw - x_mean) / x_std
    mn_lab = df["Mn_lab"].to_numpy(dtype=np.float32)

    sequences: list[np.ndarray] = []
    targets: list[float] = []
    dropped_early = 0

    for k in range(len(df)):
        if np.isnan(mn_lab[k]):
            continue

        sample_idx = k - lag_steps
        if sample_idx < 0:
            dropped_early += 1
            continue

        win = _build_subsampled_window(X_norm, end_idx=sample_idx, num_steps=num_steps, stride=stride)
        sequences.append(win)
        targets.append((float(mn_lab[k]) - y_mean) / y_std)

    if dropped_early > 0:
        logger.info("Dropped %d lab sample(s) whose sampling instant preceded t=0.", dropped_early)

    if not sequences:
        raise ValueError("No valid delayed lab sample windows found in training dataset.")

    return np.asarray(sequences, dtype=np.float32), np.asarray(targets, dtype=np.float32)


def train_and_evaluate_blackbox_lstm(
    train_csv: str | Path = "data/raw/mma_plant_train.csv",
    test_csv: str | Path = "data/raw/mma_plant_test.csv",
    output_csv: str | Path = "data/processed/blackbox_lstm_test.csv",
    checkpoint_out: str | Path = "models/blackbox_lstm.pt",
    window_seconds: int = 5400,  # Full ~1.5-hour CSTR residence-time history
    stride_s: int = 30,          # Subsampled every 30s -> 180 sequence steps
    epochs: int = 350,
    lr: float = 3e-3,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Train the Pure Black-Box LSTM strictly on `mma_plant_train.csv` (sparse Mn_lab targets)
    with held-out validation early stopping, and evaluate on `mma_plant_test.csv`.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    params = ReactorParams()
    # Lab results arrive one sampling interval after the sample is drawn
    lag_steps = int(getattr(params, "lab_delay_s", params.lab_sample_interval_s))
    num_steps = max(1, window_seconds // stride_s)

    df_train = pd.read_csv(train_csv)
    df_test = pd.read_csv(test_csv)

    # Fit feature scalers strictly on training online sensors
    X_train_raw = df_train[BlackBoxLSTM.FEATURE_COLS].to_numpy(dtype=np.float32)
    x_mean = X_train_raw.mean(axis=0)
    x_std = np.where(X_train_raw.std(axis=0) < 1e-12, 1.0, X_train_raw.std(axis=0))

    # Fit target scaler strictly on observed training lab assays
    valid_labs = df_train["Mn_lab"].dropna().to_numpy(dtype=np.float32)
    y_mean = float(valid_labs.mean())
    y_std = float(max(valid_labs.std(), 100.0))  # floor keeps the scaling sane if the lab values barely move

    X_seq, y_seq = extract_sparse_lab_windows(
        df=df_train,
        num_steps=num_steps,
        stride=stride_s,
        lag_steps=lag_steps,
        x_mean=x_mean,
        x_std=x_std,
        y_mean=y_mean,
        y_std=y_std,
    )
    logger.info(
        "Extracted %d sparse lab windows (%d steps @ %ds stride = %.1f hr lookback) from %s",
        len(X_seq), num_steps, stride_s, window_seconds / 3600.0, train_csv,
    )

    # Hold out last 20% of labeled windows for validation early stopping
    n_val = max(2, int(round(0.2 * len(X_seq))))
    X_tr, X_val = X_seq[:-n_val], X_seq[-n_val:]
    y_tr, y_val = y_seq[:-n_val], y_seq[-n_val:]

    hidden_dim = 32
    num_layers = 2
    model = BlackBoxLSTM(
        input_dim=len(BlackBoxLSTM.FEATURE_COLS),
        hidden_dim=hidden_dim,
        num_layers=num_layers,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    criterion = nn.MSELoss()

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=min(8, len(X_tr)),
        shuffle=True,
    )

    best_val_loss = float("inf")
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for bx, by in train_loader:
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item() * len(bx)

        model.eval()
        with torch.no_grad():
            val_pred = model(torch.from_numpy(X_val))
            val_loss = float(criterion(val_pred, torch.from_numpy(y_val)).item())

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 70 == 0 or epoch == 1:
            logger.info(
                "Black-Box LSTM Epoch %3d/%d | Train MSE: %.5f | Val MSE: %.5f",
                epoch, epochs, epoch_loss / len(X_tr), val_loss,
            )

    model.load_state_dict(best_state)

    # Save complete model architecture & scaling metadata
    ckpt_path = Path(checkpoint_out)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "feature_cols": BlackBoxLSTM.FEATURE_COLS,
            "input_dim": len(BlackBoxLSTM.FEATURE_COLS),
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "window_seconds": window_seconds,
            "stride_s": stride_s,
            "x_mean": x_mean,
            "x_std": x_std,
            "y_mean": y_mean,
            "y_std": y_std,
        },
        ckpt_path,
    )

    # Continuous 1-second inference on unseen test dataset
    model.eval()
    X_test_raw = df_test[BlackBoxLSTM.FEATURE_COLS].to_numpy(dtype=np.float32)
    X_test_norm = (X_test_raw - x_mean) / x_std

    # One window per second, the same way it would run online
    all_windows = np.asarray(
        [
            _build_subsampled_window(X_test_norm, end_idx=k, num_steps=num_steps, stride=stride_s)
            for k in range(len(df_test))
        ],
        dtype=np.float32,
    )

    with torch.no_grad():
        preds_norm = model(torch.from_numpy(all_windows)).numpy()

    mn_pred = preds_norm * y_std + y_mean
    out_df = df_test.copy()
    out_df["M_n_lstm"] = mn_pred

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    rmse_lstm = float(np.sqrt(np.mean((out_df["M_n_true"] - out_df["M_n_lstm"]) ** 2)))
    print(f"\n[UNSEEN TEST SET] Pure Black-Box LSTM -> RMSE(M_n): {rmse_lstm:,.1f} kg/kmol")
    return out_df


def print_three_way_benchmark(warmup_s: int = 60) -> None:
    """
    Merge Pure FP-EKF, Pure Black-Box LSTM, and Hybrid SciML-EKF strictly on `time_s`
    (after initial filter warmup) so every model is scored on the exact same rows.
    """
    fp_path = Path("data/processed/fp_ekf_baseline.csv")
    lstm_path = Path("data/processed/blackbox_lstm_test.csv")
    hyb_path = Path("data/processed/hybrid_sciml_ekf_test.csv")

    if not (fp_path.exists() and lstm_path.exists() and hyb_path.exists()):
        logger.warning("One or more benchmark CSVs missing; skipping 3-way summary table.")
        return

    df_fp = pd.read_csv(fp_path)[["time_s", "M_n_true", "M_n_est"]].rename(columns={"M_n_est": "M_n_fp"})
    df_lstm = pd.read_csv(lstm_path)[["time_s", "M_n_lstm"]]
    df_hyb = pd.read_csv(hyb_path)[["time_s", "M_n_est"]].rename(columns={"M_n_est": "M_n_hybrid"})

    merged = df_fp.merge(df_lstm, on="time_s", how="inner").merge(df_hyb, on="time_s", how="inner")
    merged = merged[merged["time_s"] >= warmup_s].reset_index(drop=True)

    def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
        rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
        mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0)
        return rmse, mape


    y_true = merged["M_n_true"].to_numpy()
    rmse_fp, mape_fp = calc_metrics(y_true, merged["M_n_fp"].to_numpy())
    rmse_lstm, mape_lstm = calc_metrics(y_true, merged["M_n_lstm"].to_numpy())
    rmse_hyb, mape_hyb = calc_metrics(y_true, merged["M_n_hybrid"].to_numpy())
    print("\n" + "=" * 72)
    print(f"3-WAY BENCHMARK ON ALIGNED UNSEEN TEST SET (N = {len(merged)} samples, t >= {warmup_s}s)")
    print("=" * 72)
    print(f"{'Model Architecture':<34} | {'RMSE(M_n) [kg/kmol]':>19} | {'MAPE [%]':>10}")
    print("-" * 72)
    print(f"{'1. Pure First-Principles EKF':<34} | {rmse_fp:>19,.1f} | {mape_fp:>9.2f}%")
    print(f"{'2. Pure Black-Box LSTM (1.5h win)':<34} | {rmse_lstm:>19,.1f} | {mape_lstm:>9.2f}%")
    print(f"{'3. Hybrid SciML-EKF (Ours)':<34} | {rmse_hyb:>19,.1f} | {mape_hyb:>9.2f}%")
    print("=" * 72)
    print("Note: Pure Black-Box LSTM uses online sensors only (no offline lab assimilation).")

if __name__ == "__main__":
  logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
  train_and_evaluate_blackbox_lstm()
  print_three_way_benchmark()