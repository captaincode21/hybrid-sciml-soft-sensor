from pathlib import Path
import logging
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)


def plot_sciml_training_diagnostics(
    train_losses: list[float],
    val_losses: list[float],
    y_val_true: np.ndarray,
    y_val_pred: np.ndarray,
    out_path: str | Path = "notebooks/sciml_residual_learning.png",
) -> None:
    """
    Generate a 2-row SciML diagnostic figure:
      - Top: Training & Validation Huber/MSE Learning Curve (log scale)
      - Bottom: 4-Panel Scatter Parity Plot showing learned ODE derivative gaps
                for dCm/dt, dT/dt, dmu0/dt, and dmu1/dt with R^2 legends.
    """
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
    fig = plt.figure(figsize=(15, 9), dpi=140)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.25], hspace=0.38, wspace=0.32)

    # --- Top Panel: Learning Curve spanning all 4 columns ---
    ax_loss = fig.add_subplot(gs[0, :])
    epochs = np.arange(1, len(train_losses) + 1)
    ax_loss.plot(epochs, train_losses, color="#1D3557", lw=2.0, label="Training Normalized Loss")
    ax_loss.plot(
        epochs, val_losses, color="#E63946", lw=2.0, ls="--",
        label="Validation Normalized Loss (Held-Out 20%)"
    )
    ax_loss.set_yscale("log")
    ax_loss.set_xlabel("Training Epoch", fontweight="bold")
    ax_loss.set_ylabel("Normalized Loss (Log Scale)", fontweight="bold")
    ax_loss.set_title(
        "SciML ResidualMLP Training Convergence & Unmodeled Gel-Effect Gap Capture",
        fontsize=13,
        fontweight="bold",
    )
    ax_loss.legend(loc="upper right", frameon=True, facecolor="white")

    # --- Bottom 4 Panels: Residual Parity Scatter Plots per State Derivative ---
    channel_meta = [
        ("Δ dC_m/dt [kmol/(m³·s)]", "Monomer Consumption Gap", "#2A9D8F"),
        ("Δ dT/dt [K/s]", "Exothermic Gel-Heat Gap", "#E76F51"),
        ("Δ dμ₀/dt [kmol/(m³·s)]", "Dead Chain Count Gap", "#3A86FF"),
        ("Δ dμ₁/dt [kmol/(m³·s)]", "Polymer Mass Moment Gap", "#8338EC"),
    ]

    # Subsample the scatter so the panels stay readable
    rng = np.random.default_rng(42)
    n_pts = len(y_val_true)
    idx = rng.choice(n_pts, size=min(n_pts, 600), replace=False)

    for i, (axis_label, title, color) in enumerate(channel_meta):
        ax = fig.add_subplot(gs[1, i])
        yt = y_val_true[idx, i]
        yp = y_val_pred[idx, i]

        # R^2 uses the full validation set, not just the plotted points
        ss_res = np.sum((y_val_true[:, i] - y_val_pred[:, i]) ** 2)
        ss_tot = np.sum((y_val_true[:, i] - np.mean(y_val_true[:, i])) ** 2)
        r2 = 1.0 - (ss_res / max(ss_tot, 1e-24))

        ax.scatter(
            yt, yp, color=color, alpha=0.55, s=22, edgecolors="none",
            label=f"Learned Residual (R² = {r2:.3f})",
        )

        lo = min(yt.min(), yp.min())
        hi = max(yt.max(), yp.max())
        pad = 0.08 * (hi - lo + 1e-12)
        ax.plot(
            [lo - pad, hi + pad], [lo - pad, hi + pad],
            color="#1D3557", ls="--", lw=1.4, label="Ideal 1:1 Fit"
        )

        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel(f"Target {axis_label}", fontsize=8.5)
        ax.set_ylabel(f"Predicted {axis_label}", fontsize=8.5)
        ax.ticklabel_format(style="sci", axis="both", scilimits=(-2, 2))
        ax.legend(loc="upper left", fontsize=8, frameon=True, facecolor="white")

    save_path = Path(out_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    logger.info("Saved SciML residual diagnostics figure to %s", save_path)
    plt.show()


import pandas as pd


def plot_three_way_benchmark(
    fp_csv: str | Path = "data/processed/fp_ekf_baseline.csv",
    lstm_csv: str | Path = "data/processed/blackbox_lstm_test.csv",
    hyb_csv: str | Path = "data/processed/hybrid_sciml_ekf_test.csv",
    warmup_s: int = 60,
    out_path: str | Path = "notebooks/three_way_benchmark.png",
) -> None:
    """
    Generate a 2-panel benchmark figure comparing:
      1. Pure First-Principles EKF
      2. Pure Black-Box LSTM
      3. Hybrid SciML-EKF (with +/- 2-sigma confidence band)
    against unseen ground-truth M_n and sparse 20-minute delayed lab assays.
    """
    df_fp = pd.read_csv(fp_csv)
    df_lstm = pd.read_csv(lstm_csv)[["time_s", "M_n_lstm"]]
    df_hyb = pd.read_csv(hyb_csv)[["time_s", "M_n_est", "M_n_std"]].rename(
        columns={"M_n_est": "M_n_hybrid", "M_n_std": "M_n_hybrid_std"}
    )

    merged = (
        df_fp.rename(columns={"M_n_est": "M_n_fp"})
        .merge(df_lstm, on="time_s", how="inner")
        .merge(df_hyb, on="time_s", how="inner")
    )
    merged = merged[merged["time_s"] >= warmup_s].reset_index(drop=True)
    t_min = merged["time_s"] / 60.0

    y_true = merged["M_n_true"].to_numpy()
    preds = {
        "Pure FP-EKF": merged["M_n_fp"].to_numpy(),
        "Pure Black-Box LSTM": merged["M_n_lstm"].to_numpy(),
        "Hybrid SciML-EKF (Ours)": merged["M_n_hybrid"].to_numpy(),
    }

    rmses = {k: float(np.sqrt(np.mean((y_true - v) ** 2))) for k, v in preds.items()}
    mapes = {k: float(np.mean(np.abs((y_true - v) / y_true)) * 100.0) for k, v in preds.items()}

    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
    fig = plt.figure(figsize=(14, 8.5), dpi=140)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.5, 1.0], hspace=0.35, wspace=0.25)

    # --- Top Panel: Continuous Time-Series Tracking across Unseen Test Run ---
    ax_ts = fig.add_subplot(gs[0, :])
    ax_ts.plot(t_min, y_true / 1000.0, color="#111111", lw=2.3, label="Ground Truth $M_n$ (Hidden)")
    ax_ts.plot(
        t_min, merged["M_n_fp"] / 1000.0,
        color="#E63946", lw=1.6, ls="--", alpha=0.85,
        label=f"Pure FP-EKF (RMSE = {rmses['Pure FP-EKF']:,.0f} kg/kmol)",
    )
    ax_ts.plot(
        t_min, merged["M_n_lstm"] / 1000.0,
        color="#F4A261", lw=1.7, ls="-.",
        label=f"Pure Black-Box LSTM (RMSE = {rmses['Pure Black-Box LSTM']:,.0f} kg/kmol)",
    )
    ax_ts.plot(
        t_min, merged["M_n_hybrid"] / 1000.0,
        color="#0077B6", lw=2.2,
        label=f"Hybrid SciML-EKF [Ours] (RMSE = {rmses['Hybrid SciML-EKF (Ours)']:,.0f} kg/kmol)",
    )

    # Shaded +/- 2-sigma confidence band around Hybrid SciML-EKF
    lower_2s = (merged["M_n_hybrid"] - 2.0 * merged["M_n_hybrid_std"]) / 1000.0
    upper_2s = (merged["M_n_hybrid"] + 2.0 * merged["M_n_hybrid_std"]) / 1000.0
    ax_ts.fill_between(
        t_min, lower_2s, upper_2s,
        color="#0077B6", alpha=0.16, label=r"Hybrid $\pm 2\sigma$ Confidence Band"
    )

    # Sparse 20-minute delayed lab samples
    lab_rows = merged.dropna(subset=["Mn_lab"])
    ax_ts.scatter(
        lab_rows["time_s"] / 60.0, lab_rows["Mn_lab"] / 1000.0,
        color="#D62828", s=70, zorder=6, edgecolor="black", linewidth=0.8,
        label="Delayed Offline Lab Assay (20-min lag)",
    )

    ax_ts.set_title(
        "Unseen Test Run: Real-Time Molecular Weight ($M_n$) Soft-Sensor Benchmark",
        fontsize=13, fontweight="bold", pad=10,
    )
    ax_ts.set_xlabel("Test Simulation Time (Minutes)", fontweight="bold")
    ax_ts.set_ylabel(r"$M_n\ (\times 10^3\ \mathrm{kg/kmol})$", fontweight="bold")
    ax_ts.legend(loc="best", ncol=2, frameon=True, facecolor="white", fontsize=9)

    # --- Bottom Left: RMSE Bar Chart ---
    models = list(rmses.keys())
    colors = ["#E63946", "#F4A261", "#0077B6"]

    ax_rmse = fig.add_subplot(gs[1, 0])
    bars_r = ax_rmse.bar(models, list(rmses.values()), color=colors, width=0.52, edgecolor="black", linewidth=0.7)
    ax_rmse.set_title("Root Mean Square Error — RMSE($M_n$)", fontsize=11, fontweight="bold")
    ax_rmse.set_ylabel("RMSE [kg/kmol] (Lower is Better)", fontweight="bold")
    ax_rmse.set_ylim(0, max(rmses.values()) * 1.18)
    for bar in bars_r:
        h = bar.get_height()
        ax_rmse.text(bar.get_x() + bar.get_width() / 2.0, h, f"{h:,.0f}", ha="center", va="bottom", fontweight="bold", fontsize=9.5)

    # --- Bottom Right: MAPE Bar Chart ---
    ax_mape = fig.add_subplot(gs[1, 1])
    bars_m = ax_mape.bar(models, list(mapes.values()), color=colors, width=0.52, edgecolor="black", linewidth=0.7)
    ax_mape.set_title("Mean Absolute Percentage Error — MAPE($M_n$)", fontsize=11, fontweight="bold")
    ax_mape.set_ylabel("MAPE [%] (Lower is Better)", fontweight="bold")
    ax_mape.set_ylim(0, max(mapes.values()) * 1.18)
    for bar in bars_m:
        h = bar.get_height()
        ax_mape.text(bar.get_x() + bar.get_width() / 2.0, h, f"{h:.2f}%", ha="center", va="bottom", fontweight="bold", fontsize=9.5)

    save_path = Path(out_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    logger.info("Saved 3-way benchmark figure to %s", save_path)
    plt.show()


def plot_fault_detection_stress_test(
    df: pd.DataFrame,
    nis_threshold: float = 16.0,
    out_path: str | Path = "notebooks/fault_detection_stress_test.png",
) -> None:
    """Three panels: corrupted vs true temperatures, NIS against the gate, and M_n for each estimator."""
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True, dpi=140)
    t_min = df["time_s"] / 60.0

    fault_spans = [
        (30.0, 45.0, "#FDE2E4", "Fault 1: +15 K T_meas Spike"),
        (55.0, 70.0, "#E8EAF6", "Fault 2: Slow T_meas Drift"),
        (80.0, 95.0, "#FFF1E6", "Fault 3: Frozen Tj_meas"),
    ]
    for ax in axes:
        for start_m, end_m, color, label in fault_spans:
            ax.axvspan(start_m, end_m, color=color, alpha=0.60, label=label)

    axes[0].plot(t_min, df["T_corrupt"], color="#E63946", lw=1.2, label="Corrupted Reactor Temp $T_{meas}$")
    axes[0].plot(t_min, df["T_true"], color="#1D3557", lw=1.8, label="True Reactor Temp $T_{true}$")
    axes[0].plot(t_min, df["Tj_corrupt"], color="#2A9D8F", lw=1.2, ls="--", label="Corrupted Jacket Temp $T_{j,meas}$")
    axes[0].set_ylabel("Temp [K]", fontweight="bold")
    axes[0].set_title("Grade Transition + NIS Sensor Fault Detection & Isolation Stress Test", fontsize=13, fontweight="bold")
    axes[0].legend(loc="upper left", ncol=3, fontsize=8, frameon=True, facecolor="white")

    axes[1].plot(t_min, np.clip(df["nis_value"], 0, 100), color="#6A4C93", lw=1.5, label="NIS Statistic (clipped at 100)")
    axes[1].axhline(nis_threshold, color="#D62828", ls="--", lw=1.6, label=f"Debounced NIS Gate ({nis_threshold:.1f})")
    axes[1].set_ylabel("NIS [-]", fontweight="bold")
    axes[1].legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")

    axes[2].plot(t_min, df["M_n_true"] / 1000.0, color="#111111", lw=2.2, label="Ground Truth $M_n$ (Grade Shift)")
    if "M_n_fp_corrupt" in df.columns:
        axes[2].plot(t_min, df["M_n_fp_corrupt"] / 1000.0, color="#8D99AE", lw=1.4, ls=":", label="Pure FP-EKF (Unprotected)")
    if "M_n_lstm_corrupt" in df.columns:
        axes[2].plot(t_min, df["M_n_lstm_corrupt"] / 1000.0, color="#F4A261", lw=1.6, ls="-.", label="Black-Box LSTM (Fails Extrapolation)")
    axes[2].plot(t_min, df["M_n_hybrid_unprotected"] / 1000.0, color="#E63946", lw=1.5, ls="--", label="Hybrid EKF (No Watchdog)")
    axes[2].plot(t_min, df["M_n_hybrid_guarded"] / 1000.0, color="#0077B6", lw=2.2, label="Hybrid SciML-EKF + NIS Gate [Ours]")
    axes[2].set_ylabel(r"$M_n\ (\times 10^3\ \mathrm{kg/kmol})$", fontweight="bold")
    axes[2].set_xlabel("Simulation Time (Minutes)", fontweight="bold")
    axes[2].legend(loc="lower left", ncol=2, fontsize=8.5, frameon=True, facecolor="white")

    plt.tight_layout()
    save_path = Path(out_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    logger.info("Saved fault detection stress-test plot to %s", save_path)
    plt.show()
