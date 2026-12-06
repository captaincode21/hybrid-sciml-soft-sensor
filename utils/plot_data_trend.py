from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def plot_plant_data(csv_path: str = "data/raw/mma_plant_train.csv") -> None:
    """Four-panel overview of a simulated plant run: inputs, temperatures, conversion and M_n."""
    df = pd.read_csv(csv_path)
    df["time_min"] = df["time_s"] / 60.0

    # Set clean industrial dark-grid styling
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
    fig, axes = plt.subplots(4, 1, figsize=(13, 12), sharex=True, dpi=130)

    # Operating regime phase spans (in minutes) & subtle background highlights
    phases = [
        (0, 30, "#E2ECE9", "Phase 1: Steady Settling"),
        (30, 90, "#FDE2E4", "Phase 2: +30% Initiator Step (Gel Effect)"),
        (90, 150, "#FFF1E6", "Phase 3: -20% Fi + Cooling Drift"),
        (150, df["time_min"].max(), "#E8EAF6", "Phase 4: Feed Oscillations"),
    ]

    for ax in axes:
        for start, end, color, _ in phases:
            if start < df["time_min"].max():
                ax.axvspan(start, min(end, df["time_min"].max()), color=color, alpha=0.45, zorder=0)

    # Add phase labels cleanly across the top panel
    for start, end, _, label in phases:
        if start < df["time_min"].max():
            mid = (start + min(end, df["time_min"].max())) / 2.0
            axes[0].text(
                mid, 0.92, label,
                transform=axes[0].get_xaxis_transform(),
                ha="center", va="top", fontsize=9, fontweight="bold",
                color="#1D3557", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.8)
            )

    # --- Panel 1: Manipulated & Disturbance Inputs (Fi and T_cw0) ---
    ax1 = axes[0]
    ax1_twin = ax1.twinx()
    l1 = ax1.plot(df["time_min"], df["F_i"] * 1e5, color="#1D3557", lw=1.6, label="Initiator Flow Fi (×10⁻⁵ m³/s)")
    l2 = ax1_twin.plot(df["time_min"], df["T_cw0"], color="#E63946", lw=1.8, ls="--", label="Cooling Water Inlet T_cw0 (K)")
    ax1.set_ylabel("Fi (×10⁻⁵ m³/s)", color="#1D3557", fontweight="bold")
    ax1_twin.set_ylabel("T_cw0 (K)", color="#E63946", fontweight="bold")
    ax1_twin.grid(False)
    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc="lower left", frameon=True, facecolor="white")
    ax1.set_title("MMA Polymerization Virtual Plant — Multi-Regime Trajectory & Sensor Latency", fontsize=13, fontweight="bold", pad=12)

    # --- Panel 2: Fast Primary Sensors (1s Noisy T vs. True T) ---
    ax2 = axes[1]
    ax2.plot(df["time_min"], df["T_meas"], color="#90E0EF", alpha=0.65, lw=0.8, label="Noisy Reactor Temp Sensor T_meas (1s)")
    ax2.plot(df["time_min"], df["T_true"], color="#0077B6", lw=2.0, label="True Reactor Temp T_true (Ground Truth)")
    ax2.plot(df["time_min"], df["Tj_true"], color="#2A9D8F", lw=1.8, ls="-.", label="True Jacket Temp Tj_true")
    ax2.set_ylabel("Temperature (K)", fontweight="bold")
    ax2.legend(loc="upper left", frameon=True, facecolor="white")

    # --- Panel 3: Hidden Monomer Conversion (X_m) ---
    ax3 = axes[2]
    ax3.plot(df["time_min"], df["X_m_true"] * 100.0, color="#6A4C93", lw=2.2, label="True Monomer Conversion X_m (%)")
    ax3.set_ylabel("Conversion (%)", fontweight="bold")
    ax3.legend(loc="upper left", frameon=True, facecolor="white")

    # --- Panel 4: Product Quality — True M_n vs. Sparse 20-Min Delayed Lab Samples ---
    ax4 = axes[3]
    ax4.plot(df["time_min"], df["M_n_true"] / 1000.0, color="#118AB2", lw=2.2, label="True Molecular Weight M_n (Ground Truth)")
    lab_df = df.dropna(subset=["Mn_lab"])
    ax4.scatter(
        lab_df["time_min"], lab_df["Mn_lab"] / 1000.0,
        color="#D62828", s=75, zorder=5, edgecolor="black", linewidth=0.8,
        label="Delayed Offline Lab Assay Mn_lab (20-min lag)"
    )
    ax4.set_ylabel("M_n (×10³ kg/kmol)", fontweight="bold")
    ax4.set_xlabel("Simulation Time (Minutes)", fontweight="bold")
    ax4.legend(loc="upper left", frameon=True, facecolor="white")

    plt.tight_layout()
    out_img = Path("notebooks/plant_sanity_check.png")
    out_img.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_img, dpi=150)
    print(f"Saved sanity check plot to {out_img}")
    plt.show()


if __name__ == "__main__":
    plot_plant_data("data/raw/mma_plant_train.csv")
