# Hybrid Physics-Informed Soft Sensor & Fault Detector for Continuous MMA Polymerization

A fault-tolerant **Scientific Machine Learning (SciML)** soft sensor that estimates unmeasured polymer quality attributes, **monomer conversion (\(X_m\))** and **number-average molecular weight (\(M_n\))**, every **1 second** across **20-minute offline QC lab blind gaps**, while detecting and isolating thermocouple faults in real time.

---

## 1. Industrial Problem & Motivation
In continuous polymer manufacturing (PMMA, polyethylene, polypropylene), hardware sensors (**reactor temperature T**, **cooling jacket temperature \(T_j\)**, and **feed flowrates \(F_m, F_i, T_{cw0}\)**) sample at **1 Hz**. However, critical product quality metrics (\(X_m, M_n\)) rely on offline laboratory assays with a **20-minute (1,200 s) sampling and analysis dead-time**.

- **Why Pure First-Principles Models Drift:** Simplified mechanistic ODEs omit nonlinear viscosity-induced termination suppression (**Trommsdorff / gel effect**), causing ~15% molecular weight saw-tooth drift between lab samples.
- **Why Pure Black-Box ML Fails in Plants:** Data-driven neural networks (LSTMs) memorize narrow training envelopes, fail out-of-distribution during industrial product grade transitions, and propagate sensor spikes directly into quality estimates.
- **Our Solution (Hybrid SciML-EKF + NIS Watchdog):** Embeds a conservation-masked PyTorch `ResidualMLP` inside a **Continuous-Discrete Multi-Rate Extended Kalman Filter (CD-EKF)** with **Sample-State Rollback & Replay** for delayed lab assimilation and a **Chi-Square NIS + Shadow Observer Watchdog** for single-sensor fault quarantine.

---

## 2. Quantitative Benchmark Results

### Scenario A: Nominal Unseen Open-Loop Test Run (Healthy Sensors)

| Model Architecture | \(\text{RMSE}(M_n)\) [kg/kmol] | \(\text{MAPE}(M_n)\) | \(\text{RMSE}(X_m)\) |
| :--- | :---: | :---: | :---: |
| **1. Pure First-Principles EKF** *(Nominal ODEs, no gel effect)* | `9,208.9` | `14.99%` | `0.2890` |
| **2. Pure Black-Box LSTM** *(1.5-hr window, zero physics)* | `1,847.6` | `2.61%` | — |
| **3. Hybrid SciML-EKF [Proposed]** *(ODEs + ResidualMLP)* | **`5,651.3`** | **`5.65%`** | **`0.0432`** |

### Scenario B: Industrial Grade Transition (`+65%` \(F_i\)) + Sensor Faults (`+15 K` Spike, Drift, Freeze)

| Model Architecture | \(\text{RMSE}(M_n)\) [kg/kmol] | Post-Transition Settled RMSE | Key Takeaway |
| :--- | :---: | :---: | :--- |
| **1. Pure Black-Box LSTM** | `20,573.9` | `26,815.0` | Trapped near training mean (~58k); fails extrapolation |
| **2. Pure First-Principles EKF** | `12,942.5` | `18,219.0` | Unmodeled gel heat + corrupted sensor updates |
| **3. Unprotected Hybrid EKF** | `9,293.9` | — | Extrapolates grade shift, pulled off by sensor faults |
| **4. Guarded Hybrid SciML-EKF [Ours]** | **`5,721.6`** | **`710.0`** | **-72.2% error vs. LSTM; isolates faulty channels live** |

---

## 3. Repository Structure
```text
HYBRID-SENSOR-P1/
├── data/
│   ├── raw/                  # Simulated 1 Hz virtual plant runs (train & test)
│   └── processed/            # Benchmark prediction traces
├── models/                   # Saved PyTorch checkpoints (hybrid_residual.pt, blackbox_lstm.pt)
├── notebooks/                # Training parity plots, 3-way benchmark & FDI stress-test figures
├── src/
│   ├── plant/                # Stiff BDF CSTR simulator, kinetics, QSSA radical balance
│   ├── estimator/            # Central finite-difference Jacobian & MultiRateEKF (expm + rollback)
│   ├── sciml/                # Conservation-masked ResidualMLP, training pipeline, BlackBoxLSTM
│   ├── fault_detection/      # NIS Chi-Square gate, Shadow Thermal Drift Observer, Freeze detector
│   └── app/                  # Interactive Streamlit Digital Twin SCADA & FastAPI microservice
└── utils/                    # Publication-quality diagnostic & benchmark plotting utilities
```

---

## 4. Quickstart Commands
```bash
# 1. Generate virtual plant training & unseen test datasets
python -m src.plant.simulator

# 2. Run Pure First-Principles EKF baseline
python -m src.estimator.ekf

# 3. Train Hybrid SciML ResidualMLP & evaluate on unseen test run
python -m src.sciml.train_hybrid

# 4. Train Pure Black-Box LSTM & print 3-way benchmark
python -m src.sciml.baseline_lstm

# 5. Run Grade Transition + Sensor Fault Injection Stress Test
python -m src.fault_detection.innovation_gate

# 6. Launch Interactive Digital Twin SCADA Dashboard
streamlit run src/app/dashboard.py

# 7. Launch Production FastAPI Soft-Sensor Service
uvicorn src.app.api:app --reload
```
