# Changes: plant retune and FP-EKF fixes (2026-12-03)

## Results (test run, `python -m src.estimator.ekf`)

| | Before (your upload) | After |
|---|---|---|
| Plant T range | 347 → **540 K** (runaway at t ≈ 656 s) | 358.9 – 365.3 K (train: 359.5 – 371.0 K) |
| Plant X_m | → 1.000 | 0.53 – 0.60 (train: 0.53 – 0.70) |
| Plant M_n | 50,000 → ~560 | 55k – 61k (train: 51k – 61k) |
| RMSE(M_n) | **1,331,115** kg/kmol | **9,218** kg/kmol (15.7 %) |
| RMSE(X_m) | 0.1593 | 0.289 (≈ the gel-effect gap, see below) |
| μ0 floor hits | 382 samples | 0 |

The pure FP-EKF error that remains is the **intended, structural gel-effect mismatch**. Under the same inputs the gel-free nominal model sits at X ≈ 0.27 and M_n ≈ 51k, while the plant sits at X ≈ 0.54 and M_n ≈ 61k. Lab updates pull M_n up every 20 min, and the nominal model then drifts back down, which gives the saw-tooth. This is the gap the residual MLP in Step 3 should close.

## `src/plant/params.py`

| Parameter | Old | New | Why |
|---|---|---|---|
| F_m_nom, F_i_nom | 1.67e-4, 1.67e-5 | **1.67e-5, 1.67e-6** | Residence time 9 min → ~1.5 h. With these kinetics, X_m 0.35–0.75 and M_n 30k–90k cannot both hold at τ = 9 min: (chain length)·X/(1−X) ≈ k_p²·C_m·τ/(k_t·g), which is ~15 at τ = 9 min, while the target needs ~500. |
| C_i_in | 8.0 | **0.16** | Gives C_i ≈ 0.01 kmol/m³ in the reactor, a realistic initiator level. Before it was ~0.7. |
| gel_a1, gel_a2 | 8, 12 | **2, 2** | g_t(0.54) ≈ 0.19, so the gel effect is clear but gives a single steady state. With 8/12 the plant has only an ignited state; with strong gel generally you get isothermal multiplicity. |
| UA | 0.195 | **0.30** | More heat-removal margin. The open loop is stable with a single steady state in every input phase. |
| T_cw0 | 310 | **348.5** | Puts the nominal steady state at T ≈ 360 K. |

No temperature controller was needed. A heat-balance check shows one stable steady state (T ≈ 360–369 K) for every phase of the input profile.

## `src/plant/simulator.py`

- New `find_steady_state(params, u)` function. The plant now starts at its own steady state instead of the old arbitrary x0, whose C_i of 0.005 caused a long initiator build-up and then ignition.
- Process noise is rescaled as `PROCESS_STD` (class constant). The old C_i noise of 1e-4/s was about 50 % of the new C_i level.

## `src/estimator/ekf.py`

1. **`F_k = expm(A_k*dt)`** replaces `I + A_k*dt`. This is the fix for the 1.3 million RMSE.
2. **Delayed lab update is now a true sample-state recalculation.** The filter rolls back to the stored posterior (x, P) at the sampling instant, applies the lab update there, and replays the stored inputs and T/Tj measurements forward to now. Before, H was taken at the old state but the *current* P was used, and the alignment was off by one step. The 50 % μ0 step limiter and the 100 kg/kmol R floor are gone because they are no longer needed.
3. Clamps: C_m ≤ C_m_in and C_i ≤ C_i_in, which are the physical maxima. Before they were 1.5×. MIN_MU0 is now 1e-6 (operating μ0 ≈ 5e-3).
4. Initial estimate = steady state of the **nominal** (gel-free) model at the first inputs, with T/Tj from the sensors. It no longer uses any plant knowledge.
5. P0 and Q are moved to `FP_EKF_P0_STD` and `FP_EKF_Q_STD` and tuned on the **train** set only. A large Q on T (0.3 K) absorbs the gel heat mismatch. Small Q on C_m and C_i stops the filter from "explaining" the extra heat by pushing C_m the wrong way. `run_fp_ekf_baseline()` also accepts `p0_std` / `q_std` overrides.

The states are not rescaled. With the plant in range, P stays well conditioned in float64, and the Joseph form already keeps it symmetric and positive definite.

## Data

`data/raw/*.csv` and `data/processed/fp_ekf_baseline.csv` are regenerated with the new code. `notebooks/plant_sanity_check.png` is still your old image; rerun your notebook to refresh it.
