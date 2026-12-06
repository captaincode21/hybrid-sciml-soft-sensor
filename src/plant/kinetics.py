import numpy as np
from src.plant.params import ReactorParams

#compute the rate kinetics
def compute_rate_kinetics(T: float, Xm: float, params: ReactorParams) -> dict[str, float]:
    """Arrhenius rate constants at T, with the gel-effect correction applied to termination."""
    suffixes = ["d", "p", "fm", "tc", "td"]
    rates = {}

    for s in suffixes:
        A = getattr(params, f"A_{s}")
        E = getattr(params, f"E_{s}")
        rates[f"k_{s}"] = A * np.exp(-E / (params.R * T))

    # Trommsdorff effect: termination slows down as the mix thickens with conversion
    if params.enable_gel_effect:
        g_t = np.exp(-params.gel_a1 * Xm - params.gel_a2 * (Xm ** 2))
        rates["k_tc"] *= g_t
        rates["k_td"] *= g_t
        pass

    return rates


def compute_live_radicals_qssa(k_d:float, k_tc:float, C_i: float,  k_td:float, params: ReactorParams):
    """Total live radical concentration P_0 from the quasi-steady-state assumption."""
    P =  np.sqrt((2 * params.f_star * k_d * max(0.0, C_i)/(k_tc + k_td))) # free radical factor
    return float(P)

def reactor_odes( t: float, x: np.ndarray, u: np.ndarray, params: ReactorParams) -> np.ndarray:
    """
    Right-hand side of the 6 coupled ODEs for the continuous MMA polymerization CSTR.

    States x: [C_m, C_i, T, T_j, mu_0, mu_1]
    Inputs u: [F_m, F_i, T_cw0]
    """
    C_m, C_i, T, T_j, mu_0, mu_1 = x
    F_m, F_i, T_cw0 = u

    # Total volumetric flow rate out of constant-volume CSTR [m^3/s]
    F = F_m + F_i

    # Monomer conversion [-] (guarded against tiny negative numerical noise)
    X_m = max(0.0, 1.0 - (F * C_m) / (F_m * params.C_m_in))

    # Kinetic rate constants & QSSA live radical concentration
    rates = compute_rate_kinetics(T=T, Xm=X_m, params=params)
    k_d = rates["k_d"]
    k_p = rates["k_p"]
    k_fm = rates["k_fm"]
    k_tc = rates["k_tc"]
    k_td = rates["k_td"]

    P_0 = compute_live_radicals_qssa(C_i=C_i, k_d=k_d, k_tc=k_tc, k_td=k_td, params=params)

    # 1. Monomer balance [kmol/(m^3*s)]
    dCm_dt = (F_m * params.C_m_in - F * C_m) / params.V - (k_p + k_fm) * C_m * P_0

    # 2. Initiator balance [kmol/(m^3*s)]
    dCi_dt = (F_i * params.C_i_in - F * C_i) / params.V - k_d * C_i

    # 3. Reactor energy balance [K/s]
    rxn_heat = (params.neg_delta_Hp / params.rho_cp) * k_p * C_m * P_0
    jacket_transfer = (params.UA / (params.rho_cp * params.V)) * (T - T_j)
    dT_dt = (F * (params.T_in - T)) / params.V + rxn_heat - jacket_transfer

    # 4. Cooling jacket energy balance [K/s]
    dTj_dt = (
        (params.F_cw_nom * (T_cw0 - T_j)) / params.V_j + (params.UA / (params.rho_w_cpw * params.V_j)) * (T - T_j))

    # 5. Zeroth dead polymer moment balance [kmol/(m^3*s)]
    dmu0_dt = -(F / params.V) * mu_0 + ( k_fm * C_m + k_td * P_0 + 0.5 * k_tc * P_0) * P_0

    # 6. First dead polymer moment balance [kmol/(m^3*s)]
    dmu1_dt = -(F / params.V) * mu_1 + k_p * C_m * P_0

    return np.array([dCm_dt, dCi_dt, dT_dt, dTj_dt, dmu0_dt, dmu1_dt], dtype=float)


def compute_quality_outputs(x: np.ndarray, u: np.ndarray,params: ReactorParams,) -> dict[str, float]:
    """
    Compute unmeasured product quality indicators from current states x:
    - Monomer conversion X_m [-]
    - Number-average molecular weight M_n [kg/kmol]
    """
    C_m, _, _, _, mu_0, mu_1 = x
    F_m, F_i, _ = u
    F = F_m + F_i

    X_m = max(0.0, 1.0 - (F * C_m) / (F_m * params.C_m_in))
    M_n = params.M_m * (mu_1 / max(mu_0, 1e-12))

    return {"X_m": float(X_m), "M_n": float(M_n)}

