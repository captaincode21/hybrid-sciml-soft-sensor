from pydantic import BaseModel, Field

# Original (pre-retune) parameter set, kept as a string for reference only.
"""
class ReactorParams(BaseModel):
    #Physical, kinetic, and operating parameters for the continuous MMA polymerization CSTR

    # --- Universal Constants ---
    R: float = Field(default=8.314, gt=0, description="Ideal gas constant [kJ/(kmol*K)]")
    M_m: float = Field(default=100.12, gt=0, description="MMA monomer molecular weight [kg/kmol]")

    # --- Kinetic Pre-Exponential Factors ---
    A_d: float = Field(default=5.95e13, gt=0, description="Initiator decomposition pre-exponential factor [1/s]")
    A_p: float = Field(default=4.92e5, gt=0, description="Chain propagation pre-exponential factor [m^3/(kmol*s)]")
    A_fm: float = Field(default=4.66e9, gt=0, description="Chain transfer to monomer pre-exponential factor [m^3/(kmol*s)]")
    A_tc: float = Field(default=9.80e7, gt=0, description="Termination by combination pre-exponential factor [m^3/(kmol*s)]")
    A_td: float = Field(default=1.08e9, gt=0, description="Termination by disproportionation pre-exponential factor [m^3/(kmol*s)]")

    # --- Kinetic Activation Energies [kJ/kmol] ---
    E_d: float = Field(default=1.23e5, gt=0, description="Initiator decomposition activation energy [kJ/kmol]")
    E_p: float = Field(default=1.82e4, gt=0, description="Chain propagation activation energy [kJ/kmol]")
    E_fm: float = Field(default=7.44e4, gt=0, description="Chain transfer to monomer activation energy [kJ/kmol]")
    E_tc: float = Field(default=2.94e3, gt=0, description="Termination by combination activation energy [kJ/kmol]")
    E_td: float = Field(default=7.01e3, gt=0, description="Termination by disproportionation activation energy [kJ/kmol]")

    # --- Initiator Efficiency & Gel-Effect (Trommsdorff) Parameters ---
    f_star: float = Field(default=0.58, gt=0, le=1.0, description="Initiator efficiency factor [-]")
    enable_gel_effect: bool = Field(
        default=True,
        description="True = Full 'True Plant' physics with gel effect; False = Simplified 'Nominal Model'",
    )
    gel_a1: float = Field(default=2.5, ge=0, description="Linear conversion coefficient for gel-effect factor g_t [-]")
    gel_a2: float = Field(default=3.0, ge=0, description="Quadratic conversion coefficient for gel-effect factor g_t [-]")

    # --- Reactor Geometry & Heat Transfer ---
    V: float = Field(default=0.1, gt=0, description="Reactor liquid volume [m^3]")
    V_j: float = Field(default=0.02, gt=0, description="Cooling jacket volume [m^3]")
    UA: float = Field(default=0.25, gt=0, description="Overall heat transfer coefficient * area [kJ/(K*s)]")

    # --- Thermodynamic Properties ---
    neg_delta_Hp: float = Field(default=5.78e4, gt=0, description="Exothermic heat of polymerization (-Delta H_p) [kJ/kmol]")
    rho_cp: float = Field(default=1500.0, gt=0, description="Reactor fluid density * specific heat capacity [kJ/(m^3*K)]")
    rho_w_cpw: float = Field(default=4184.0, gt=0, description="Cooling water density * specific heat capacity [kJ/(m^3*K)]")

    # --- Nominal Feed Conditions & Flow Rates ---
    F_m_nom: float = Field(default=1.67e-4, gt=0, description="Nominal monomer volumetric feed flow rate [m^3/s]")
    F_i_nom: float = Field(default=1.67e-5, gt=0, description="Nominal initiator volumetric feed flow rate [m^3/s]")
    F_cw_nom: float = Field(default=3.33e-4, gt=0, description="Nominal cooling water volumetric flow rate [m^3/s]")
    C_m_in: float = Field(default=6.0, gt=0, description="Fresh monomer feed concentration [kmol/m^3]")
    C_i_in: float = Field(default=8.0, gt=0, description="Fresh initiator feed concentration [kmol/m^3]")
    T_in: float = Field(default=350.0, gt=0, description="Reactor feed inlet temperature [K]")
    T_cw0: float = Field(default=293.2, gt=0, description="Cooling water inlet temperature [K]")

    # --- Sensor Noise & Sampling Characteristics ---
    sigma_T: float = Field(default=0.35, ge=0, description="Reactor temperature sensor noise std dev [K]")
    sigma_Tj: float = Field(default=0.25, ge=0, description="Jacket temperature sensor noise std dev [K]")
    sigma_Mn_rel: float = Field(default=0.03, ge=0, description="Offline lab Mn relative noise std dev (3%) [-]")
    lab_sample_interval_s: int = Field(default=1200, gt=0, description="Offline lab sampling & delay interval [s] (20 min)")

"""

# Active parameter set, retuned for a single open-loop stable steady state.
from pydantic import BaseModel, Field


class ReactorParams(BaseModel):
    """Physical, kinetic, and operating parameters for the continuous MMA polymerization CSTR."""

    # --- Universal Constants ---
    R: float = Field(default=8.314, gt=0, description="Ideal gas constant [kJ/(kmol*K)]")
    M_m: float = Field(default=100.12, gt=0, description="MMA monomer molecular weight [kg/kmol]")

    # --- Kinetic Pre-Exponential Factors ---
    A_d: float = Field(default=5.95e13, gt=0, description="Initiator decomposition pre-exponential factor [1/s]")
    A_p: float = Field(default=4.92e5, gt=0, description="Chain propagation pre-exponential factor [m^3/(kmol*s)]")
    A_fm: float = Field(default=4.66e9, gt=0, description="Chain transfer to monomer pre-exponential factor [m^3/(kmol*s)]")
    A_tc: float = Field(default=9.80e7, gt=0, description="Termination by combination pre-exponential factor [m^3/(kmol*s)]")
    A_td: float = Field(default=1.08e9, gt=0, description="Termination by disproportionation pre-exponential factor [m^3/(kmol*s)]")

    # --- Kinetic Activation Energies [kJ/kmol] ---
    E_d: float = Field(default=1.23e5, gt=0, description="Initiator decomposition activation energy [kJ/kmol]")
    E_p: float = Field(default=1.82e4, gt=0, description="Chain propagation activation energy [kJ/kmol]")
    E_fm: float = Field(default=7.44e4, gt=0, description="Chain transfer to monomer activation energy [kJ/kmol]")
    E_tc: float = Field(default=2.94e3, gt=0, description="Termination by combination activation energy [kJ/kmol]")
    E_td: float = Field(default=7.01e3, gt=0, description="Termination by disproportionation activation energy [kJ/kmol]")

    # --- Initiator Efficiency & Gel-Effect (Trommsdorff) Parameters ---
    f_star: float = Field(default=0.58, gt=0, le=1.0, description="Initiator efficiency factor [-]")
    enable_gel_effect: bool = Field(
        default=True,
        description="True = Full 'True Plant' physics with gel effect; False = Simplified 'Nominal Model'",
    )
    gel_a1: float = Field(default=2.0, ge=0, description="Linear conversion coefficient for gel-effect factor g_t [-]")
    gel_a2: float = Field(default=2.0, ge=0, description="Quadratic conversion coefficient for gel-effect factor g_t [-]")

    # --- Reactor Geometry & Heat Transfer (retuned: open-loop stable single steady state ~360 K) ---
    V: float = Field(default=0.1, gt=0, description="Reactor liquid volume [m^3]")
    V_j: float = Field(default=0.02, gt=0, description="Cooling jacket volume [m^3]")
    UA: float = Field(default=0.30, gt=0, description="Overall heat transfer coefficient * area [kJ/(K*s)]")

    # --- Thermodynamic Properties ---
    neg_delta_Hp: float = Field(default=5.78e4, gt=0, description="Exothermic heat of polymerization (-Delta H_p) [kJ/kmol]")
    rho_cp: float = Field(default=1500.0, gt=0, description="Reactor fluid density * specific heat capacity [kJ/(m^3*K)]")
    rho_w_cpw: float = Field(default=4184.0, gt=0, description="Cooling water density * specific heat capacity [kJ/(m^3*K)]")

    # --- Nominal Feed Conditions & Flow Rates ---
    F_m_nom: float = Field(default=1.67e-5, gt=0, description="Nominal monomer volumetric feed flow rate [m^3/s] (residence time V/F ~ 1.5 h)")
    F_i_nom: float = Field(default=1.67e-6, gt=0, description="Nominal initiator volumetric feed flow rate [m^3/s]")
    F_cw_nom: float = Field(default=3.33e-4, gt=0, description="Nominal cooling water volumetric flow rate [m^3/s]")
    C_m_in: float = Field(default=6.0, gt=0, description="Fresh monomer feed concentration [kmol/m^3]")
    C_i_in: float = Field(default=0.16, gt=0, description="Fresh initiator feed concentration [kmol/m^3] (gives C_i ~ 0.01 kmol/m^3 in reactor)")
    T_in: float = Field(default=350.0, gt=0, description="Reactor feed inlet temperature [K]")
    T_cw0: float = Field(default=348.5, gt=0, description="Tempered cooling water inlet temperature [K] (puts nominal steady state at T ~ 360 K)")

    # --- Sensor Noise & Sampling Characteristics ---
    sigma_T: float = Field(default=0.35, ge=0, description="Reactor temperature sensor noise std dev [K]")
    sigma_Tj: float = Field(default=0.25, ge=0, description="Jacket temperature sensor noise std dev [K]")
    sigma_Mn_rel: float = Field(default=0.03, ge=0, description="Offline lab Mn relative noise std dev (3%) [-]")
    lab_sample_interval_s: int = Field(default=1200, gt=0, description="Offline lab sampling & delay interval [s] (20 min)")

