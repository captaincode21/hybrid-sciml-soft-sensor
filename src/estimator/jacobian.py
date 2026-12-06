from typing import Callable
import numpy as np
from src.plant.params import ReactorParams


def compute_numerical_jacobian(
    rhs_fn: Callable[[float, np.ndarray, np.ndarray, ReactorParams], np.ndarray],
    x: np.ndarray,
    u: np.ndarray,
    params: ReactorParams,
    t: float = 0.0,
) -> np.ndarray:
    """
    Compute the state Jacobian matrix A = df/dx at (x, u) using central finite differences.

    Designed to accept any ODE right-hand-side function (pure physics `reactor_odes`
    or hybrid `hybrid_odes`), making it reusable across both Step 2 and Step 3.
    """
    x_arr = np.asarray(x, dtype=float)
    u_arr = np.asarray(u, dtype=float)

    if x_arr.ndim != 1:
        raise ValueError(f"Expected 1D state vector x, got shape {x_arr.shape}")

    n = x_arr.size
    A = np.zeros((n, n), dtype=float)

    for j in range(n):
        # Scale step size safely for tiny states (e.g., mu_0 ~ 1e-4) and large states (T ~ 360 K)
        # Note: use abs(x_arr[j]) directly when smaller than 1.0 so mu_0 isn't perturbed by 1e-6 > mu_0
        eps = 1e-6 * abs(x_arr[j]) if abs(x_arr[j]) > 1e-8 else 1e-10

        x_plus = x_arr.copy()
        x_minus = x_arr.copy()
        x_plus[j] += eps
        x_minus[j] -= eps

        f_plus = np.asarray(rhs_fn(t, x_plus, u_arr, params), dtype=float)
        f_minus = np.asarray(rhs_fn(t, x_minus, u_arr, params), dtype=float)

        # Central difference, error is O(eps^2)
        A[:, j] = (f_plus - f_minus) / (2.0 * eps)

    if not np.all(np.isfinite(A)):
        raise FloatingPointError("Non-finite entries encountered in numerical Jacobian A.")

    return A


if __name__ == "__main__":
    from src.plant.kinetics import reactor_odes

    params = ReactorParams(enable_gel_effect=False)
    x_test = np.array([3.5, 0.05, 360.0, 335.0, 0.002, 1.2], dtype=float)
    u_test = np.array([params.F_m_nom, params.F_i_nom, params.T_cw0], dtype=float)

    A_mat = compute_numerical_jacobian(reactor_odes, x_test, u_test, params)
    print("Jacobian A shape:", A_mat.shape)
    print("Jacobian A matrix:\n", np.round(A_mat, 5))
