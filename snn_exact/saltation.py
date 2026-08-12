"""snn_exact/saltation.py: Saltation matrix (hybrid jump calculus) for exact SNN gradients across general resets."""

import numpy as np
from numba import njit


@njit(cache=True)
def compute_saltation_vecs(du_dt_before, du_dt_after, normal_vec):
    """Compute rank-1 saltation vectors (v, w) for state jump: S = I + v * w^T.

    Parameters:
      du_dt_before: (N,) membrane potential derivative right before reset (u_dot^-)
      du_dt_after:  (N,) membrane potential derivative right after reset (u_dot^+)
      normal_vec:   (N,) boundary gradient normal (e.g. e_i for u_i = theta)

    Returns:
      v: (N,) jump direction vector = (u_dot^+ - u_dot^-) / (n^T * u_dot^-)
      w: (N,) boundary normal vector
    """
    denom = np.dot(normal_vec, du_dt_before)
    if abs(denom) < 1e-12:
        denom = 1e-12 if denom >= 0 else -1e-12
    v = (du_dt_after - du_dt_before) / denom
    return v, normal_vec


@njit(cache=True)
def apply_saltation_adjoint(lambda_vec, v, w):
    """Apply vector-matrix product lambda^T * S in O(N) memory and time.

    S = I + v * w^T => lambda^T * S = lambda^T + (lambda^T * v) * w^T
    """
    v_proj = np.dot(lambda_vec, v)
    return lambda_vec + v_proj * w
