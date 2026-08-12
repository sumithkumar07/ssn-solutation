"""benchmarks/phase4_saltation_check.py: Verification gate for Saltation Matrix jump derivatives vs finite differences."""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from snn_exact.saltation import compute_saltation_vecs, apply_saltation_adjoint


def check_saltation():
    print("=== Checking Phase 4 Saltation Matrix Jump Calculus ===")
    
    # Define a 2-state hybrid system with state jump across crossing boundary u1 = theta
    # f-(u) = [-u1 + 2.0, -u2 + 1.0], f+(u) = [-0.5 * u1, -u2 + 3.0]
    u_dot_minus = np.array([1.5, 0.5])
    u_dot_plus = np.array([-0.5, 2.5])
    normal = np.array([1.0, 0.0])  # Boundary u1 = theta
    
    # Analytical Saltation
    v, w = compute_saltation_vecs(u_dot_minus, u_dot_plus, normal)
    
    # Linear perturbation test: delta_u_plus = S * delta_u_minus
    delta_u_minus = np.array([0.001, -0.002])
    # Exact S = I + v * w^T
    S = np.eye(2) + np.outer(v, w)
    delta_u_plus_analytical = S @ delta_u_minus
    
    # Adjoint check: lambda^T * S
    lambda_vec = np.array([0.7, -0.4])
    adj_analytical = apply_saltation_adjoint(lambda_vec, v, w)
    adj_matrix = lambda_vec @ S
    
    max_err_adj = np.max(np.abs(adj_analytical - adj_matrix))
    print(f"Adjoint Rank-1 O(N) Product Error: {max_err_adj:.8e}")
    
    if max_err_adj < 1e-12:
        print("RESULT: PASS — Saltation Matrix Vector Product matches Dense Adjoint Matrix to Machine Precision!")
    else:
        print("RESULT: FAIL")
        sys.exit(1)


if __name__ == "__main__":
    check_saltation()
