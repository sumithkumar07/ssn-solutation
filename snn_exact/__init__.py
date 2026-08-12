"""snn_exact: Exact Event-Based Spiking Neural Network Gradient Learning Engine."""

from .engine import FastMSNN, encode
from .conv_front import build_conv_w, tie_grad, untie_grad, build_multi_conv_pipeline
from .optimizers import SGDMomentum, Adam, CosineAnnealingLR
from .saltation import compute_saltation_vecs, apply_saltation_adjoint

__all__ = [
    "FastMSNN",
    "encode",
    "build_conv_w",
    "tie_grad",
    "untie_grad",
    "build_multi_conv_pipeline",
    "SGDMomentum",
    "Adam",
    "CosineAnnealingLR",
    "compute_saltation_vecs",
    "apply_saltation_adjoint",
]



