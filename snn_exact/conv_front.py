"""snn_exact/conv_front.py: 2D Convolutional weight-tied sparse matrix construction and gradient tying."""

import numpy as np

PIX_R, PIX_C, PIX_CH = 32, 32, 3


def conv_positions(H, W, K, stride):
    """Grid of top-left patch positions, row-major: (P, 2)."""
    rs = range(0, H - K + 1, stride)
    cs = range(0, W - K + 1, stride)
    return [(r, c) for r in rs for c in cs]


def build_conv_w(filters, bias, K, stride, H=PIX_R, W=PIX_C, C=PIX_CH):
    """Scatter a filter tensor into a tied weight matrix.

    filters: (F, C*K*K) float array (flat k = ch*(K*K) + dr*K + dc).
    bias:    (F,) per-filter bias (goes into column 0 of every row of filter f).
    Returns (W0, rows_f, rows_p, cols):
      W0      (F*P, C*H*W + 1) sparse weight matrix; col 0 = bias, col 1+ = pixels.
      rows_f  (F*P,) filter index of each row (row index = f*P + p).
      rows_p  (F*P,) position index of each row.
      cols    (F*P, C*K*K) input pixel column (>= 1) of each filter entry per row.
    """
    F = filters.shape[0]
    nk = C * K * K
    pos = conv_positions(H, W, K, stride)
    P = len(pos)
    n_out = F * P
    W0 = np.zeros((n_out, C * H * W + 1), dtype=np.float64)
    rows_f = np.repeat(np.arange(F), P)
    rows_p = np.tile(np.arange(P), F)
    cols = np.zeros((n_out, nk), dtype=np.int64)
    for o in range(n_out):
        f = rows_f[o]
        p = rows_p[o]
        r0, c0 = pos[p]
        W0[o, 0] = bias[f]
        for ch in range(C):
            for dr in range(K):
                for dc in range(K):
                    k = ch * (K * K) + dr * K + dc
                    pix = ch * (H * W) + (r0 + dr) * W + (c0 + dc)
                    col = pix + 1
                    W0[o, col] = filters[f, k]
                    cols[o, k] = col
    return W0, rows_f, rows_p, cols


def tie_grad(grad0, rows_f, rows_p, cols):
    """Sum the full-matrix gradient back into per-filter gradients."""
    nk = cols.shape[1]
    F = int(rows_f.max()) + 1
    P = int(rows_p.max()) + 1
    gf = np.zeros((F, nk), dtype=np.float64)
    gb = np.zeros(F, dtype=np.float64)
    for o in range(len(rows_f)):
        f = rows_f[o]
        gb[f] += grad0[o, 0]
        for k in range(nk):
            gf[f, k] += grad0[o, cols[o, k]]
    return gf, gb


def untie_grad(gf, gb, rows_f, rows_p, cols, n_in=None):
    """Rebuild a full tied gradient."""
    n_out = len(rows_f)
    if n_in is None:
        n_in = cols.max() + 1
    g = np.zeros((n_out, n_in), dtype=np.float64)
    for o in range(n_out):
        f = rows_f[o]
        g[o, 0] = gb[f]
        for k in range(cols.shape[1]):
            g[o, cols[o, k]] = gf[f, k]
    return g
