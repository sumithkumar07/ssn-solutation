"""snn_exact/conv_front.py: 2D Convolutional weight-tied sparse matrix construction and gradient tying."""

import numpy as np

PIX_R, PIX_C, PIX_CH = 32, 32, 3


def conv_positions(H, W, K, stride):
    """Grid of top-left patch positions, row-major: (P, 2)."""
    rs = range(0, H - K + 1, stride)
    cs = range(0, W - K + 1, stride)
    return [(r, c) for r in rs for c in cs]


def build_conv_structure(H, W, C, K, S):
    """Receptive-field link structure for the conv spiking kernel.

    Returns:
      gh, gw      output grid dims
      P           number of positions per filter
      nf_pix      (P, C*K*K) int64: input pixel index of each link (>=0) / -1
      nf_k        (P, C*K*K) int64: kernel flat index of each link
      pix_pos     (C*H*W, C*K*K) int64: positions fed by each pixel / -1
      pix_k       (C*H*W, C*K*K) int64: kernel index of each pixel link
      pix_n       (C*H*W,) int64: number of links per pixel
    """
    gh = (H - K) // S + 1
    gw = (W - K) // S + 1
    P = gh * gw
    n_pix = C * H * W
    LK = C * K * K
    nf_pix = np.full((P, LK), -1, dtype=np.int64)
    nf_k = np.full((P, LK), -1, dtype=np.int64)
    for pr in range(gh):
        for pc in range(gw):
            pos = pr * gw + pc
            r0, c0 = pr * S, pc * S
            n = 0
            for ch in range(C):
                for dr in range(K):
                    for dc in range(K):
                        r, c = r0 + dr, c0 + dc
                        if r < H and c < W:
                            nf_pix[pos, n] = ch * (H * W) + r * W + c
                            nf_k[pos, n] = ch * (K * K) + dr * K + dc
                            n += 1
    pix_pos = np.full((n_pix, LK), -1, dtype=np.int64)
    pix_k = np.full((n_pix, LK), -1, dtype=np.int64)
    pix_n = np.zeros(n_pix, dtype=np.int64)
    for pos in range(P):
        for m in range(LK):
            pix = nf_pix[pos, m]
            if pix < 0:
                continue
            pn = pix_n[pix]
            pix_pos[pix, pn] = pos
            pix_k[pix, pn] = nf_k[pos, m]
            pix_n[pix] = pn + 1
    return gh, gw, P, nf_pix, nf_k, pix_pos, pix_k, pix_n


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


def build_multi_conv_pipeline(layer_configs, rng=None):
    """Build a multi-stage weight-tied convolutional spiking front.

    layer_configs: list of dicts, e.g. [
      {'in_channels': 3, 'out_channels': 16, 'in_h': 32, 'in_w': 32, 'k': 3, 'stride': 2},
      {'in_channels': 16, 'out_channels': 32, 'in_h': 15, 'in_w': 15, 'k': 3, 'stride': 1},
      {'in_channels': 32, 'out_channels': 64, 'in_h': 13, 'in_w': 13, 'k': 3, 'stride': 2},
    ]

    Returns:
      W_list: list of sparse weight matrices W0 for each conv layer
      meta_list: list of dicts with (rows_f, rows_p, cols, filters, bias, out_h, out_w)
      layer_sizes: list of layer output dimensions (neurons per layer)
    """
    if rng is None:
        rng = np.random.default_rng(0)

    W_list = []
    meta_list = []
    layer_sizes = []

    for cfg in layer_configs:
        C = cfg['in_channels']
        F = cfg['out_channels']
        H = cfg['in_h']
        W = cfg['in_w']
        K = cfg['k']
        S = cfg['stride']

        filters = rng.standard_normal((F, C * K * K)) * 0.1
        conv_bias = np.zeros(F)
        W0, rows_f, rows_p, cols = build_conv_w(filters, conv_bias, K, S, H=H, W=W, C=C)
        out_h = (H - K) // S + 1
        out_w = (W - K) // S + 1

        W_list.append(W0)
        meta_list.append({
            'rows_f': rows_f,
            'rows_p': rows_p,
            'cols': cols,
            'filters': filters,
            'bias': conv_bias,
            'out_h': out_h,
            'out_w': out_w,
            'out_channels': F
        })
        layer_sizes.append(F * out_h * out_w)

    return W_list, meta_list, layer_sizes

