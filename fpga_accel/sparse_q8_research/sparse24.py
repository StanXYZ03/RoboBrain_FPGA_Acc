"""Q8_0 -> lossy2:4 pruning -> exact21-byte sparse encoding, CPU only."""

from itertools import combinations

import numpy as np

PAIRS = np.array(list(combinations(range(4), 2)), dtype=np.int64)
PAIR_MASKS = (1 << PAIRS[:, 0]) | (1 << PAIRS[:, 1])


def raw_blocks(raw):
    a = np.asarray(raw)
    if a.dtype != np.uint8 or a.ndim != 3 or a.shape[-1] != 34 or not a.size:
        raise ValueError('expected nonempty uint8[N,K/32,34]')
    scales = a[..., :2].copy().reshape(-1, 2).view('<f2')
    if not np.isfinite(scales).all():
        raise ValueError('nonfinite scale')
    return a


def prune(raw, importance=None):
    a = raw_blocks(raw)
    q = a[..., 2:].copy().view(np.int8).reshape(*a.shape[:2], 8, 4)
    scores = np.abs(q.astype(np.float64))
    if importance is not None:
        imp = np.asarray(importance, dtype=np.float64)
        if imp.shape != (a.shape[1] * 32,) or not np.isfinite(imp).all() or np.any(imp < 0):
            raise ValueError('importance must be finite nonnegative[K]')
        scores *= imp.reshape(1, a.shape[1], 8, 4)
    # Lower input index wins exact ties; selected positions are stored ascending.
    positions = np.sort(np.argsort(-scores, axis=-1, kind='stable')[..., :2], axis=-1)
    mask = np.zeros_like(q, dtype=bool)
    np.put_along_axis(mask, positions, True, axis=-1)
    out = a.copy()
    out[..., 2:] = np.where(mask, q, np.int8(0)).reshape(*a.shape[:2], 32).view(np.uint8)
    return out, positions


def pack(pruned, positions):
    a = raw_blocks(pruned)
    pos = np.asarray(positions)
    if pos.shape != (*a.shape[:2], 8, 2) or not np.issubdtype(pos.dtype, np.integer):
        raise ValueError('bad position shape/type')
    if np.any(pos[..., 0] < 0) or np.any(pos[..., 1] > 3) or np.any(pos[..., 0] >= pos[..., 1]):
        raise ValueError('positions must be distinct ascending indices0..3')
    masks = (1 << pos[..., 0]) | (1 << pos[..., 1])
    codes = (masks[..., None] == PAIR_MASKS).argmax(axis=-1).astype(np.uint32)
    q = a[..., 2:].copy().view(np.int8).reshape(*a.shape[:2], 8, 4)
    selected = np.take_along_axis(q, pos, axis=-1)
    reconstructed = np.zeros_like(q)
    np.put_along_axis(reconstructed, pos, selected, axis=-1)
    if not np.array_equal(q, reconstructed):
        raise ValueError('nonzero value outside selected positions')
    metadata = np.zeros(a.shape[:2], dtype=np.uint32)
    for group in range(8):
        metadata |= codes[..., group] << (3 * group)
    encoded = np.empty((*a.shape[:2], 21), dtype=np.uint8)
    encoded[..., :2] = a[..., :2]
    for byte in range(3):
        encoded[..., 2 + byte] = (metadata >> (8 * byte)) & 255
    encoded[..., 5:] = selected.reshape(*a.shape[:2], 16).view(np.uint8)
    return encoded


def unpack(encoded):
    a = np.asarray(encoded)
    if a.dtype != np.uint8 or a.ndim != 3 or a.shape[-1] != 21 or not a.size:
        raise ValueError('expected nonempty uint8[N,K/32,21]')
    metadata = sum(a[..., 2 + byte].astype(np.uint32) << (8 * byte) for byte in range(3))
    codes = np.stack([(metadata >> (3 * g)) & 7 for g in range(8)], axis=-1)
    if np.any(codes > 5):
        raise ValueError('reserved pair code6/7')
    pos = PAIRS[codes]
    weights = np.zeros((*a.shape[:2], 8, 4), dtype=np.int8)
    values = a[..., 5:].copy().view(np.int8).reshape(*a.shape[:2], 8, 2)
    np.put_along_axis(weights, pos, values, axis=-1)
    raw = np.empty((*a.shape[:2], 34), dtype=np.uint8)
    raw[..., :2] = a[..., :2]
    raw[..., 2:] = weights.reshape(*a.shape[:2], 32).view(np.uint8)
    raw_blocks(raw)
    return raw


def sparse_dot_blocks(encoded, xq):
    a = np.asarray(encoded)
    # Validation also rejects reserved codes and nonfinite scales.
    unpack(a)
    x = np.asarray(xq)
    if x.dtype != np.int8 or x.shape != (a.shape[1], 32):
        raise ValueError('activation must be int8[K/32,32]')
    meta = sum(a[..., 2 + byte].astype(np.uint32) << (8 * byte) for byte in range(3))
    codes = np.stack([(meta >> (3 * g)) & 7 for g in range(8)], axis=-1)
    pos = PAIRS[codes]
    activations = np.broadcast_to(x.reshape(1, a.shape[1], 8, 4), (*a.shape[:2], 8, 4))
    selected = np.take_along_axis(activations, pos, axis=-1).astype(np.int32)
    values = a[..., 5:].copy().view(np.int8).reshape(*a.shape[:2], 8, 2).astype(np.int32)
    return (values * selected).sum(axis=(-1, -2), dtype=np.int32)


def scaled_sum(dots, weight_scales_bytes, x_scales_bytes):
    dots = np.asarray(dots, dtype=np.int32)
    ws = np.asarray(weight_scales_bytes, dtype=np.uint8).copy().reshape(-1, 2).view('<f2').reshape(dots.shape).astype(np.float32)
    xs = np.asarray(x_scales_bytes, dtype=np.uint8).copy().reshape(-1, 2).view('<f2').reshape(-1).astype(np.float32)
    if xs.size != dots.shape[1] or not np.isfinite(ws).all() or not np.isfinite(xs).all():
        raise ValueError('scale layout differs')
    terms = dots.astype(np.float32) * (ws * xs[None, :])
    result = np.zeros(dots.shape[0], dtype=np.float32)
    for block in range(dots.shape[1]):
        result = np.float32(result + terms[:, block])
    return result
