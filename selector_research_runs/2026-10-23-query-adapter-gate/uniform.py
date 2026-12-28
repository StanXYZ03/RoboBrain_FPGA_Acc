#!/usr/bin/env python3
"""Two-dimensional uniform 2x2-group selection.

The rule is pure geometry and depends only on ``(H, W, K)`` where ``H``/``W``
are the group-grid rows/columns and ``K`` is the number of original 2x2 groups
to keep.  It never looks at image features, the question, L2 scores, anchors or
summaries.

Exact-factor rule
-----------------
If integers ``nr <= H``, ``nc <= W`` exist with ``nr * nc == K``, the rule picks
the pair whose horizontal/vertical sampling-density ratio is closest to 1
(``|log((nr/H)/(nc/W))|``), breaking ties toward the smaller ``nr``.  Row centres
are ``floor((j + 0.5) * H / nr)`` and column centres ``floor((i + 0.5) * W / nc)``.
For ``H = W = 24, K = 96`` this is exactly ``8 x 12``: rows every 3, columns
every 2, covering the whole image.

Band rule
---------
When ``K`` cannot be factored inside the grid, the rule uses equal-distance row
bands::

    nr = min(H, K, max(ceil(K / W), round(sqrt(K * H / W))))

The extra ``min(H, K, ...)`` cap is the Commander-scope rule: it can never ask
for more bands than there are groups, so no band is ever empty.  Band ``j``
receives ``floor((j+1)K/nr) - floor(jK/nr)`` columns, sits at the row centre
``floor((j + 0.5) * H / nr)`` and its columns are the equally spaced centres
``floor((i + 0.5) * W / count_j)``.  Only ``H``/``W``/``K`` are used.

The returned ids are always sorted, unique and exactly ``K`` long.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

class ContractError(ValueError):
    """Standalone equivalent of the experiment input validation error."""


def _check_dims(h: int, w: int, k: int) -> tuple[int, int, int]:
    h, w, k = int(h), int(w), int(k)
    if h <= 0 or w <= 0:
        raise ContractError(f"grid must be positive, got H={h} W={w}")
    if k <= 0:
        raise ContractError(f"K must be positive, got K={k}")
    if k > h * w:
        raise ContractError(f"K={k} exceeds the grid size {h}x{w}={h * w}")
    return h, w, k


def exact_factor_grid(h: int, w: int, k: int) -> tuple[int, int] | None:
    """Best ``(nr, nc)`` with ``nr*nc == K`` by density-ratio distance, or None."""
    h, w, k = _check_dims(h, w, k)
    best: tuple[float, int, int] | None = None
    for nr in range(1, h + 1):
        if k % nr:
            continue
        nc = k // nr
        if nc < 1 or nc > w:
            continue
        ratio = (nr * w) / (nc * h)
        # Round so the mathematically symmetric pairs (nr,nc) and (nc,nr) are a
        # true tie; the tie-break then deterministically prefers the smaller nr.
        distance = round(abs(math.log(ratio)), 12)
        candidate = (distance, nr, nc)
        if best is None or candidate < best:
            best = candidate
    if best is None:
        return None
    return int(best[1]), int(best[2])


def _grid_centers(h: int, w: int, nr: int, nc: int) -> list[int]:
    rows = [int(math.floor((j + 0.5) * h / nr)) for j in range(nr)]
    cols = [int(math.floor((i + 0.5) * w / nc)) for i in range(nc)]
    return sorted(int(r) * w + int(c) for r in rows for c in cols)


def band_grid(h: int, w: int, k: int) -> tuple[int, list[int], list[int]]:
    """Equal-distance row-band layout.  Returns ``(nr, row_centers, band_counts)``."""
    h, w, k = _check_dims(h, w, k)
    # Commander scope: nr = min(H, K, max(ceil(K/W), round(sqrt(K*H/W)))).
    # Capping by K is what rules out empty row bands (a band must hold >=1 group).
    nr = min(
        h,
        k,
        max(
            -(-k // w),
            int(round(math.sqrt((k * h) / w))),
        ),
    )
    if nr < 1:
        raise ContractError("band rule produced nr < 1")
    if nr > h:
        raise ContractError("band rule produced nr > H")
    if nr > k:
        raise ContractError("band rule produced nr > K (would create empty bands)")
    counts = [
        int(math.floor((j + 1) * k / nr)) - int(math.floor(j * k / nr))
        for j in range(nr)
    ]
    if sum(counts) != k:
        raise ContractError(f"band counts sum {sum(counts)} != K={k}")
    if any(c > w for c in counts):
        raise ContractError("a band needs more columns than the grid has")
    rows = [int(math.floor((j + 0.5) * h / nr)) for j in range(nr)]
    return nr, rows, counts


def _band_ids(h: int, w: int, k: int) -> list[int]:
    nr, rows, counts = band_grid(h, w, k)
    ids: list[int] = []
    for j in range(nr):
        count = counts[j]
        if count <= 0:
            continue
        row = rows[j]
        for i in range(count):
            col = int(math.floor((i + 0.5) * w / count))
            ids.append(int(row) * w + col)
    return sorted(set(ids))


def grid_rule_for(h: int, w: int, k: int) -> dict[str, Any]:
    """Describe which rule applies (for reports/tests), without selecting."""
    h, w, k = _check_dims(h, w, k)
    if k == h * w:
        return {"rule": "identity", "nr": h, "nc": w, "K": k, "H": h, "W": w}
    factor = exact_factor_grid(h, w, k)
    if factor is not None:
        nr, nc = factor
        return {"rule": "exact_factor", "nr": nr, "nc": nc, "K": k, "H": h, "W": w}
    nr, _rows, counts = band_grid(h, w, k)
    return {
        "rule": "band",
        "nr": nr,
        "nc": None,
        "band_counts": counts,
        "K": k,
        "H": h,
        "W": w,
    }


def uniform_group_ids(h: int, w: int, k: int) -> np.ndarray:
    """Return exactly ``K`` sorted, unique original group ids for an ``H x W`` grid."""
    h, w, k = _check_dims(h, w, k)
    if k == h * w:
        ids = np.arange(h * w, dtype=np.int64)
    else:
        factor = exact_factor_grid(h, w, k)
        if factor is not None:
            ids = np.asarray(_grid_centers(h, w, factor[0], factor[1]), dtype=np.int64)
        else:
            ids = np.asarray(_band_ids(h, w, k), dtype=np.int64)
    ids = np.unique(ids)
    assert_uniform_ids(h, w, k, ids)
    return ids.astype(np.int64)


def assert_uniform_ids(h: int, w: int, k: int, ids: Any) -> None:
    """Runtime contract for a uniform selection (never rely on the docs alone)."""
    h, w, k = _check_dims(h, w, k)
    array = np.asarray(ids)
    if array.ndim != 1:
        raise ContractError(f"uniform ids must be 1-D, got shape {array.shape}")
    if not np.issubdtype(array.dtype, np.integer):
        raise ContractError(f"uniform ids must be integers, got {array.dtype}")
    if int(array.size) != k:
        raise ContractError(f"uniform selection has {int(array.size)} ids, expected K={k}")
    if array.size and int(array.min()) < 0:
        raise ContractError("uniform ids contain a negative group id")
    if array.size and int(array.max()) >= h * w:
        raise ContractError(f"uniform id {int(array.max())} outside the grid {h}x{w}")
    if array.size and int(np.unique(array).size) != int(array.size):
        raise ContractError("uniform ids contain duplicates")
    if array.size > 1 and bool((np.diff(array) <= 0).any()):
        raise ContractError("uniform ids are not strictly increasing (sorted required)")


def decode_rows_cols(ids: Any, w: int) -> tuple[np.ndarray, np.ndarray]:
    array = np.asarray(ids, dtype=np.int64).reshape(-1)
    return array // int(w), array % int(w)


__all__ = [name for name in dir() if not name.startswith("_")]
