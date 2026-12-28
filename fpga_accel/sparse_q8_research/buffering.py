"""Two-resource schedule model. No claim of measured DDR or FPGA timings."""

import math


def schedule(load_ms, compute_ms, buffers, record=True):
    if len(load_ms) != len(compute_ms) or not load_ms or buffers < 1:
        raise ValueError('nonempty equal length durations and positive buffers required')
    if any(not math.isfinite(t) or t < 0 for t in list(load_ms) + list(compute_ms)):
        raise ValueError('durations must be finite and nonnegative')
    dma_end, compute_end, records = 0., [], []
    for tile, (load, compute) in enumerate(zip(load_ms, compute_ms)):
        free = compute_end[tile - buffers] if tile >= buffers else 0.
        load_start = max(dma_end, free)
        dma_end = load_start + load
        compute_start = max(compute_end[-1] if compute_end else 0., dma_end)
        compute_end.append(compute_start + compute)
        if record:
            records.append(dict(tile=tile, load_start_ms=load_start, load_end_ms=dma_end,
                                compute_start_ms=compute_start, compute_end_ms=compute_end[-1]))
    return compute_end[-1], records
