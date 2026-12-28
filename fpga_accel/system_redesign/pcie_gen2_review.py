"""Reprice existing NX/ZCU102 partitions at alternative link rates. CPU only."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
A = HERE / "artifacts"
OUT = A / "pcie_gen2_review_r1"
# Decimal GB/s, per direction. Sequential request/response have a data dependency.
RATES = (0.125, 1.0, 1.5, 2.0)
ISSUE_PER_MS = 200_000


def rows(path):
    with (A / path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cycles(m, k, n):
    # Existing TM10/TN96/K128-padded, four elements/cycle issue model.
    return ((m + 9) // 10) * ((n + 95) // 96) * ((k + 127) // 128) * 32


def transfer(n, rate):
    return n / (rate * 1_000_000)


def calculate():
    records = []

    def path(name, case, sent, returned, window=None, compute=None):
        size = sent + returned
        row = dict(route=name, case=case, NX_to_ZCU_bytes=sent, ZCU_to_NX_bytes=returned,
                   comparison_window_ms=window, accounted_nonlink_ms=compute)
        for rate in RATES:
            cost = transfer(size, rate)
            row[f"link_ms_at_{rate}GBps"] = cost
            if window is not None and compute is not None:
                row[f"slack_ms_at_{rate}GBps"] = window - compute - cost
        if window is not None and compute is not None and window > compute:
            row["min_serial_GBps_before_omitted_costs"] = size / (1e6 * (window - compute))
        records.append(row)

    # The existing single-image comparison uses a different wire format from the five images.
    # Numeric subset of the dense-engine handoff and the NX continuation experiment.
    prefix = load(A / "pcie_prefix_inputs.json")
    static = prefix["static_24_linears_and_cache_ms"]
    budget = prefix["native_complete_request_ms"] - prefix["NX_retained_request_ms"]
    m = 352
    qkpv = 6 * 16 * (cycles(m, 64, m) + cycles(m, m, 64)) / ISSUE_PER_MS
    patch = 2 * cycles(m, 768, 1024) / ISSUE_PER_MS
    for name, work in [("prefix_table3", static), ("prefix_plus_patch_qkpv", static + patch + qkpv)]:
        path(name, prefix["case_id"], prefix["input_bytes"], prefix["output_bytes"], budget, work)

    pairs = rows("whole_visual_budget_r1/verification_r1/paired.csv")
    whole = rows("whole_visual_budget_r1/profiles.csv")
    split = {r["case_id"]: r for r in rows("vision_partition_screen_r1/profiles.csv")}
    assert len(whole) == len(split) == len({r["case_id"] for r in whole}) == 5
    for p in whole:
        cid, m = p["case_id"], int(p["M"])
        windows = [float(t["native_ms"]) - float(t["response_tail_ms"]) for t in pairs
                   if t["case_id"] == cid]
        assert len(windows) == 3 and int(split[cid]["M"]) == m
        rgb, output = int(p["valid_RGB8_input_bytes"]), int(p["valid_FP32_output_bytes"])
        assert rgb == m * 768 and output == 32 * 4 * 2560 * 4
        issue = int(p["matrix_issue_cycles"]) / ISSUE_PER_MS
        path("whole_vision", cid, rgb, output, median(windows), issue)
        # First five returns reproduce the old *partial* bound. Also price six full round trips.
        hidden = m * 1024 * 4
        assert int(split[cid]["FFN_only_first_five_mandatory_FP32_return_bytes"]) == 5 * hidden
        path("ffn_five_returns_only", cid, 0, 5 * hidden)
        ffn = 6 * (cycles(m, 1024, 4096) + cycles(m, 4096, 1024)) / ISSUE_PER_MS
        loose_window = float(split[cid]["measured_first6_all_added_cost_window_ms"])
        path("ffn_six_round_trips_loose_window", cid, 6 * hidden, 6 * hidden, loose_window, ffn)

    # Illustrative alternative only: retain first DeepStack on NX; receive the other three outputs.
    path("tail_18_hypothetical", "K32", 128 * 1024 * 4, 3 * 32 * 2560 * 4)
    path("kv_once", "111_positions", 111 * 36 * 2 * 8 * 128 * 2, 0)
    ddr = rows("buffer_pruning_goal_r1/decode_scenarios.csv")
    decode = {r["mode"]: transfer(int(r["weight_bytes"]), 14.928) for r in ddr}

    # Section 6: the NX branch and the entire FPGA branch run in parallel.
    # Serializing inside the FPGA branch is a separate sensitivity case, not the old pipeline.
    f = load_ffn_scope()
    compute = 24 * 34018 / (177.8 * 1000)
    setup = 24 * 0.020
    path("layer15_serial_sensitivity", "3344", 48 * 2896, 48 * 10264, f["G1_ms"], compute + setup)
    f.update(fpga_compute_ms=compute, setup_ms=setup,
             previous_pipeline_ms=5.712,
             net_saving_ceiling_us=f["estimated_NX_saving_us"] - f["H_us"])
    return dict(link_measured=False, assumptions="Conditional serial payload model, see REPORT_CN.md",
                prefix_ms=dict(static=static, patch=patch, qk_pv=qkpv),
                decode_weight_read_ms_at_14_928GBps=decode, layer15=f, paths=records)


def load_ffn_scope():
    # Published rounded scenario with 48 rows. Not a new replay of 315 samples.
    return dict(G1_ms=6.03, estimated_NX_saving_us=163.0, H_us=217.7)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true", help="create a new result, never overwrite")
    args = cli.parse_args()
    result = calculate()
    data = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.mkdir(exist_ok=False)
        (OUT / "RESULT.json").write_text(data, encoding="utf-8")
        with (OUT / "paths.csv").open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(result["paths"][0]))
            writer.writeheader()
            writer.writerows(result["paths"])
    else:
        assert load(OUT / "RESULT.json") == result
        assert rows(OUT / "paths.csv") == [
            {k: str(r[k]) if r.get(k) is not None else "" for k in result["paths"][0]}
            for r in result["paths"]]
    print("PASS", len(result["paths"]), "rows; CPU only")
    for key in sorted({r["route"] for r in result["paths"]}):
        subset = [r for r in result["paths"] if r["route"] == key]
        print(key)
        for col in subset[0]:
            if isinstance(subset[0][col], (int, float)):
                vals = [r[col] for r in subset]
                print(f"  {col}: {min(vals):.6f} .. {max(vals):.6f}")


if __name__ == "__main__":
    main()
