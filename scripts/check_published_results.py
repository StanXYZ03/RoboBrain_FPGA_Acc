"""Check frozen NX timing records and aggregate VSR counts without model files."""
import csv
import json
import math
import statistics
from pathlib import Path


DATA = (Path(__file__).resolve().parents[1] / "fpga_accel" / "system_redesign"
        / "artifacts" / "final_eval_score_r1")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def summarize(values):
    values = sorted(values)
    check(all(math.isfinite(v) and v > 0 for v in values), "Invalid sample")
    # Linear interpolation between neighboring order statistics.
    index = 0.95 * (len(values) - 1)
    lo = int(index)
    p95 = values[lo] + (values[math.ceil(index)] - values[lo]) * (index - lo)
    return {"n": len(values), "mean": statistics.mean(values),
            "median": statistics.median(values), "p95": p95}


def main():
    report = json.loads((DATA / "RESULT.json").read_text(encoding="utf-8"))
    profiles = report["profiles"]
    cases = {p["profile"]: {} for p in profiles}
    check(len(cases) == len(profiles) == 5, "Expected five distinct profiles")
    with (DATA / "timing_energy.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["case_id"], int(row["repeat"]))
            arm = cases[row["profile"]]
            check(row["warmup"] == "0" and key not in arm, f"Warmup or duplicate: {key}")
            arm[key] = row

    ids = {case for case, _ in cases["native_q8"]}
    check(len(ids) == report["timing_unique_images"] == 64, "Wrong case count")
    expected = {(case, r) for case in ids for r in (1, 2, 3)}
    check(report["timing_formal_per_arm"] == len(expected), "Wrong repeat count")
    print("profile                    correct     accuracy  mean_ms   p95_ms   mean_J")
    means = {}
    for p in profiles:
        name = p["profile"]
        arm = cases[name]
        check(arm.keys() == expected, f"{name}: mismatched cases or repeats")
        check(p["questions"] == report["questions"] == 1182, "Wrong question count")
        accuracy = 100 * p["correct"] / p["questions"]
        check(math.isclose(accuracy, p["accuracy_percent"]), f"{name}: accuracy")
        for column, group in (("end_to_end_ms", "complete_ms"),
                              ("energy_module_J", "energy_module_J")):
            summary = summarize(float(row[column]) for row in arm.values())
            for key, value in summary.items():
                check(math.isclose(value, p[group][key]), f"{name}: {group}.{key}")
            means[name, group] = summary["mean"]
        print(f"{name:26s} {p['correct']:3d}/1182    {accuracy:6.2f}%"
              f"  {means[name, 'complete_ms']:8.3f} {p['complete_ms']['p95']:8.3f}"
              f"  {means[name, 'energy_module_J']:7.3f}")
    ratio = means["native_q8", "complete_ms"] / means["quality_first", "complete_ms"]
    print(f"OK: {len(expected) * len(cases)} timed requests. No-pruning speedup: {ratio:.3f}x")
    print("Accuracy checked from aggregate counts only; no labels or inference used.")


if __name__ == "__main__":
    main()
