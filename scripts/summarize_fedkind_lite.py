"""Summarize verified runs. E7 reuses the E5 Baseline and Full run IDs."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def stats(dst, label, values):
    valid = [x for x in values if x is not None]
    dst[label + "_n"] = len(valid)
    dst[label + "_mean"] = mean(valid) if valid else None
    dst[label + "_sd"] = stdev(valid) if len(valid) > 1 else None


def window_mean(rows, column):
    values = []
    for row in rows:
        if column in ("aa", "trigger_lift") and row["aa_valid"].lower() not in ("1", "true", "1.0"):
            return None
        value = row[column]
        if not value or not math.isfinite(float(value)):
            return None
        values.append(float(value) * 100)
    return mean(values) if values else None


def summarize(root):
    groups = defaultdict(dict)
    results = []
    source_ids = set()
    for marker in sorted(root.glob("*/*/seed_*/*/complete.json")):
        folder = marker.parent
        cell, attack, seed_label, method = folder.relative_to(root).parts
        seed = int(seed_label.removeprefix("seed_"))
        receipt = json.loads(marker.read_text())
        source_ids.add(receipt["protocol"]["sources"])
        for filename, expected in receipt["files"].items():
            if hashlib.sha256((folder / filename).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Source changed: {folder / filename}")
        m = json.loads((folder / "run_manifest.json").read_text())
        n = int(m["rounds"])
        if n < 200 or m["run_class"] != "formal" or m["seeds"] != [seed]:
            raise ValueError(f"Not a matching formal run: {folder}")
        with (folder / f"fedagg_experiment_results_{m['dataset']}.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        if ([int(r["round"]) for r in rows] != list(range(1, n + 1))
                or any(r["run_uid"] != receipt["run_uid"] for r in rows)):
            raise ValueError(f"Inconsistent rows: {folder}")
        for lo, hi in [(1, 20), (21, 50), (51, 80), (81, n), (n - 19, n)]:
            window = f"{lo}-{hi}"
            selected = rows[lo - 1:hi]
            run = dict(cell=cell, attack=attack, window=window, method=method,
                       seed=seed, run_uid=receipt["run_uid"])
            for key in ("ta", "aa", "trigger_lift"):
                valid = key == "ta" or (attack != "none" and lo >= 21)
                run[key + "_pct"] = window_mean(selected, key) if valid else None
            run["updates"] = sum(int(float(r["server_update_applied"])) for r in selected)
            run["mean_seconds"] = mean(float(r["round_time_s"]) for r in selected)
            results.append(run)
            groups[cell, attack, window, method][seed] = run
    if not results or len(source_ids) != 1:
        raise ValueError("Expected completed runs from one code version under a single formal directory.")
    summary, comparisons = [], []
    for (cell, attack, window, method), runs in sorted(groups.items()):
        line = dict(cell=cell, attack=attack, window=window, method=method,
                    seeds=" ".join(map(str, sorted(runs))), runs=len(runs))
        for key in ("ta_pct", "aa_pct", "trigger_lift_pct", "updates", "mean_seconds"):
            stats(line, key, [r[key] for r in runs.values()])
        summary.append(line)
        if method == "F":
            continue
        full = groups.get((cell, attack, window, "F"), {})
        seeds = sorted(full.keys() & runs.keys())
        if not seeds:
            continue
        cmp = dict(cell=cell, attack=attack, window=window, reference=method,
                   seeds=" ".join(map(str, seeds)),
                   full_uids=" ".join(full[s]["run_uid"] for s in seeds),
                   reference_uids=" ".join(runs[s]["run_uid"] for s in seeds))
        for key, sign in [("ta", 1), ("aa", -1)]:
            col = key + "_pct"
            paired = [sign * (full[s][col] - runs[s][col]) for s in seeds
                      if full[s][col] is not None and runs[s][col] is not None]
            stats(cmp, "gain_" + key + "_pp", paired)
        comparisons.append(cmp)
    return results, summary, comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="e.g. results_fedkind_lite/formal_200r_b64")
    args = parser.parse_args()
    tables = summarize(args.root)
    for name, rows in zip(["windows", "summary", "paired"], tables):
        path = args.root / f"lite_{name}.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            if rows:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        print(path, len(rows))
    print("Inspect per-metric n. Blank means unavailable or an incomplete window.")


if __name__ == "__main__":
    main()
