"""Summarize v16 cache, audit and auxiliary checks without loading weights.
Usage: python -m experiments.summarize_v16_cache --replay docs/results
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def estimates(values, draws):
    a, b = np.percentile(draws, [2.5, 97.5])
    return {"estimate": float(values), "lo": float(a), "hi": float(b)}


def bootstrap(rows, reference, draws, B=20000, seed=1616):
    """Pairs indexed along axis 0. Re-pool bytes on every draw, never average per-example BPB."""
    n = len(rows[reference])
    idx = np.random.default_rng(seed).integers(0, n, (B, n))
    arr = {name: np.asarray(value, dtype=np.float64) for name, value in rows.items()}
    by = arr[reference][:, 2]
    denom = by[idx].sum(axis=1)
    assert (by > 0).all()
    result = {}
    for name, v in arr.items():
        assert v.shape == (n, 3) and (v[:, 2] == by).all() and np.isfinite(v).all()
        item = {}
        diff = v[:, 1] - v[:, 0]
        for what, vec in {"repeat": v[:, 0], "control": v[:, 1], "gain": diff}.items():
            item[what] = estimates(vec.sum() / by.sum(), vec[idx].sum(axis=1) / denom)
        item["positive_pairs"] = int((diff > 0).sum())
        for ref in draws:
            other = arr[ref]
            delta = v - other
            for metric, vec in (
                ("gain", delta[:, 1] - delta[:, 0]),
                ("repeat", delta[:, 0]),
                ("control", delta[:, 1]),
            ):
                item[metric + "_minus_" + ref] = estimates(
                    vec.sum() / by.sum(), vec[idx].sum(axis=1) / denom
                )
        result[name] = item
    return result


def summarize(folder):
    proto = load(folder / "protocol.json")
    n = proto["pairs"]
    policies = sorted(p.stem[8:] for p in folder.glob("pair_00_*.json"))
    all_rows, meta, records = {}, {}, []
    for pol in policies:
        rows, slots, logical, duration, acc_r, acc_c = [], [], [], [], [], []
        for i in range(n):
            pair = load(folder / f"pair_{i:02d}_{pol}.json")
            r, c = pair["repeat"], pair["control"]
            assert r["nbytes"] == c["nbytes"] and r["tokens"] == c["tokens"] == 112
            assert r["seq_len"] == c["seq_len"] == 2303
            rows.append((r["bits"], c["bits"], r["nbytes"]))
            slots.append([r["retention_ratio"], c["retention_ratio"]])
            if "logical_ratio" in r:
                logical.extend([r["logical_ratio"], c["logical_ratio"]])
            acc_r.append(r["correct"] / r["tokens"])
            acc_c.append(c["correct"] / c["tokens"])
            duration.extend([r["seconds"], c["seconds"]])
            for side, x in pair.items():
                records.append(
                    [
                        pol,
                        i,
                        side,
                        x["bits"],
                        x["nbytes"],
                        x["bpb"],
                        x["correct"],
                        x["tokens"],
                        x["retention_ratio"],
                        x.get("logical_ratio", ""),
                    ]
                )
        all_rows[pol] = rows
        meta[pol] = {
            "retention": float(np.mean(slots)),
            "repeat_retention": float(np.mean(np.array(slots)[:, 0])),
            "control_retention": float(np.mean(np.array(slots)[:, 1])),
            "logical_ratio": float(np.mean(logical)) if logical else None,
            "acc_repeat": float(np.mean(acc_r)),
            "acc_control": float(np.mean(acc_c)),
            "median_seconds_concurrent": float(np.median(duration)),
        }
    with (folder / "paired.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "policy",
                "pair",
                "context",
                "bits",
                "target_bytes",
                "bpb",
                "correct",
                "tokens",
                "slot_fraction",
                "logical_fraction",
            ]
        )
        writer.writerows(records)
    stats = bootstrap(all_rows, "full", ["full", "C"])
    for k, s in stats.items():
        s.update(meta[k])
        print(
            k,
            "slots {:.4f} gain {:.6f}".format(s["retention"], s["gain"]["estimate"]),
            "vs full",
            s["gain_minus_full"],
            "vs C",
            s["gain_minus_C"],
        )
    result = {
        "protocol": proto,
        "bootstrap": {"draws": 20000, "seed": 1616, "percentiles": [2.5, 97.5]},
        "cache": stats,
        "4k": load(folder / "4k_00.json"),
        "cpu_audit": load(folder / "energy.json"),
    }
    if (folder / "effective_residual.json").exists():
        result["effective_residual"] = load(folder / "effective_residual.json")
    cuda = folder / "cuda_checks.json"
    if cuda.exists():
        data = load(cuda)
        probes = data.pop("probes", {})
        if probes:
            result["probes"] = bootstrap(
                {k: [(r["repeat"], r["control"], r["bytes"]) for r in v] for k, v in probes.items()},
                "full",
                ["full"],
            )
        result["cuda"] = data
    if len(list(folder.glob("8k_*.json"))) == 8:
        sets = [load(folder / f"8k_{i:02d}.json") for i in range(8)]
        idx = np.random.default_rng(1616).integers(0, 8, (20000, 8))
        result["8k"] = {}
        for policy in sets[0]:
            items = [s[policy] for s in sets]
            by = np.array([z["nbytes"] for z in items])
            assert all(s["full"]["nbytes"] == s[policy]["nbytes"] for s in sets)
            delta = np.array([s[policy]["bpb"] - s["full"]["bpb"] for s in sets])
            diff = np.array([s[policy]["bpb"] - s["C"]["bpb"] for s in sets])
            result["8k"][policy] = {
                "tail_bpb": float(sum(z["bits"] for z in items) / by.sum()),
                "delta_mean_ci": estimates(delta.mean(), delta[idx].mean(axis=1)),
                "delta_vs_C_mean_ci": estimates(diff.mean(), diff[idx].mean(axis=1)),
                "delta_std": float(delta.std()),
                "delta_max": float(delta.max()),
                "retention": float(np.mean([z["retention_ratio"] for z in items])),
                "median_seconds_concurrent": float(np.median([z["seconds"] for z in items])),
            }
    (folder / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


def export_results(folder, target):
    """Publish numeric observations without model weights, token IDs or local paths."""
    target.mkdir(parents=True, exist_ok=True)
    summary = load(folder / "summary.json")
    validate = ("8k", "cuda", "effective_residual", "probes")
    for key in validate:
        if key not in summary:
            raise ValueError(f"Run all evaluations before exporting. Missing {key}")
    checks = {
        key: summary[key]
        for key in ("protocol", "bootstrap", "4k", "cpu_audit", "cuda", "effective_residual")
    }
    for row in checks["4k"].values():
        row.pop("seconds", None)
    with (target / "interventions.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["intervention", "pair", "repeat_bits", "control_bits", "target_bytes"])
        for name, rows in load(folder / "cuda_checks.json")["probes"].items():
            for i, row in enumerate(rows):
                w.writerow([name, i, row["repeat"], row["control"], row["bytes"]])
    with (target / "tail_8k.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["policy", "sequence", "bits", "target_bytes", "slot_fraction"])
        for i in range(8):
            for name, row in load(folder / f"8k_{i:02d}.json").items():
                w.writerow([name, i, row["bits"], row["nbytes"], row["retention_ratio"]])
    (target / "checks.json").write_text(
        json.dumps(checks, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    (target / "paired.csv").write_text(
        (folder / "paired.csv").read_text(encoding="utf8"), encoding="utf8"
    )


def read_table(path, columns):
    """Index by explicit IDs so that spreadsheet sorting cannot change the pairings."""
    values = {}
    with path.open(newline="", encoding="utf8") as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in columns)
            if key in values:
                raise ValueError(f"Duplicate row in {path.name}: {key}")
            values[key] = row
    return values


def replay(folder):
    """Recompute matched gains, intervention effects and tail losses with NumPy alone."""
    checks = load(folder / "checks.json")
    p = checks["protocol"]
    n = p["pairs"]
    paired = read_table(folder / "paired.csv", ("policy", "pair", "context"))
    rows = {}
    slots = {}
    names = sorted({key[0] for key in paired})
    if len(paired) != 2 * n * len(names):
        raise ValueError("Incomplete paired cache observations")
    for name in names:
        rows[name] = []
        retained = []
        for i in range(n):
            r, c = (paired[name, str(i), side] for side in ("repeat", "control"))
            if r["target_bytes"] != c["target_bytes"]:
                raise ValueError(f"Target bytes differ for {name} pair {i}")
            rows[name].append((float(r["bits"]), float(c["bits"]), int(r["target_bytes"])))
            retained.extend(float(x["slot_fraction"]) for x in (r, c))
        slots[name] = float(np.mean(retained))

    opts = {"B": checks["bootstrap"]["draws"], "seed": checks["bootstrap"]["seed"]}
    cache = bootstrap(rows, "full", ["full", "C"], **opts)
    print(f"Matched retrieval, gap {p['gap']}, {n} pairs (BPB)")
    print("Policy           Slots      Gain   Change vs full [95% CI]")
    for name, x in cache.items():
        d = x["gain_minus_full"]
        print(
            f"{name:14} {slots[name]:7.2%}  {x['gain']['estimate']:+.5f}  "
            f"{d['estimate']:+.5f} [{d['lo']:+.5f}, {d['hi']:+.5f}]"
        )
    print("\n8K text, final 1,024 targets per sequence")
    tails = read_table(folder / "tail_8k.csv", ("policy", "sequence"))
    lm = {}
    for name in sorted({k[0] for k in tails}):
        delta = []
        retained = []
        for i in range(8):
            r = tails[name, str(i)]
            f = tails["full", str(i)]
            if r["target_bytes"] != f["target_bytes"]:
                raise ValueError(f"Target bytes differ for {name} sequence {i}")
            size = int(r["target_bytes"])
            delta.append(float(r["bits"]) / size - float(f["bits"]) / size)
            retained.append(float(r["slot_fraction"]))
        lm[name] = float(np.mean(delta))
        print(f"{name:14} {np.mean(retained):7.2%}  {lm[name]:+.7f} BPB vs full")

    interventions = read_table(folder / "interventions.csv", ("intervention", "pair"))
    scores = {}
    for name in sorted({k[0] for k in interventions}):
        scores[name] = []
        for i in range(n):
            r = interventions[name, str(i)]
            if int(r["target_bytes"]) != rows["full"][i][2]:
                raise ValueError(f"Unmatched intervention pair {i}")
            scores[name].append(
                (float(r["repeat_bits"]), float(r["control_bits"]), int(r["target_bytes"]))
            )
    probes = bootstrap(scores, "full", ["full"], **opts)
    print("\nMatched gain lost after removing each branch (positive = worse)")
    for i in range(8):
        loc, sem = (-probes[f"L{i}_{b}"]["gain_minus_full"]["estimate"] for b in ("loc", "sem"))
        print(f"L{i}   rotary {loc:+.5f}   content {sem:+.5f}")
    return cache, lm, probes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out-dir", type=Path, help="Directory with per-run JSON files")
    mode.add_argument("--replay", type=Path, help="Recompute tables from exported observations")
    parser.add_argument("--export-dir", type=Path, help="Export observations after a complete run")
    args = parser.parse_args()
    if args.replay:
        if args.export_dir:
            parser.error("--export-dir requires --out-dir")
        replay(args.replay)
    else:
        summarize(args.out_dir)
        if args.export_dir:
            export_results(args.out_dir, args.export_dir)
