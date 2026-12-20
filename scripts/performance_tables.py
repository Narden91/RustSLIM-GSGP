"""Summarize process replicates within each seed before pairing seeds."""

from collections import defaultdict
import csv
import hashlib
import itertools
import json
from math import isclose
from statistics import median, quantiles


def write(out, name, rows):
    with (out / name).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def interval(values):
    # Enumerate the empirical bootstrap exactly for the three prespecified seeds.
    estimates = [median(sample) for sample in itertools.product(values, repeat=len(values))]
    cuts = quantiles(estimates, n=40, method="inclusive")
    return median(values), cuts[0], cuts[-1]


def tables(out):
    cfg = json.loads((out / "config.json").read_text())
    if hashlib.sha256((out / "indices.json").read_bytes()).hexdigest() != cfg["indices_sha256"]:
        raise ValueError("Airfoil split digest mismatch")
    hashes = json.loads((out / "binaries.json").read_text())
    if len(set(hashes.values())) != 6:
        raise ValueError("expected six distinct executables")
    groups = defaultdict(dict)
    signatures = {}
    evaluations = {}
    errors = []
    for line in (out / "trials.jsonl").read_text().splitlines():
        r = json.loads(line)
        key = (r["family"], r["xo"], r["threads"], r["variant"])
        pair = (r["seed"], r["repeat"])
        if "error" in r:
            errors.append((key, pair, r["error"]))
            continue
        if (
            hashlib.sha256(json.dumps(r["predictions"]).encode()).hexdigest()
            != r["prediction_sha256"]
        ):
            errors.append((key, pair, "prediction digest mismatch"))
        spec = dict(cfg["cases"][key[0]], n_jobs=key[2])
        if key[0] == "Gsgp":
            spec.update(p_xo=key[1], reconstruct=key[3] != "no_reconstruction")
        if (
            r["trial"]["spec"] != {key[0]: spec}
            or r["trial"]["seed"] != pair[0]
            or r["trial"]["diagnostics"] != (key[3] == "diagnostics")
            or r["trial"]["validation_only"] != (key[3] in ("validation", "no_reconstruction"))
        ):
            errors.append((key, pair, "unmatched trial parameters"))
        score = r.get("test_rmse", r.get("validation_rmse"))
        count_key = (*key[:2], pair[0], key[3] == "no_cache")
        if evaluations.setdefault(count_key, r["evaluations"]) != r["evaluations"]:
            errors.append((key, pair, "training score count changed"))
        if key[0] == "Gsgp" and r["evaluations"] != spec["pop_size"] + spec["n_iter"] * (
            spec["pop_size"] - 1
        ):
            errors.append((key, pair, "unexpected GSGP evaluation count"))
        identity = (*key[:2], r["seed"], "validation_rmse" in r, r["variant"] == "scalar")
        signature = (r["prediction_sha256"], score)
        if signatures.setdefault(identity, signature) != signature:
            errors.append((key, pair, "predictions or RMSE differ"))
        if pair in groups[key]:
            errors.append((key, pair, "duplicate process"))
        groups[key][pair] = r
    expected = set(itertools.product(cfg["seeds"], range(cfg["repeats"])))
    for key, rows in groups.items():
        if set(rows) != expected | {(cfg["seeds"][0], -1)}:
            errors.append((key, "incomplete group"))
    expected_groups = {
        (family, xo, threads, variant)
        for family, spec in cfg["cases"].items()
        for xo in (cfg["crossover"] if family == "Gsgp" else [spec.get("p_xo")])
        for threads in cfg["threads"]
        for variant in ("current", "reference")
    }
    expected_groups.update(("Gp", 0.8, 1, name) for name in ("tile64", "no_cache"))
    expected_groups.update(
        ("Gsgp", 0.5, 1, name)
        for name in ("scalar", "copy_elites", "validation", "no_reconstruction", "diagnostics")
    )
    if set(groups) != expected_groups:
        errors.append("missing or unexpected treatment")
    differences = []
    for pair, row in groups.get(("Gsgp", 0.5, 1, "scalar"), {}).items():
        base = groups["Gsgp", 0.5, 1, "current"].get(pair)
        if base:
            diffs = [
                abs(a - b) for a, b in zip(row["predictions"], base["predictions"], strict=True)
            ]
            differences.append(max(diffs))
            if max(diffs) > 1e-12 or not isclose(
                row["test_rmse"], base["test_rmse"], rel_tol=0, abs_tol=1e-12
            ):
                errors.append(("scalar", pair, "exceeds absolute tolerance 1e-12"))
    (out / "verification.json").write_text(
        json.dumps(
            {
                "scalar_max_prediction_difference": max(differences, default=None),
                "scalar_absolute_tolerance": 1e-12,
                "other_comparisons": "exact",
                "checks_failed": len(errors),
            },
            indent=2,
        )
    )
    (out / "errors.json").write_text(json.dumps(errors, indent=2))
    if errors:
        raise ValueError(f"{len(errors)} checks failed. See {out / 'errors.json'}")
    summary, ratios = [], []
    for key, trials in sorted(groups.items()):
        family, xo, threads, variant = key
        meta = dict(family=family, crossover=xo, threads=threads, variant=variant)
        fields = [
            "solve_ms",
            "predict_ms",
            "total_ms",
            "process_ms",
            "peak_bytes",
            "evaluations",
            "test_rmse",
            "validation_rmse",
        ]
        row = dict(meta, processes=len(expected))
        for field in fields:
            row[field] = (
                median(trials[p][field] for p in expected)
                if field in trials[min(expected)]
                else None
            )
        summary.append(row)
        if (variant == "current" and threads == 1) or variant == "validation":
            continue
        if variant == "reference":
            numerator, denominator = trials, groups[family, xo, threads, "current"]
            label = "reference/current"
        else:
            base = "validation" if variant == "no_reconstruction" else "current"
            numerator, denominator = groups[family, xo, 1, base], trials
            label = f"{base}-1t/{variant}-{threads}t"
        for field in fields[:5]:
            if row[field] is None:
                continue
            values = [
                median(
                    numerator[s, i][field] / denominator[s, i][field] for i in range(cfg["repeats"])
                )
                for s in cfg["seeds"]
            ]
            estimate, low, high = interval(values)
            ratios.append(
                dict(
                    meta,
                    ratio=label,
                    metric=field,
                    median=estimate,
                    low95=low,
                    high95=high,
                    by_seed=json.dumps(values),
                )
            )
    write(out, "measurements.csv", summary)
    write(out, "ratios.csv", ratios)
    report(out, summary, ratios)
    print(len(summary), "groups,", len(ratios), "paired ratios")


def report(out, summary, ratios):
    lines = [
        "# Airfoil performance",
        "",
        "Each row gives the median of nine processes across three search seeds. Times use milliseconds.",
        "Total covers solve and prediction. Process includes startup, input, split and output.",
        "Peak memory uses MiB. Evaluations count training fitness scores. RMSE uses the held-out test set.",
        "The two solve-only profiles report validation RMSE in parentheses.",
        "",
        "| Family | Crossover | Threads | Build or profile | Solve | Predict | Total | Process | Peak | Evaluations | RMSE |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:

        def display(field):
            return f"{r[field]:.4f}" if r[field] is not None else "—"

        xo = r["crossover"] if r["crossover"] is not None else "—"
        score = (
            display("test_rmse")
            if r["test_rmse"] is not None
            else f"({display('validation_rmse')})"
        )
        lines.append(
            f"| {r['family'].upper()} | {xo} | {r['threads']} | {r['variant']} | {display('solve_ms')} | "
            f"{display('predict_ms')} | {display('total_ms')} | {display('process_ms')} | "
            f"{r['peak_bytes'] / 2**20:.2f} | {r['evaluations']} | {score} |"
        )
    lines += [
        "",
        "## Paired ratios",
        "",
        "Values above one favor the denominator. Brackets give descriptive 95% seed bootstrap intervals.",
        "Three seeds on one split give limited information about uncertainty.",
        "",
        "| Family | Crossover | Threads | Ratio | Measure | Median [interval] |",
        "|---|---:|---:|---|---|---:|",
    ]
    for r in ratios:
        if r["metric"] in ("total_ms", "peak_bytes") or (
            r["variant"] == "no_reconstruction" and r["metric"] == "solve_ms"
        ):
            xo = r["crossover"] if r["crossover"] is not None else "—"
            lines.append(
                f"| {r['family'].upper()} | {xo} | {r['threads']} | {r['ratio']} | {r['metric']} | "
                f"{r['median']:.3f} [{r['low95']:.3f}, {r['high95']:.3f}] |"
            )
    (out / "airfoil.md").write_text("\n".join(lines) + "\n", encoding="utf8")
