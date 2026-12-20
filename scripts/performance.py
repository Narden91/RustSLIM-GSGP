"""Run matched Airfoil trials and retain failures and measurements in execution order."""

import argparse
import ctypes
import hashlib
import json
import math
import os
import platform
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time

from bench_build import ROOT, EXE, build, digest, git
from performance_tables import tables


def process(exe, request, cwd):
    # The Rust worker creates only threads, so its peak includes the entire process tree.
    start = time.perf_counter()
    with subprocess.Popen(
        [exe, "--trial"],
        cwd=cwd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as child:
        if os.name == "nt":
            output, error = child.communicate(request)

            class Counters(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_uint32),
                    ("faults", ctypes.c_uint32),
                    ("peak", ctypes.c_size_t),
                    ("other", ctypes.c_size_t * 7),
                ]

            counters = Counters()
            if not ctypes.windll.psapi.GetProcessMemoryInfo(
                ctypes.c_void_p(int(child._handle)), ctypes.byref(counters), ctypes.sizeof(counters)
            ):
                raise ctypes.WinError()
            peak = counters.peak
        else:
            # wait4 must reap this specific process before Popen.wait does.
            child.stdin.write(request)
            child.stdin.close()
            output = child.stdout.read()
            error = child.stderr.read()
            _, status, usage = os.wait4(child.pid, 0)
            child.returncode = os.waitstatus_to_exitcode(status)
            peak = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        if child.returncode:
            raise ValueError(f"{child.returncode}: {error.decode(errors='replace')[-400:]}")
    if peak <= 0:
        raise ValueError("unavailable peak memory")
    return output, peak, (time.perf_counter() - start) * 1000


def treatments(cfg):
    for family, spec in cfg["cases"].items():
        for xo in cfg["crossover"] if family == "Gsgp" else [spec.get("p_xo")]:
            for threads in cfg["threads"]:
                params = dict(spec, n_jobs=threads)
                if xo is not None:
                    params["p_xo"] = xo
                for variant in ["current", "reference"]:
                    yield family, params, variant
                if threads == 1:
                    if family == "Gp":
                        for variant in ("tile64", "no_cache"):
                            yield family, params, variant
                    if family == "Gsgp" and xo == 0.5:
                        for variant in (
                            "scalar",
                            "copy_elites",
                            "diagnostics",
                            "validation",
                            "no_reconstruction",
                        ):
                            yield (
                                family,
                                dict(params, reconstruct=variant != "no_reconstruction"),
                                variant,
                            )


def measure(out, cfg):
    rng = random.Random(cfg["order_seed"])
    treatments_list = list(treatments(cfg))
    warm = [(case, cfg["seeds"][0], -1) for case in treatments_list]
    runs = [
        (case, seed, rep)
        for case in treatments_list
        for seed in cfg["seeds"]
        for rep in range(cfg["repeats"])
    ]
    rng.shuffle(warm)
    rng.shuffle(runs)
    indices = None
    with (out / "trials.jsonl").open("x", encoding="utf8") as log:
        for i, ((family, params, variant), seed, rep) in enumerate(warm + runs):
            validation = variant in ("validation", "no_reconstruction")
            trial = dict(
                spec={family: params},
                seed=seed,
                validation_only=validation,
                diagnostics=variant == "diagnostics",
            )
            binary = "current" if validation or trial["diagnostics"] else variant
            row = dict(
                variant=variant,
                family=family,
                threads=params["n_jobs"],
                xo=params.get("p_xo"),
                repeat=rep,
                seed=seed,
                trial=trial,
            )
            try:
                with tempfile.TemporaryDirectory(dir=out) as cwd:
                    raw, peak, wall = process(
                        out / (binary + Path(EXE).suffix), json.dumps(trial).encode(), cwd
                    )
                data = json.loads(raw)
                if indices is None:
                    candidate = data["indices"]
                    if sorted(
                        candidate["train"] + candidate["validation"] + candidate["test"]
                    ) != list(range(1503)):
                        raise ValueError("Airfoil partitions overlap or lack rows")
                    if (
                        hashlib.sha256(json.dumps(candidate).encode()).hexdigest()
                        != cfg["indices_sha256"]
                    ):
                        raise ValueError("unexpected Airfoil split")
                    indices = candidate
                    (out / "indices.json").write_text(json.dumps(indices))
                if indices != data["indices"]:
                    raise ValueError("split changed")
                result = data["result"]
                preds = data["predictions"]
                if len(preds) != len(indices["validation" if validation else "test"]) or not all(
                    math.isfinite(x) for x in [*preds, *result.values()]
                ):
                    raise ValueError("invalid predictions or metrics")
                if result["seed"] != seed or data["evaluations"] <= 0:
                    raise ValueError("invalid seed or evaluation count")
                row.update(
                    result,
                    peak_bytes=peak,
                    process_ms=wall,
                    evaluations=data["evaluations"],
                    prediction_sha256=hashlib.sha256(json.dumps(preds).encode()).hexdigest(),
                )
                row["predictions"] = preds
                if validation:
                    row["validation_rmse"] = row.pop("test_rmse")
                    del row["predict_ms"], row["total_ms"]
            except (OSError, ValueError, TypeError, KeyError) as exc:
                row["error"] = str(exc)
                if i == 0:
                    print(exc, flush=True)
            print(json.dumps(row), file=log, flush=True)
            if i % 30 == 0:
                print(i, "of", len(warm + runs), flush=True)
    tables(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tables-only", action="store_true")
    parser.add_argument(
        "--reuse-build", type=Path, help="Reuse verified executables from an earlier build"
    )
    args = parser.parse_args()
    out = args.out.resolve()
    if args.tables_only:
        tables(out)
    else:
        cfg = json.loads((ROOT / "configs/performance.json").read_text())
        if len(bytes.fromhex(cfg["indices_sha256"])) != 32:
            parser.error("invalid split digest")
        out.mkdir(parents=True)
        metadata = dict(
            revision=git("log", "-1", "--format=%H").decode().strip(),
            rustc=subprocess.check_output(["rustc", "-Vv"], text=True),
            flags={
                k: os.environ.get(k)
                for k in ("RUSTFLAGS", "CARGO_BUILD_TARGET", "CARGO_ENCODED_RUSTFLAGS")
            },
            cpu=platform.processor(),
            logical_threads=os.cpu_count(),
            os=platform.platform(),
            python=platform.python_version(),
            precision="f64",
            lock_sha256=digest(ROOT / "Cargo.lock"),
            cargo_sha256=digest(ROOT / "Cargo.toml"),
            source_sha256={
                p.relative_to(ROOT).as_posix(): digest(p)
                for p in sorted((ROOT / "src").rglob("*.rs"))
            },
            data_sha256=digest(ROOT / "data/regression/airfoil.txt"),
            driver_sha256=digest(ROOT / "examples/benchmark.rs"),
        )
        (out / "environment.json").write_text(json.dumps(metadata, indent=2))
        (out / "changes.patch").write_bytes(
            git("diff", "--binary", "HEAD", "--", "src", "examples")
        )
        (out / "config.json").write_text(json.dumps(cfg, indent=2))
        if args.reuse_build:
            previous = args.reuse_build.resolve()
            if (
                metadata != json.loads((previous / "environment.json").read_bytes())
                or cfg["reference"]
                != json.loads((previous / "config.json").read_bytes())["reference"]
            ):
                raise ValueError("the source, build environment or reference changed")
            from bench_build import PROFILES

            recorded = json.loads((previous / "binaries.json").read_bytes())
            for variant in ["current", "reference", *PROFILES]:
                name = variant + Path(EXE).suffix
                if digest(previous / name) != recorded[name]:
                    raise ValueError(f"executable changed: {name}")
                shutil.copy(previous / name, out / name)
        else:
            build(out, cfg["reference"], True)
        hashes = {
            p.name: digest(p) for p in out.iterdir() if p.is_file() and p.suffix == Path(EXE).suffix
        }
        (out / "binaries.json").write_text(json.dumps(hashes, indent=2))
        if len(set(hashes.values())) != len(hashes):
            raise ValueError("Duplicate executable hashes. Check build isolation and CPU support.")
        measure(out, cfg)
