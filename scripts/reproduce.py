"""Verify the release study, package the exact sources, and index local evidence."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile

from bench_build import ROOT, digest, git
from performance_tables import tables
from study_tables import summarize


def package(out):
    manifest = tomllib.loads(Path("Cargo.toml").read_text())
    name = "{name}-{version}".format(**manifest["package"])
    subprocess.run(
        [
            "cargo",
            "package",
            "--offline",
            "--allow-dirty",
            "--locked",
            "--target-dir",
            "target/release-check",
        ],
        check=True,
    )
    crate = Path("target/release-check/package") / f"{name}.crate"
    embedded = re.findall(
        r'include_str!\("\.\./\.\./(data/[^"]+)"\)',
        Path("src/datasets/benchmarks.rs").read_text(encoding="utf8"),
    )
    with tarfile.open(crate) as archive:
        files = {f.name.removeprefix(name + "/") for f in archive if f.isfile()}
        if {f for f in files if f.startswith("data/") and f.endswith(".txt")} != set(embedded):
            raise ValueError("unexpected dataset inventory")
        if any(f.startswith(("development/", "results/", "target/")) for f in files):
            raise ValueError("local results in package")
        for f in [
            *embedded,
            "LICENSE",
            "docs/redistribution.md",
            "configs/release.json",
            "scripts/reproduce.py",
            "examples/benchmark.rs",
            "examples/experiment.rs",
        ]:
            if archive.extractfile(name + "/" + f).read() != Path(f).read_bytes():
                raise ValueError(f"crate differs from workspace: {f}")
        if "Cargo.lock" not in files:
            raise ValueError("lockfile missing from crate")
    shutil.copyfile(crate, out / crate.name)
    (out / "inventory.txt").write_text("\n".join(sorted(files)) + "\n")
    return {f: digest(Path(f)) for f in embedded}


def verify(study, cfg):
    for name, expected in cfg["study_sha256"].items():
        if digest(study / name) != expected:
            raise ValueError(f"release differs from accepted baseline: {name}")
    splits = json.loads((study / "indices.json").read_bytes())
    if splits["split_seed"] != cfg["split_seed"]:
        raise ValueError("split seed differs")
    for ds in json.loads((study / "manifest.json").read_bytes())["datasets"].values():
        split = splits[ds["dataset"]]
        train, test = split["train"], split["test"]
        if (
            len(train) != ds["n_train"]
            or len(test) != ds["n_test"]
            or sorted(train + test) != list(range(len(train) + len(test)))
        ):
            raise ValueError("invalid study split")


def verify_scores(perf):
    """Recompute every RMSE from the ordered target rows and the worker predictions."""
    with Path("data/regression/airfoil.txt").open(newline="", encoding="utf8") as f:
        rows = csv.reader(f)
        next(rows)
        targets = [float(row[-1]) for row in rows]
    split = json.loads((perf / "indices.json").read_bytes())
    with (perf / "trials.jsonl").open(encoding="utf8") as records:
        for line in records:
            row = json.loads(line)
            partition = "validation" if row["trial"]["validation_only"] else "test"
            indices = split[partition]
            squares = (
                (targets[i] - v) ** 2 for i, v in zip(indices, row["predictions"], strict=True)
            )
            score = math.sqrt(math.fsum(squares) / len(indices))
            if not math.isclose(score, row[partition + "_rmse"], rel_tol=1e-12):
                raise ValueError(
                    f"{row['family']} seed {row['seed']} disagrees with {partition} targets"
                )


def rebuild(out):
    manifest = json.loads((out / "manifest.json").read_bytes())
    cfg = manifest["protocol"]
    outputs = {
        "performance/" + name
        for name in (
            "ratios.csv",
            "measurements.csv",
            "airfoil.md",
            "verification.json",
            "errors.json",
        )
    }
    for file, sha in manifest["files"].items():
        if (file.startswith("tables/") or file in outputs) and not (out / file).exists():
            continue
        if digest(out / file) != sha:
            raise ValueError(f"archive checksum mismatch: {file}")
    verify(out / "study", cfg)
    with tempfile.TemporaryDirectory(dir=out) as folder:
        target = Path(folder)
        summarize(out / "study", target / "tables", cfg)
        perf = target / "performance"
        perf.mkdir()
        for name in ("config.json", "trials.jsonl", "binaries.json", "indices.json"):
            shutil.copyfile(out / "performance" / name, perf / name)
        tables(perf)
        outputs.update("tables/" + f.name for f in (target / "tables").iterdir())
        for name in outputs:
            if digest(target / name) != manifest["files"][name]:
                raise ValueError(f"reproduction failed: {name}")
        for name in outputs:
            if not (out / name).exists():
                (out / name).parent.mkdir(exist_ok=True)
                shutil.copyfile(target / name, out / name)


def release(out, performance):
    cfg = json.loads((ROOT / "configs/release.json").read_bytes())
    rustc = subprocess.check_output(["rustc", "-Vv"], text=True)
    if platform.python_version() != cfg["python"] or rustc.split()[1] != cfg["rust"]:
        raise ValueError("use the Python and Rust versions in configs/release.json")
    out.mkdir(parents=True)
    datasets = package(out)
    study = out / "study"
    command = [
        "cargo",
        "run",
        "--release",
        "--offline",
        "--locked",
        "--example",
        "experiment",
        "--",
        "--seed",
        str(cfg["concrete_seed"]),
        "--indices",
        "--out",
        str(study),
    ]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    verify(study, cfg)
    summarize(study, out / "tables", cfg)
    perf = out / "performance"
    if performance is None:
        subprocess.run([sys.executable, "scripts/performance.py", str(perf)], check=True)
    else:
        perf.mkdir()
        for name in (
            "trials.jsonl",
            "indices.json",
            "environment.json",
            "config.json",
            "binaries.json",
            "changes.patch",
        ):
            shutil.copyfile(performance / name, perf / name)
    env = json.loads((perf / "environment.json").read_bytes())
    revision = git("log", "-1", "--format=%H").decode().strip()
    if (
        env["revision"] != revision
        or env["rustc"] != rustc
        or env["cargo_sha256"] != digest(Path("Cargo.toml"))
        or env["source_sha256"] != {p.as_posix(): digest(p) for p in Path("src").rglob("*.rs")}
        or env["lock_sha256"] != digest(Path("Cargo.lock"))
        or env["data_sha256"] != datasets["data/regression/airfoil.txt"]
        or env["driver_sha256"] != digest(Path("examples/benchmark.rs"))
        or (perf / "changes.patch").read_bytes()
        != git("diff", "--binary", "HEAD", "--", "src", "examples")
        or json.loads((perf / "config.json").read_bytes())
        != json.loads(Path(cfg["performance"]).read_bytes())
    ):
        raise ValueError("benchmark provenance differs from the release")
    tables(perf)
    verify_scores(perf)
    for name in (
        "scripts/reproduce.py",
        "scripts/study_tables.py",
        "scripts/performance_tables.py",
        "scripts/bench_build.py",
        "scripts/performance.py",
        "docs/campaign-matrix.json",
        "docs/campaign-result.json",
        "docs/reproduction.md",
        "docs/redistribution.md",
        "configs/performance.json",
        "configs/release.json",
        "LICENSE",
    ):
        (out / name).parent.mkdir(exist_ok=True)
        shutil.copyfile(name, out / name)
    shutil.copyfile(perf / "airfoil.md", out / "docs/airfoil.md")
    reference = json.loads((perf / "config.json").read_bytes())["reference"]
    (out / "reference.patch").write_bytes(git("diff", "--binary", "-R", reference, "--", "src"))
    shutil.copyfile("Cargo.lock", out / "Cargo.lock")
    (out / "changes.patch").write_bytes(git("diff", "--binary", "HEAD"))
    (out / "status.txt").write_bytes(git("status", "--short", "--untracked-files=all"))
    metadata = dict(
        protocol=cfg,
        revision=revision,
        rustc=rustc,
        datasets=datasets,
        python=platform.python_version(),
        platform=platform.platform(),
        cpu=platform.processor(),
        logical_threads=os.cpu_count(),
        study_threads=1,
        study_command=command[:-1] + ["study"],
        flags={k: os.environ.get(k) for k in env["flags"]},
        files={
            p.relative_to(out).as_posix(): digest(p)
            for p in sorted(out.rglob("*"))
            if p.is_file() and "build" not in p.relative_to(out).parts and p.suffix != ".exe"
        },
    )
    (out / "manifest.json").write_text(json.dumps(metadata, indent=2))
    rebuild(out)
    with zipfile.ZipFile(str(out) + ".zip", "x", zipfile.ZIP_DEFLATED) as archive:
        for name in [*metadata["files"], "manifest.json"]:
            archive.write(out / name, name)
    print("Verified local archive", out.name, digest(Path(str(out) + ".zip")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--performance", type=Path, help="Reuse a matching measurement directory")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Check an extracted archive and regenerate its tables",
    )
    args = parser.parse_args()
    if args.rebuild:
        rebuild(args.out.resolve())
    else:
        if Path.cwd() != ROOT:
            parser.error("run from the repository root")
        release(args.out.resolve(), args.performance)
