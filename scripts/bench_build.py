"""Build disposable instrumented copies. Never modify the checkout's solver sources."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
import os
import re
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
EXE = "benchmark.exe" if os.name == "nt" else "benchmark"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def embedded_datasets(root=ROOT):
    source = (root / "src/datasets/benchmarks.rs").read_text(encoding="utf8")
    return re.findall(r'include_str!\("\.\./\.\./(data/[^"]+)"\)', source)


def change(root, file, before, after):
    path = root / "src" / file
    code = path.read_text(encoding="utf8")
    if code.count(before) != 1:
        raise ValueError(f"Review measurement site in {path}: {before}")
    path.write_text(code.replace(before, after), encoding="utf8", newline="\n")


def instrument(root):
    # One solver per process. Count batches after deduplication and skip inherited scores.
    with (root / "src/lib.rs").open("a", encoding="utf8") as f:
        f.write("""
#[doc(hidden)]
pub static SCORES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
fn count_scores(n: usize) {
    SCORES.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}
""")
    for file, site, count in [
        (
            "gp/population.rs",
            "if pool.is_some() && cache_open && evaluated.len() > 1",
            "evaluated.len()",
        ),
        (
            "gsgp/engine.rs",
            "let mut fits = Vec::with_capacity(evaluated.len());",
            "evaluated.len()",
        ),
        ("gsgp/engine.rs", "for (tree, fit, pending) in evaluated", "evaluated.len()"),
        (
            "slim/engine.rs",
            "let population = SlimPopulation::initialize_and_evaluate(",
            "init_trees.len()",
        ),
        (
            "slim/engine.rs",
            "let built = if plans.is_empty()",
            """plans.iter().filter(|p| match p {
            OffspringPlan::Copy(i) => parents[*i].fitness.is_none(),
            _ => true,
        }).count()""",
        ),
    ]:
        change(root, "algorithms/" + file, site, f"crate::count_scores({count});\n        {site}")
    driver = root / "examples/benchmark.rs"
    source = driver.read_text(encoding="utf8")
    marker = '"result": result,'
    if source.count(marker) != 1:
        raise ValueError("Review trial output")
    driver.write_text(
        source.replace(
            marker,
            marker
            + """
            "evaluations": flora::SCORES.load(std::sync::atomic::Ordering::Relaxed),""",
        ),
        encoding="utf8",
    )


PROFILES = {
    "scalar": (
        "functions.rs",
        'if std::arch::is_x86_feature_detected!("avx2")',
        'if false && std::arch::is_x86_feature_detected!("avx2")',
    ),
    "tile64": ("tree/node.rs", "const TILE: usize = 256;", "const TILE: usize = 64;"),
    "no_cache": (
        "algorithms/gp/engine.rs",
        "if x_train.n_rows() >= FIT_CACHE_MIN_ROWS {",
        "if false && x_train.n_rows() >= FIT_CACHE_MIN_ROWS {",
    ),
    "copy_elites": (
        "algorithms/gsgp/engine.rs",
        ".map(|idx| population[idx].clone())",
        """.map(|idx| {
            let mut child = population[idx].clone();
            child.train_semantics = Arc::new((*child.train_semantics).clone());
            child
        })""",
    ),
}


def build(out, reference, profiles):
    build_root = out / "build"
    build_root.mkdir(parents=True)
    # Both builds use the same local lockfile and trial driver. Only the library differs.
    if git("diff", "--name-only", reference, "--", "Cargo.toml", "data"):
        raise ValueError("Review changed dependencies or datasets before comparing revisions")
    variants = ["reference", "current", *(PROFILES if profiles else [])]
    for variant in variants:
        root = build_root / variant
        shutil.copytree(ROOT / "src", root / "src")
        if variant == "reference":
            for name in git("diff", "--name-only", reference, "--", "src").decode().splitlines():
                (root / name).write_bytes(git("show", f"{reference}:{name}"))
            if b"??" in git("status", "--porcelain", "--untracked-files=all", "--", "src"):
                raise ValueError("Review untracked library files before building the reference")
        shutil.copytree(ROOT / "examples", root / "examples")
        for file in ("Cargo.toml", "Cargo.lock", "README.md"):
            (root / file).parent.mkdir(exist_ok=True)
            shutil.copyfile(ROOT / file, root / file)
        for name in embedded_datasets(root):
            dest = root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, dest)
        instrument(root)
        if variant in PROFILES:
            change(root, *PROFILES[variant])

    def compile_variant(variant):
        root = build_root / variant
        subprocess.run(
            [
                "cargo",
                "build",
                "--release",
                "--offline",
                "--locked",
                "--example",
                "benchmark",
                "-j",
                "3",
                "--quiet",
                "--target-dir",
                str(root / "target"),
            ],
            cwd=root,
            check=True,
        )
        executable = out / (variant + Path(EXE).suffix)
        shutil.copyfile(root / "target/release/examples" / EXE, executable)
        executable.chmod(0o755)
        print(variant, digest(executable), flush=True)

    # All builds finish before warm-up. Never share Cargo's output tree between source copies.
    with ThreadPoolExecutor(max_workers=min(3, max(1, (os.cpu_count() or 1) // 4))) as pool:
        list(pool.map(compile_variant, variants))
