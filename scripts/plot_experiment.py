"""Generate publication-ready figures and captions for a SLIM-GSGP experiment bundle.

Reads an ``ExperimentDir`` folder (``manifest.json``, ``models/*_explain_*.json``,
``stn/*_stn.json``, and ``metrics/*_convergence.csv``) and writes vector PDF and
high-DPI PNG plots plus ``captions.md`` into ``<experiment_dir>/plots/``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterator, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import to_hex, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np
from scipy.stats import wilcoxon

# ---------------------------------------------------------------------------
# Self-contained manuscript-figures style engine
# ---------------------------------------------------------------------------

CREAM, NEUTRAL, INK, MUTED, RULE = "#F7F3E8", "#BDBDBD", "#1E242B", "#555E68", "#CBD2D9"

PALETTES: dict[str, dict[str, Any]] = {
    "A": {"name": "Dusty teal / sand / olive", "colors": ["#46788E", "#78B7C9", "#F6E093", "#E58B7B", "#97B319"],
          "diverging": ("#46788E", CREAM, "#E58B7B"),
          "notes": "Groups 2, 4, 5 share lightness (L* 67-71); pair with hatching, markers, or line styles."},
    "B": {"name": "Navy / sky / amber", "colors": ["#203888", "#518DDD", "#A7D2E4", "#F5D7A3", "#E19C66"],
          "diverging": ("#203888", CREAM, "#E19C66"),
          "notes": "Groups 3 and 4 are light; line_colors() darkens thin strokes."},
    "C": {"name": "Teal / sage / coral", "colors": ["#299D8F", "#8AB07C", "#E7C66B", "#F3A361", "#E66D50"],
          "diverging": ("#299D8F", CREAM, "#E66D50"),
          "notes": "Groups 3 and 4 are close under deuteranopia; pair with markers or hatching."},
    "D": {"name": "House style: blue / green / red", "colors": ["#0F4D92", "#8BCF8B", "#B64342", "#42949E", "#9A4D8E"],
          "diverging": ("#0F4D92", "#F7F7F7", "#B64342"),
          "notes": "Groups 4 and 5 are close under deuteranopia; groups 3 and 5 share greyscale lightness."},
}

VENUE_WIDTH_MM: dict[str, dict[str, float]] = {
    "a4": {"single": 85.0, "double": 170.0},
    "nature": {"single": 89.0, "onehalf": 120.0, "double": 183.0},
    "cell": {"single": 85.0, "onehalf": 114.0, "double": 174.0},
    "elsevier": {"single": 90.0, "onehalf": 140.0, "double": 190.0},
    "ieee": {"single": 88.9, "double": 181.0},
    "plos": {"single": 132.0, "double": 190.5},
    "springer": {"single": 84.0, "double": 174.0},
}

VERSION_LABELS = {
    "PlusSig2": "SLIM+SIG2", "MulSig2": "SLIM*SIG2", "PlusSig1": "SLIM+SIG1",
    "MulSig1": "SLIM*SIG1", "PlusAbs": "SLIM+ABS", "MulAbs": "SLIM*ABS",
}
_MATHTEXT_MAP = {"⊘": r"$\oslash$", "∈": r"$\in$", "★": r"$\bigstar$", "∝": r"$\propto$"}


def palette(key: str = "A") -> list[str]:
    return list(PALETTES[key]["colors"])


def _rel_luminance(hex_color: str) -> float:
    rgb = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in to_rgb(hex_color)]
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def line_colors(key: str = "A", max_luminance: float = 0.55, factor: float = 0.72) -> list[str]:
    return [to_hex([v * factor for v in to_rgb(c)]) if _rel_luminance(c) > max_luminance else c for c in palette(key)]


def tint(hex_color: str, strength: float) -> str:
    r, g, b = to_rgb(hex_color)
    return to_hex((1.0 - strength * (1.0 - r), 1.0 - strength * (1.0 - g), 1.0 - strength * (1.0 - b)))


def darken(hex_color: str, factor: float = 0.72) -> str:
    return to_hex([v * factor for v in to_rgb(hex_color)])


def text_on(hex_color: str) -> str:
    return "#FFFFFF" if _rel_luminance(hex_color) < 0.34 else "#1A1A1A"


def math_safe(text: str) -> str:
    for ch, repl in _MATHTEXT_MAP.items():
        if ch in text:
            text = text.replace(ch, repl)
    return text


def figsize(venue: str = "a4", column: str = "double", aspect: float = 0.75) -> tuple[float, float]:
    w_in = VENUE_WIDTH_MM[venue][column] / 25.4
    return (w_in, w_in * aspect)


def apply_style(key: str = "A", font_size: float = 7.0, font: str = "Arial") -> None:
    """Configure print-ready matplotlib defaults (7 pt sans-serif, 0.6 pt spines, Type 42 fonts)."""
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [font, "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans", "font.size": font_size,
        "axes.titlesize": font_size + 1.0, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": font_size, "axes.labelcolor": INK, "text.color": INK,
        "xtick.labelsize": font_size - 1.0, "ytick.labelsize": font_size - 1.0,
        "xtick.color": INK, "ytick.color": INK, "legend.fontsize": font_size - 0.8, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "axes.edgecolor": "#333333",
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "lines.linewidth": 1.2, "lines.markersize": 3.5, "patch.linewidth": 0.5, "axes.grid": False,
        "axes.prop_cycle": mpl.cycler(color=line_colors(key)),
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "figure.dpi": 150, "savefig.dpi": 600, "savefig.bbox": None,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })


def save_figure(fig: plt.Figure, stem: Path, formats: Sequence[str], dpi: int = 600) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [stem.with_suffix(f".{ext.lstrip('.')}") for ext in formats]
    for p in paths:
        fig.savefig(p, dpi=dpi, facecolor="white")
    return paths


def _round_box(ax: plt.Axes, x: float, y: float, w: float, h: float, r: float = 0.9, **kw: Any) -> FancyBboxPatch:
    patch = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}", **kw)
    ax.add_patch(patch)
    return patch


Plot = tuple[str, plt.Figure, str, str]


# ---------------------------------------------------------------------------
# Statistics, text helpers, and ExperimentDir auto-discovery
# ---------------------------------------------------------------------------


def paired_wilcoxon(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    arr_a, arr_b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    diff = arr_a - arr_b
    if diff.size == 0 or np.allclose(diff, 0.0):
        return (0.0, 1.0)
    try:
        res = wilcoxon(arr_a, arr_b, zero_method="zsplit")
        return (float(res.statistic), float(res.pvalue))
    except ValueError:
        return (0.0, 1.0)


def fmt_p(p: float) -> str:
    if p < 1e-3:
        mant, exp = f"{p:.1e}".split("e")
        # Mathtext exponent: Arial has no superscript minus glyph.
        return f"{mant}$\\times 10^{{{int(exp)}}}$"
    return f"{p:.3f}" if p < 0.01 else f"{p:.2f}"


def short_group_label(group: str) -> str:
    m = re.search(r"p_inflate\s*=\s*([0-9.]+)", group)
    return f"P(inflate) = {m.group(1)}" if m else group


def _block_formula_lines(block: dict[str, Any]) -> list[str]:
    def tight(s: str) -> str:
        return re.sub(r"\s+·\s+", "·", re.sub(r"\s+-\s+", "−", re.sub(r"\s+\+\s+", "+", s)))

    kind, inner = block["kind"], block.get("inner_formulas") or []
    if kind == "Base":
        return [inner[0] if inner else block.get("formula", "")]
    if kind == "SIG2" and len(inner) == 2:
        return [f"σ({tight(inner[0])})", f"− σ({tight(inner[1])})"]
    if kind == "SIG1" and len(inner) == 1:
        return [f"2·σ({tight(inner[0])}) − 1"]
    if kind == "ABS" and len(inner) == 1:
        return [f"1 − 2/(1 + |{tight(inner[0])}|)"]
    return [tight(block.get("formula", ""))]


def _wrap_preserving(line: str, limit: int = 43) -> list[str]:
    if len(line) <= limit:
        return [line]
    for sep in (" ⊘ ", "−", "+", "·"):
        idx = line.rfind(sep, 4, limit)
        if idx > 0:
            return [line[:idx].rstrip(), line[idx:].lstrip()]
    return [line[:limit], line[limit:]]


def _nudge_positions(values: list[float], min_gap: float, lo: float, hi: float) -> list[float]:
    if len(values) < 2:
        return list(values)
    order = sorted(range(len(values)), key=lambda i: values[i])
    pos = [values[i] for i in order]
    for _ in range(12):
        moved = False
        for i in range(len(pos) - 1):
            if pos[i + 1] - pos[i] < min_gap:
                shift = 0.5 * (min_gap - (pos[i + 1] - pos[i]))
                pos[i], pos[i + 1] = max(lo, pos[i] - shift), min(hi, pos[i + 1] + shift)
                moved = True
        if not moved:
            break
    out = [0.0] * len(values)
    for idx, y in zip(order, pos):
        out[idx] = y
    return out


def _resolve_artifact(
    root: Path, artifacts: dict[str, list[str]] | None, subdir: str, suffix: str,
) -> Path | None:
    if artifacts is None:
        matches = [p for p in (root / subdir).glob(f"*{suffix}") if p.is_file()]
    else:
        matches = [root / rel.replace("\\", "/") for rel in artifacts.get(subdir, []) if rel.endswith(suffix)]
    if len(matches) > 1:
        raise ValueError(f"Multiple {subdir} files match *{suffix}. List one per plot in manifest.json.")
    if not matches:
        return None
    path = matches[0]
    if not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing file or path outside experiment directory: {path}")
    return path


def _match_dataset_meta(datasets: dict[str, Any], path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    stem = path.stem.lower()
    keys = [key for key in datasets if stem == key.lower() or stem.startswith(key.lower() + "_")]
    if keys:
        return datasets[max(keys, key=len)]
    return {}


def load_experiment_bundle(exp_dir: Path) -> dict[str, Any]:
    """Use only listed files when a manifest exists. Older folders require unique matches."""
    mpath = exp_dir / "manifest.json"
    manifest: dict[str, Any] = json.loads(mpath.read_text(encoding="utf-8")) if mpath.is_file() else {}
    if manifest.get("schema_version", 1) != 1:
        raise ValueError("Unsupported experiment schema version")
    ds = manifest.get("datasets", {})
    art = manifest.get("artifacts", {}) if mpath.is_file() else None
    exp_test = _resolve_artifact(exp_dir, art, "models", "_explain_test.json")
    exp_train = _resolve_artifact(exp_dir, art, "models", "_explain_train.json") if exp_test else None
    if exp_train and exp_test and exp_train.name.removesuffix("_explain_train.json") != exp_test.name.removesuffix("_explain_test.json"):
        raise ValueError("Training and test explanations refer to different models")
    stn_path = _resolve_artifact(exp_dir, art, "stn", ".json")
    conv_path = _resolve_artifact(exp_dir, art, "metrics", "_convergence.csv")
    return {
        "manifest": manifest, "explain_test_path": exp_test, "explain_train_path": exp_train,
        "explain_meta": _match_dataset_meta(ds, exp_test),
        "stn_path": stn_path, "stn_meta": _match_dataset_meta(ds, stn_path),
        "conv_path": conv_path, "conv_meta": _match_dataset_meta(ds, conv_path),
    }


# ---------------------------------------------------------------------------
# Figure 1: SLIM Explainability
# ---------------------------------------------------------------------------


def _draw_block_card(
    ax: plt.Axes, x: float, y_bot: float, w: float, h: float, block: dict[str, Any],
    feat_map: dict[int, str], mlbl: str, colors: list[str], is_base: bool,
) -> None:
    contrib = block.get("contribution") or {}
    loo, cum = contrib.get("loo_fitness_degradation"), contrib.get("cumulative_fitness")
    if is_base:
        accent, bg, hatch, pill_txt, title = colors[0], tint(colors[0], 0.11), None, (f"{mlbl} {cum:.2f}" if cum is not None else "Base"), "B0 · Base"
    else:
        pos = (loo is None) or (loo > 0.0)
        accent, bg, hatch = (colors[4], tint(colors[4], 0.05), None) if pos else (colors[3], tint(colors[3], 0.09), "///")
        pill_txt, title = (f"LOO {loo:+.2f}" if loo is not None else "LOO —"), f"Δ{block['index']} · {block['kind']}"

    card = _round_box(ax, x, y_bot, w, h, 0.9, facecolor=bg, edgecolor="#3F4750", lw=0.65, zorder=3)
    _round_box(ax, x, y_bot, 1.15, h, 0.45, facecolor=accent, edgecolor="none", zorder=3.5).set_clip_path(card)
    pad_l, pad_r, top_y = x + 2.2, x + w - 1.2, y_bot + h - 2.55
    ax.text(pad_l, top_y, title, fontsize=6.6, fontweight="bold", color=INK, va="center", zorder=5)
    if not is_base and block.get("ms") is not None:
        ax.text(x + w * 0.43, top_y, f"ms = {block['ms']:.2f}", fontsize=6.0, color=MUTED, va="center", zorder=5)

    pw, ph = (11.2 if is_base else 10.4), 3.3
    _round_box(ax, pad_r - pw, top_y - ph / 2.0, pw, ph, 0.65, facecolor=accent, edgecolor="#2F353B", lw=0.5, hatch=hatch, zorder=4.5)
    ax.text(pad_r - pw / 2.0, top_y, pill_txt, fontsize=6.0, fontweight="bold", color=text_on(accent), va="center", ha="center", zorder=5)

    body = [wl for raw in _block_formula_lines(block) for wl in _wrap_preserving(raw, limit=36)]
    if is_base:
        ax.text(pad_l, y_bot + h * 0.52, math_safe(body[0]), fontsize=6.5, fontweight="bold", color=darken(colors[0], 0.85), va="center", zorder=5)
        ax.text(pad_l, y_bot + h * 0.29, "Initial base predictor (fixed in LOO)", fontsize=6.0, color=MUTED, va="center", zorder=5)
    else:
        fsize, y0, dy = (6.0, y_bot + h * 0.56, h * 0.21) if len(body) <= 2 else (6.0, y_bot + h * 0.63, h * 0.165)
        for li, line in enumerate(body[:3]):
            ax.text(pad_l, y0 - li * dy, math_safe(line), fontsize=fsize, color=INK, va="center", zorder=5)

    foot_y = y_bot + 1.85
    ax.text(pad_l, foot_y, f"{block['nodes']}n · d={block['depth']}", fontsize=6.0, fontweight="bold", color="#3A4149", va="center", zorder=5)
    fnames = [feat_map.get(fi, f"x{fi}") for fi in block.get("features", [])]
    feat_str = f"{fnames[0]}, {fnames[1]} +{len(fnames) - 2}" if len(fnames) > 2 else (", ".join(fnames) or "const")
    ax.text(pad_r, foot_y, feat_str, fontsize=6.0, color=MUTED, va="center", ha="right", zorder=5)


def plot_explainability(
    test_exp: dict[str, Any], train_exp: dict[str, Any] | None, meta: dict[str, Any],
    palette_key: str, venue: str, column: str,
) -> Iterator[Plot]:
    colors, strokes = palette(palette_key), line_colors(palette_key)
    blocks, deltas, comp = test_exp["blocks"], test_exp["blocks"][1:], test_exp["complexity"]
    n_delta, ver_raw = len(deltas), str(test_exp.get("version", "PlusSig2"))
    ver_lbl, is_mul = VERSION_LABELS.get(ver_raw, ver_raw), ver_raw.startswith("Mul")
    mraw = (test_exp.get("metric_name") or "rmse").lower()
    mlbl = "R²" if mraw == "r2" else (mraw.upper() if mraw in {"rmse", "mse", "mae"} else mraw)

    unit, cfg = str(meta.get("unit", "")), meta.get("config", {})
    usfx = f" {unit}" if unit else ""
    display_ds = str(meta.get("display_name") or meta.get("dataset") or "Dataset")
    n_train = meta.get("n_train") or (train_exp.get("n_samples") if train_exp else None)
    n_test, mean_test = meta.get("n_test") or test_exp.get("n_samples"), meta.get("train_mean_test_rmse")

    test_cum = [b["contribution"]["cumulative_fitness"] for b in blocks]
    train_cum = [b["contribution"]["cumulative_fitness"] for b in train_exp["blocks"]] if train_exp else None
    loo_vals = [b["contribution"]["loo_fitness_degradation"] for b in deltas]
    final_test = test_exp.get("full_fitness", test_cum[-1])
    final_train = train_exp.get("full_fitness", train_cum[-1]) if (train_exp and train_cum) else None
    n_pos, (lo_loo, hi_loo) = sum(v > 0 for v in loo_vals), ((min(loo_vals), max(loo_vals)) if loo_vals else (0.0, 0.0))

    cfg_bits = [ver_lbl] + [lbl for k, lbl in [("seed", f"seed = {cfg.get('seed')}"), ("n_iter", f"n_iter = {cfg.get('n_iter')}"),
                            ("ms_upper", f"ms ∈ [0, {cfg.get('ms_upper', 0):g}]"), ("init_depth", f"init_depth = {cfg.get('init_depth')}"),
                            ("max_depth", f"max_depth = {cfg.get('max_depth')}")] if k in cfg]
    final_s = f"Final {final_test:.2f} vs {mean_test:.2f}{usfx} mean baseline" if mean_test is not None else f"Final {final_test:.2f}{usfx}"
    details = f"{display_ds} ({meta.get('split', 'unknown')}, n_train = {n_train}, n_test = {n_test}). {', '.join(cfg_bits)}."

    ncols, card_h, v_gap, root_h, root_gap = 3, 14.8, 2.4, 6.2, 3.4
    nrows = max(1, math.ceil((len(blocks) + 1) / ncols))
    canvas_h = nrows * card_h + (nrows - 1) * v_gap + root_h + root_gap + 1.8
    w_in, _ = figsize(venue, column, aspect=1.0)
    fig = plt.figure(figsize=(w_in, 0.96 * nrows + 0.88))
    ax_a = fig.add_axes([0.01, 0.01, 0.98, 0.98])
    ax_a.set(xlim=(0.0, 100.0), ylim=(0.0, canvas_h))
    ax_a.set_axis_off()

    root_y = canvas_h - root_h - 0.6
    rop, req = ("×", "ŷ = clamp(B0 · Π Δk)") if is_mul else ("+", "ŷ = clamp(B0 + Σ Δk)")
    _round_box(ax_a, 13.5, root_y, 73.0, root_h, 1.2, facecolor=colors[0], edgecolor="#2B3238", lw=0.75, zorder=4)
    ax_a.text(50.0, root_y + root_h / 2.0, f"{ver_lbl} root combiner ({rop})   ·   {req}", fontsize=7.2, fontweight="bold", color=text_on(colors[0]), va="center", ha="center", zorder=5)

    h_gap = 1.6
    card_w = (100.0 - 2.0 * h_gap) / ncols
    col_x = [c * (card_w + h_gap) for c in range(ncols)]
    col_cx, first_top = [x0 + card_w / 2.0 for x0 in col_x], root_y - root_gap
    row_bots = [first_top - (r + 1) * card_h - r * v_gap for r in range(nrows)]
    gutter_x, bus_kw = col_x[0] + card_w + h_gap / 2.0, dict(color="#9AA3AC", lw=0.75, zorder=1)

    rail0, max_r0 = first_top + root_gap * 0.48, min(len(blocks) - 1, ncols - 1)
    ax_a.plot([50.0, 50.0], [root_y, rail0], **bus_kw)
    ax_a.plot([col_cx[0], col_cx[max_r0]], [rail0, rail0], **bus_kw)
    for c in range(max_r0 + 1):
        ax_a.plot([col_cx[c], col_cx[c]], [rail0, first_top], **bus_kw)
    if nrows > 1:
        last_r = (len(blocks) - 1) // ncols
        ax_a.plot([gutter_x, gutter_x], [rail0, row_bots[last_r] + card_h + v_gap * 0.5], **bus_kw)
        for r in range(1, last_r + 1):
            ry = row_bots[r] + card_h + v_gap * 0.5
            cols = [i % ncols for i in range(r * ncols, min(len(blocks), (r + 1) * ncols))]
            ax_a.plot([min(gutter_x, min(col_cx[c] for c in cols)), max(gutter_x, max(col_cx[c] for c in cols))], [ry, ry], **bus_kw)
            for c in cols:
                ax_a.plot([col_cx[c], col_cx[c]], [ry, row_bots[r] + card_h], **bus_kw)

    feat_map = {f["feature_index"]: f["feature_name"] for f in test_exp.get("features", [])}
    for idx, blk in enumerate(blocks):
        r, c = divmod(idx, ncols)
        _draw_block_card(ax_a, col_x[c], row_bots[r], card_w, card_h, blk, feat_map, mlbl, colors, idx == 0)

    nx, ny = col_x[ncols - 1], row_bots[nrows - 1]
    _round_box(ax_a, nx, ny, card_w, card_h, 0.9, facecolor="#F8F9FA", edgecolor="#AEB7C0", lw=0.7, ls="--", zorder=3)
    ax_a.text(nx + 1.8, ny + card_h - 2.25, "Notation & conventions", fontsize=6.4, fontweight="bold", color=INK, va="center")
    ms_note = f"ms: step weight in [0, {cfg['ms_upper']:g}]; σ: sigmoid" if "ms_upper" in cfg else "ms: step weight; σ: sigmoid"
    for ni, line in enumerate([ms_note, "⊘: protected div (|b| <= 0.001 => 1)", "clamp: final output in [-1e12, 1e12]",
                               f"LOO pill: exact test Δ{mlbl}" + (f" ({unit})" if unit else "")]):
        ax_a.text(nx + 1.8, ny + card_h - 4.75 - ni * 2.25, math_safe(line), fontsize=5.35, color=MUTED, va="center")

    yield "model_blocks", fig, f"{ver_lbl} model blocks", (
        f"{details} Base tree and {n_delta} delta blocks with simplified expressions, "
        f"{comp['total_nodes']} nodes and depth {comp['depth']}. LOO denotes leave-one-block-out test degradation."
    )

    xs = np.arange(len(blocks))
    labels = ["B0"] + [f"Δ{b['index']}" for b in deltas]
    fig, ax_b1 = plt.subplots(figsize=figsize(venue, column, 0.54), constrained_layout=True)
    ax_b1.axvline(0.5, color="#C8CFD6", lw=0.75, ls="--", zorder=1)
    if mean_test is not None:
        ax_b1.axhline(mean_test, color="#666C73", lw=1.0, ls=":", zorder=1.5)
        ax_b1.text(xs[-1] + 0.25, mean_test + (max(test_cum) - min(test_cum)) * 0.045, f"Predicting the training mean: {mean_test:.2f}{usfx}",
                   fontsize=6.1, style="italic", color=MUTED, ha="right", va="bottom")

    ax_b1.plot(xs, test_cum, color=strokes[0], lw=1.55, ls="-", marker="o", ms=4.5, mfc=colors[0], mec="#222222", mew=0.55, label=f"Held-out Test {mlbl} (n = {n_test})", zorder=4)
    if train_cum is not None:
        ax_b1.plot(xs, train_cum, color=strokes[1], lw=1.35, ls="--", marker="s", ms=3.7, mfc=colors[1], mec="#2B3238", mew=0.5, label=f"Train {mlbl} (n = {n_train})", zorder=3)

    all_y = list(test_cum) + (list(train_cum) if train_cum else []) + ([mean_test] if mean_test is not None else [])
    span = max(all_y) - min(all_y) if len(all_y) > 1 else 1.0
    ax_b1.set(ylim=(min(all_y) - 0.22 * span, max(all_y) + 0.20 * span), xlim=(-0.55, len(blocks) - 0.45), ylabel=f"Cumulative {mlbl}\n({unit})" if unit else f"Cumulative {mlbl}")
    if train_cum is not None:
        ax_b1.text(0.0, train_cum[0] + 0.08 * span, f"Train {train_cum[0]:.2f}", fontsize=6.0, color=darken(colors[1], 0.72), ha="center", va="bottom")
        ax_b1.text(xs[-1], train_cum[-1] + 0.08 * span, f"Train {train_cum[-1]:.2f}", fontsize=6.0, color=darken(colors[1], 0.72), ha="right", va="bottom")
    ax_b1.text(0.0, test_cum[0] - 0.14 * span, f"Test {test_cum[0]:.2f}", fontsize=6.1, fontweight="bold", color=darken(colors[0], 0.85), ha="center", va="top")
    ax_b1.text(xs[-1], test_cum[-1] - 0.13 * span, f"Test {test_cum[-1]:.2f}{usfx}", fontsize=6.2, fontweight="bold", color=darken(colors[0], 0.85), ha="right", va="top")
    ax_b1.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor=RULE, framealpha=0.95, handlelength=2.2)
    ax_b1.set_xticks(xs, labels)
    ax_b1.set_xlabel("Last block in prefix")
    train_note = f" Training {mlbl} was {final_train:.2f}{usfx}." if final_train is not None else ""
    yield "cumulative_fitness", fig, f"Cumulative {mlbl}", f"{details} {final_s} on the test set.{train_note}"

    if not deltas:
        return
    fig, ax_b2 = plt.subplots(figsize=figsize(venue, column, 0.54), constrained_layout=True)
    ax_b2.set_xlim(-0.55, len(blocks) - 0.45)

    ax_b2.axvline(0.5, color="#C8CFD6", lw=0.75, ls="--", zorder=1)
    ax_b2.axhline(0.0, color="#333333", lw=0.65, zorder=2)
    max_loo, min_loo = (max(loo_vals), min(loo_vals)) if loo_vals else (0.0, 0.0)
    for bi, val in enumerate(loo_vals, start=1):
        pos = val > 0.0
        ax_b2.bar(bi, val, width=0.56, color=colors[4] if pos else colors[3], edgecolor="#222222", lw=0.55, hatch=None if pos else "///", zorder=3)
        dy = max(max_loo, 0.5) * 0.04 * (1.0 if val >= 0.0 else -1.0)
        ax_b2.text(bi, val + dy, f"{val:+.2f}", fontsize=6.0, fontweight="bold" if pos and math.isclose(val, max_loo, rel_tol=1e-9, abs_tol=1e-9) else "normal",
                   color=INK, ha="center", va="bottom" if val >= 0.0 else "top", zorder=5)

    y_hi = max(max_loo * 1.32, 0.5)
    dk = deltas[0]["kind"] if deltas else "delta"
    ax_b2.set(ylim=(min(0.0, min_loo * 1.28), y_hi), ylabel=f"LOO Test Δ{mlbl}\n({unit})" if unit else f"LOO Test Δ{mlbl}",
              xlabel=f"SLIM-GSGP block index (B0 = base tree; Δ1–Δ{n_delta} = {'multiplicative' if is_mul else 'additive'} {dk} delta blocks)")
    ax_b2.text(0.0, 0.45 * y_hi, "Base\n(fixed)", fontsize=5.9, style="italic", color=MUTED, ha="center", va="center")
    ax_b2.set_xticks(xs, labels)
    handles = [Patch(facecolor=colors[4], edgecolor="#222222", lw=0.55, label=f"Δ{mlbl} > 0: removal raises test {mlbl}")]
    if any(v <= 0.0 for v in loo_vals):
        handles.append(Patch(facecolor=colors[3], edgecolor="#222222", lw=0.55, hatch="///", label=f"Δ{mlbl} ≤ 0: removal lowers/keeps test {mlbl}"))
    ax_b2.legend(handles=handles, loc="upper right", frameon=True, facecolor="white", edgecolor=RULE, framealpha=0.95)

    yield "block_ablation", fig, "Leave-one-block-out ablation", (
        f"{details} Removing one delta block at a time gave positive test degradation for "
        f"{n_pos} of {n_delta} blocks. Range {lo_loo:+.2f} to {hi_loo:+.2f}{usfx}."
    )


# ---------------------------------------------------------------------------
# Figure 2: Genotype STN + Paired Per-Seed Metrics
# ---------------------------------------------------------------------------


def plot_genotype_stn(
    graph: dict[str, Any], meta: dict[str, Any], palette_key: str, venue: str, column: str,
) -> Iterator[Plot]:
    colors, metrics = palette(palette_key), graph["metrics"]
    per_run = metrics["per_run"]
    by_grp: dict[str, dict[int, dict[str, Any]]] = {}
    for run in per_run:
        group, seed = run["group"], int(run["seed"])
        runs = by_grp.setdefault(group, {})
        if seed in runs:
            raise ValueError(f"Duplicate STN run for group {group!r}, seed {seed}")
        if run.get("final_test_fitness") is None:
            raise ValueError(f"Missing STN test fitness for group {group!r}, seed {seed}")
        runs[seed] = run
    if len(by_grp) != 2:
        raise ValueError("The paired STN figure requires exactly two groups")
    g0, g1 = by_grp
    short0, short1 = short_group_label(g0), short_group_label(g1)
    seeds = sorted(set(by_grp[g0]).intersection(by_grp[g1]))
    if not seeds:
        raise ValueError("The STN groups have no shared seeds")

    def _arrs(grp: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        runs = [by_grp[grp][s] for s in seeds]
        defl = [100.0 * r["transitions"]["deflate"] / max(sum(r["transitions"].values()), 1) for r in runs]
        tst = [r["final_test_fitness"] for r in runs]
        return np.array(defl, float), np.array([r["final_size"] for r in runs], float), np.array(tst, float)

    defl0, sz0, tst0 = _arrs(g0)
    defl1, sz1, tst1 = _arrs(g1)
    med_s0, med_s1 = np.median(sz0), np.median(sz1)

    cfg = meta.get("config", {})
    max_depth = cfg.get("max_depth", None)
    display_ds, unit = str(meta.get("display_name") or meta.get("dataset") or "Dataset"), str(meta.get("unit", ""))
    train_base, test_base = meta.get("train_mean_train_rmse"), meta.get("train_mean_test_rmse")
    run_bits = [lbl for k, lbl in [("pop_size", f"pop = {cfg.get('pop_size')}"), ("n_iter", f"n_iter = {cfg.get('n_iter')}"),
                                   ("ms_upper", f"ms ∈ [0, {cfg.get('ms_upper', 0):g}]")] if k in cfg] + [f"max_depth = {max_depth}"]
    subtitle = f"{display_ds} ({meta.get('split', 'unknown')}, n_train = {meta.get('n_train', '?')}, n_test = {meta.get('n_test', '?')}) · n = {len(seeds)} paired seeds · {', '.join(run_bits)}"

    fig = plt.figure(figsize=figsize(venue, column, aspect=0.81))
    leg_items = [("o", 5.2, colors[0], 0.6, short0), ("o", 5.2, colors[3], 0.6, short1), ("o", 5.2, colors[2], 0.6, "Shared (both)"),
                 ("s", 5.0, "white", 0.8, "Start"), ("^", 5.5, "white", 0.8, "End"), ("*", 7.2, "white", 0.8, "Best model"), ("o", 4.2, "white", 0.8, "Other")]
    fig.legend(handles=[Line2D([0], [0], marker=m, ls="none", ms=ms, mfc=fc, mec="#1A1A1A", mew=ew, label=lb) for m, ms, fc, ew, lb in leg_items],
               loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=4 if column == "single" else 7, frameon=True, facecolor="#FAFBFC", edgecolor=RULE,
               columnspacing=1.0, handletextpad=0.35, borderpad=0.42, fontsize=6.1)

    ax_a = fig.add_axes([0.1, 0.1, 0.87, 0.76])
    mode_lbl = str(graph.get("mode", "Genotype"))

    nodes, edges = graph["nodes"], graph["edges"]
    coords, node_col = {}, {}
    for nd in nodes:
        grps = nd.get("groups", [])
        off, col = (0.0, colors[2]) if (len(grps) > 1 or nd.get("is_shared")) else ((0.24, colors[3]) if grps and grps[0] == g1 else (-0.24, colors[0]))
        coords[nd["id"]], node_col[nd["id"]] = (float(nd["mean_size"]) + off, float(nd["best_train_fitness"])), col

    segs = [[coords[e["source"]], coords[e["target"]]] for e in edges if e["source"] in coords and e["target"] in coords]
    if segs:
        ax_a.add_collection(LineCollection(segs, colors="#8D97A1", linewidths=0.35, alpha=0.14, zorder=1))
    for pred, mk, sfn, alpha, lw, z in [
        (lambda n: not (n["is_start"] or n["is_end"] or n["is_best"]), "o", lambda n: 10.0 + 9.0 * math.sqrt(max(n["visits"], 1)), 0.72, 0.35, 2),
        (lambda n: n["is_start"] and not n["is_best"], "s", lambda _: 44.0, 0.96, 0.75, 4),
        (lambda n: n["is_end"] and not n["is_best"], "^", lambda _: 56.0, 0.96, 0.75, 5),
        (lambda n: n["is_best"], "*", lambda _: 185.0, 1.0, 0.85, 6),
    ]:
        sub = [n for n in nodes if pred(n)]
        if sub:
            ax_a.scatter([coords[n["id"]][0] for n in sub], [coords[n["id"]][1] for n in sub], s=[sfn(n) for n in sub],
                         c=[node_col[n["id"]] for n in sub], marker=mk, alpha=alpha, edgecolors="#1D2228", linewidths=lw, zorder=z)

    all_x, all_y = [c[0] for c in coords.values()], [c[1] for c in coords.values()]
    x_max, (y_min, y_max) = (max(all_x) if all_x else 10.0), ((min(all_y), max(all_y)) if all_y else (0.0, 10.0))
    if train_base is not None:
        y_max = max(y_max, train_base)
    y_pad, step_x = (y_max - y_min) * 0.11, (10 if x_max >= 25 else 5)
    ax_a.set(xlim=(-1.8, x_max + max(3.5, x_max * 0.05)),
             ylim=(y_max + y_pad, max(0.0, y_min - y_pad * 1.15)) if graph.get("minimization", True) else (y_min - y_pad, y_max + y_pad),
             xlabel="Model size (blocks; groups shifted ±0.24)", ylabel=f"Train RMSE ({unit}, ↑ better)" if unit else "Train RMSE (↑ better)")
    ax_a.set_xticks([1] + list(range(step_x, int(math.ceil(x_max / step_x) * step_x) + 1, step_x)))

    if train_base is not None:
        ax_a.axhline(train_base, color="#666C73", lw=1.0, ls="--", zorder=1.5)
        ax_a.text(x_max + 2.0, train_base - (y_max - y_min) * 0.018, f"Predicting the training mean: {train_base:.2f}", fontsize=6.0, style="italic", color=MUTED, ha="right", va="bottom")

    best_nodes = [n for n in nodes if n["is_best"]]
    if best_nodes:
        bn = best_nodes[0]
        bx, by = coords[bn["id"]]
        bgrp, btest = (short_group_label(bn["groups"][0]) if bn.get("groups") else short1), bn.get("best_test_fitness")
        b_det = f"{round(bn['mean_size'])} blocks · Train {bn['best_train_fitness']:.2f}" + (f" · Test {btest:.2f}" if btest is not None else "")
        tx = max(12.0, bx - x_max * 0.32) if bx > x_max * 0.4 else bx + x_max * 0.25
        ty = by - (y_max - y_min) * (0.055 if graph.get("minimization", True) else -0.055)
        ax_a.annotate(math_safe(f"Best model ★ ({bgrp})\n{b_det}"), xy=(bx, by), xytext=(tx, ty), fontsize=5.9, fontweight="bold", color=INK,
                      ha="center", va="center", bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor=node_col[bn["id"]], lw=0.9),
                      arrowprops=dict(arrowstyle="->", color="#222222", lw=0.85, shrinkA=2, shrinkB=6), zorder=7)

    b_y = train_base if train_base is not None else (y_min + (y_max - y_min) * 0.65)
    for grp, slbl, arr, col, q_pick, tx, ty in [
        (g0, short0, sz0, colors[0], 0.50, max(18.0, min(x_max * 0.39, med_s0 + x_max * 0.22)), b_y - (y_max - y_min) * 0.14),
        (g1, short1, sz1, colors[3], 0.72, min(x_max * 0.80, max(x_max * 0.60, med_s1 + x_max * 0.11)), b_y - (y_max - y_min) * 0.20),
    ]:
        pts = [coords[n["id"]] for n in nodes if n["is_end"] and grp in n.get("groups", [])]
        if pts:
            target = min(pts, key=lambda pt: abs(pt[0] - float(np.quantile(arr, q_pick))))
            ax_a.annotate(f"{slbl} ends\n{int(np.min(arr))}–{int(np.max(arr))} blocks (med {np.median(arr):.0f})", xy=target, xytext=(tx, ty),
                          fontsize=5.8, fontweight="bold", color=darken(col, 0.78), ha="center", va="center",
                          bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=col, lw=0.85),
                          arrowprops=dict(arrowstyle="->", color=col, lw=0.8, connectionstyle="arc3,rad=0.14", shrinkA=2, shrinkB=5), zorder=7)

    n_imp = sum(1 for e in edges if e.get("dominant_direction") == "Improving")
    n_wors = sum(1 for e in edges if e.get("dominant_direction") == "Worsening")
    n_sh_start = sum(1 for n in nodes if n["is_start"] and n["is_shared"])
    note = math_safe(f"Elitism {'on' if cfg.get('elitism', True) else 'off'}: {n_imp:,} of {metrics['n_edges']:,} edges improve ({n_wors:,} worsen)\n"
                     f"{n_sh_start} shared starts at size 1 · larger circles indicate more visits")
    ax_a.text(0.975, 0.035, note, transform=ax_a.transAxes, fontsize=5.45, color=MUTED, ha="right", va="bottom",
              bbox=dict(boxstyle="round,pad=0.34", facecolor="#FAFBFC", edgecolor=RULE, lw=0.6), zorder=7)

    yield "genotype_stn", fig, f"{mode_lbl} search trajectory network", (
        f"{subtitle}. {metrics['n_nodes']:,} nodes, {metrics['n_edges']:,} directed edges, "
        f"{metrics['n_shared']:,} shared nodes and {n_sh_start} shared starts. Color denotes group and shape denotes role."
    )
    offsets = np.random.default_rng(42).uniform(-0.11, 0.11, size=len(seeds))
    for stem, ptitle, ylabel, v0, v1, base in [
        ("paired_deflate_share", "Deflate transitions (%)", "Share (%)", defl0, defl1, None),
        ("paired_model_size", "Final model size (blocks)", "Blocks", sz0, sz1, None),
        ("paired_test_rmse", "Test RMSE", unit or "RMSE", tst0, tst1, test_base),
    ]:
        stat, pval = paired_wilcoxon(v0, v1)
        fig, ax = plt.subplots(figsize=figsize(venue, column, 0.62), constrained_layout=True)
        ax.set_title(ptitle, fontsize=6.9, fontweight="bold", loc="left", pad=3.5)
        ax.set_ylabel(ylabel, fontsize=6.4)
        bp = ax.boxplot([v0, v1], positions=[0, 1], widths=0.42, patch_artist=True, showfliers=False,
                        medianprops=dict(color="#111111", lw=1.6), whiskerprops=dict(color="#444444", lw=0.7), capprops=dict(color="#444444", lw=0.7), zorder=2)
        bp["boxes"][0].set(facecolor=tint(colors[0], 0.30), edgecolor="#7A8691", lw=0.7)
        bp["boxes"][1].set(facecolor=tint(colors[3], 0.30), edgecolor="#9E827C", lw=0.7, hatch="///")
        ax.plot([offsets, 1 + offsets], [v0, v1], color=MUTED, lw=0.65, alpha=0.55, zorder=3)
        for px, vals, col, marker in [(0, v0, colors[0], "o"), (1, v1, colors[3], "s")]:
            ax.scatter(px + offsets, vals, s=22, marker=marker, facecolor=col, edgecolor=INK, linewidths=0.55, zorder=4)

        all_v = np.concatenate([v0, v1])
        lo_v, hi_v = float(np.min(all_v)), max(float(np.max(all_v)), base if base is not None else -math.inf)
        span = max(hi_v - lo_v, 1.0)
        ax.set(ylim=(max(0.0, lo_v - 0.18 * span) if stem != "paired_test_rmse" else lo_v - 0.18 * span, hi_v + 0.36 * span), xlim=(-0.48, 1.48))
        if base is not None:
            ax.axhline(base, color="#666C73", lw=0.95, ls="--", zorder=1.5)
            ax.text(-0.42, base - 0.04 * span, f"Predicting the training mean: {base:.2f}", fontsize=5.6, style="italic", color=MUTED, ha="left", va="top")
        ax.text(0.97, 0.95, f"p = {fmt_p(pval)}", transform=ax.transAxes, fontsize=5.8, color=MUTED, ha="right", va="top",
                bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=RULE, lw=0.55, alpha=0.95), zorder=6)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([f"{short0}\n(n = {len(v0)})", f"{short1}\n(n = {len(v1)})"], fontsize=6.1)
        yield stem, fig, ptitle, (
            f"{subtitle}. Lines connect runs with the same seed. Boxes show the median and interquartile range. "
            f"Medians for {short0} and {short1} were {np.median(v0):.2f} and {np.median(v1):.2f}. "
            f"Two-sided paired Wilcoxon signed-rank test with split zero ranks (W = {stat:g}, p = {fmt_p(pval)})."
        )


# ---------------------------------------------------------------------------
# Figure 3: Convergence Over Generations
# ---------------------------------------------------------------------------


def load_convergence_csv(path: Path) -> dict[str, dict[int, list[tuple[int, float, float | None, float]]]]:
    data: dict[str, dict[int, list[tuple[int, float, float | None, float]]]] = {}
    labels: dict[tuple[str, int], str] = {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            key = row["group"], int(row["seed"])
            label = row.get("run_label", "")
            if labels.setdefault(key, label) != label:
                raise ValueError(f"Multiple run labels for group and seed {key}")
            raw_ts = row.get("test_fitness", "").strip()
            data.setdefault(key[0], {}).setdefault(key[1], []).append(
                (int(row["generation"]), float(row["train_fitness"]), float(raw_ts) if raw_ts else None, float(row["size"]))
            )
    if not data:
        raise ValueError(f"No convergence rows in {path}")
    for group, smap in data.items():
        for seed, rows in smap.items():
            rows.sort(key=lambda t: t[0])
            if any(a[0] == b[0] for a, b in zip(rows, rows[1:])):
                raise ValueError(f"Duplicate generation for group {group!r}, seed {seed}")
    return data


def plot_convergence(
    conv_path: Path, meta: dict[str, Any], palette_key: str, venue: str, column: str,
) -> Iterator[Plot]:
    colors, strokes = palette(palette_key), line_colors(palette_key)
    data = load_convergence_csv(conv_path)
    coverage = {t[2] is not None for grp in data.values() for rows in grp.values() for t in rows}
    if len(coverage) > 1:
        raise ValueError("Incomplete test fitness. Supply test scores for every row or plot training scores only.")
    has_test = True in coverage
    fit_label = "Held-out Test RMSE" if has_test else "Train RMSE"

    series, max_gen = [], 0
    for gi, (grp, smap) in enumerate(data.items()):
        gens = sorted({t[0] for rows in smap.values() for t in rows})
        max_gen = max(max_gen, max(gens) if gens else 0)
        g_idx = {g: i for i, g in enumerate(gens)}
        fit_mat, sz_mat = np.full((len(smap), len(gens)), np.nan), np.full((len(smap), len(gens)), np.nan)
        for si, (_, rows) in enumerate(sorted(smap.items())):
            for g, tr, ts, sz in rows:
                fit_mat[si, g_idx[g]], sz_mat[si, g_idx[g]] = (ts if has_test else tr), sz
        ci = [0, 3, 4, 1][gi % 4]
        series.append({"group": grp, "short": short_group_label(grp), "n_seeds": len(smap), "gens": np.asarray(gens, float),
                       "fit": fit_mat, "size": sz_mat, "fill": colors[ci], "stroke": darken(colors[ci], 0.82) if ci == 3 else strokes[ci], "ls": ["-", "--", "-.", ":"][gi % 4]})

    display_ds, unit = str(meta.get("display_name") or meta.get("dataset") or "Dataset"), str(meta.get("unit", ""))
    baseline = meta.get("train_mean_test_rmse") if has_test else meta.get("train_mean_train_rmse")
    step_g = 25 if max_gen <= 150 else (50 if max_gen <= 300 else max(1, max_gen // 5))
    xticks = list(range(0, max_gen + 1, step_g))
    if not xticks or xticks[-1] != max_gen:
        xticks.append(max_gen)

    for stem, head, key, ylabel, ref, fmt in [
        ("fitness_by_generation", fit_label, "fit", f"{fit_label} ({unit})" if unit else fit_label, baseline, "{:.2f}"),
        ("size_by_generation", "Model size", "size", "Model size (blocks)", None, "{:.0f} blocks"),
    ]:
        fig, ax = plt.subplots(figsize=figsize(venue, column, 0.62), constrained_layout=True)
        all_v, ends = [], []
        for s in series:
            gens, mat = s["gens"], s[key]
            for row in mat:
                ax.plot(gens, row, color=s["fill"], lw=0.6, alpha=0.18, zorder=1.5)
            q25, med, q75 = np.nanpercentile(mat, 25, axis=0), np.nanmedian(mat, axis=0), np.nanpercentile(mat, 75, axis=0)
            ax.fill_between(gens, q25, q75, color=s["fill"], alpha=0.22, lw=0.0, zorder=2.5)
            ax.plot(gens, med, color=s["stroke"], lw=1.7, ls=s["ls"], zorder=4)
            all_v.extend([float(np.nanmin(mat)), float(np.nanmax(mat))])
            ends.append((float(med[-1]), f"{s['short']}\nMedian {fmt.format(med[-1])}", s["stroke"]))
        if ref is not None:
            all_v.append(ref)
            ax.plot([0.0, float(max_gen)], [ref, ref], color="#666C73", lw=0.95, ls=":", zorder=2)

        lo_y, hi_y = min(all_v), max(all_v)
        span = max(hi_y - lo_y, 1.0)
        ax.set(ylim=(max(0.0, lo_y - 0.08 * span), hi_y + 0.12 * span), xlim=(0.0, max_gen * 1.32 if max_gen > 0 else 1.0), xlabel="Generation", ylabel=ylabel)
        ax.set_xticks(xticks)
        ax.spines["bottom"].set_bounds(0.0, float(max_gen))
        if ref is not None:
            ax.text(max_gen * 0.99, ref + 0.025 * span, f"Predicting the training mean: {ref:.2f}", fontsize=5.8, style="italic", color=MUTED, ha="right", va="bottom")
        for (_, lbl, col), ny in zip(ends, _nudge_positions([e[0] for e in ends], 0.16 * span, lo_y, hi_y + 0.06 * span)):
            ax.text(max_gen + max_gen * 0.03, ny, lbl, fontsize=5.8, fontweight="bold", color=col, ha="left", va="center")

        summaries = []
        for s in series:
            lower, median, upper = np.nanpercentile(s[key][:, -1], [25, 50, 75])
            summaries.append(f"{s['short']} (n = {s['n_seeds']}) {median:.2f} (IQR {lower:.2f}–{upper:.2f})")
        yield stem, fig, f"{head} by generation", (
            f"{display_ds}. Thin lines show individual seeds, thick lines show medians and bands show interquartile ranges. "
            f"Final medians and interquartile ranges by group at generation {max_gen}. " + ", ".join(summaries) + "."
        )


# ---------------------------------------------------------------------------
# Caption generation and CLI
# ---------------------------------------------------------------------------


def write_captions_md(out_path: Path, records: list[dict[str, Any]]) -> None:
    lines = ["# Experiment figures", ""]
    for rec in records:
        files = " · ".join(f"[{p.suffix[1:].upper()}]({p.name})" for p in rec["files"])
        lines.extend([f"## {rec['heading']}", "", rec["caption"], "", files, ""])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render publication-ready figures and captions for a SLIM-GSGP experiment bundle.")
    p.add_argument("experiment_dir", type=Path, help="Path to the experiment directory.")
    p.add_argument("--palette", choices=sorted(PALETTES), default="A", help="Color palette key (default: A).")
    p.add_argument("--venue", choices=sorted(VENUE_WIDTH_MM), default="a4", help="Target publication venue (default: a4).")
    p.add_argument("--column", choices=["double", "single"], default="double", help="Column width layout (default: double).")
    p.add_argument("--formats", nargs="+", default=["pdf", "png"], help="Output formats (default: pdf png).")
    p.add_argument("--dpi", type=int, default=600, help="Raster export DPI (default: 600).")
    p.add_argument("--manuscript-dir", type=Path, help="Copy figures and captions to this directory.")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    exp_dir = args.experiment_dir.resolve()
    if not exp_dir.is_dir():
        raise SystemExit(f"Experiment directory not found: {exp_dir}")

    apply_style(args.palette)
    bundle = load_experiment_bundle(exp_dir)
    plots_dir = exp_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    def save(plots: Iterator[Plot]) -> None:
        for stem, fig, heading, caption in plots:
            try:
                files = save_figure(fig, plots_dir / stem, args.formats, args.dpi)
            finally:
                plt.close(fig)
            records.append({"heading": heading, "caption": caption, "files": files})

    if bundle["explain_test_path"] is not None:
        test_exp = json.loads(bundle["explain_test_path"].read_text(encoding="utf-8"))
        train_exp = json.loads(bundle["explain_train_path"].read_text(encoding="utf-8")) if bundle["explain_train_path"] else None
        save(plot_explainability(test_exp, train_exp, bundle["explain_meta"], args.palette, args.venue, args.column))

    if bundle["stn_path"] is not None:
        graph = json.loads(bundle["stn_path"].read_text(encoding="utf-8"))
        runs = graph["metrics"]["per_run"]
        if len({run["group"] for run in runs}) != 2:
            print("Skipped paired STN figure. It requires exactly two groups.")
        else:
            save(plot_genotype_stn(graph, bundle["stn_meta"], args.palette, args.venue, args.column))

    if bundle["conv_path"] is not None:
        save(plot_convergence(bundle["conv_path"], bundle["conv_meta"], args.palette, args.venue, args.column))

    if not records:
        raise SystemExit(f"No plottable artifacts found under {exp_dir}")

    captions_path = plots_dir / "captions.md"
    write_captions_md(captions_path, records)
    if args.manuscript_dir and args.manuscript_dir.resolve() != plots_dir.resolve():
        args.manuscript_dir.mkdir(parents=True, exist_ok=True)
        for rec in records:
            for path in rec["files"]:
                shutil.copyfile(path, args.manuscript_dir / path.name)
        shutil.copyfile(captions_path, args.manuscript_dir / captions_path.name)

    # Atomically update manifest.json artifacts.plots so the bundle stays self-describing.
    manifest_path = exp_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        plot_rels = sorted({
            p.resolve().relative_to(exp_dir).as_posix()
            for rec in records
            for p in rec["files"]
            if exp_dir in p.resolve().parents
        } | {captions_path.resolve().relative_to(exp_dir).as_posix()})
        manifest.setdefault("artifacts", {})["plots"] = plot_rels
        fd, tmp_name = tempfile.mkstemp(dir=str(exp_dir), prefix=".manifest-", suffix=".tmp")
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                json.dump(manifest, fh, indent=2, ensure_ascii=False)
                fh.write("\n")
            os.replace(tmp_path, manifest_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    print(f"Wrote {len(records)} figure(s) and {captions_path}")
    for rec in records:
        print(f"  - {rec['heading']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
