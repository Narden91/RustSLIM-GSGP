"""Rebuild paired Heating statistics and Concrete block summaries without plotting dependencies."""

import csv
from itertools import product
import json
from math import isclose
from statistics import median

from performance_tables import write


def signed_rank(differences):
    # Exclude zero differences. Double the midranks to enumerate signs exactly with integers.
    values = [d for d in differences if d]
    if not values:
        return 0, 1
    z = list(map(abs, values))
    ranks = [1 + sum(w < v for w in z) + sum(w <= v for w in z) for v in z]
    observed = abs(sum(r if d > 0 else -r for r, d in zip(ranks, values)))
    extreme = sum(
        abs(sum(r * s for r, s in zip(ranks, signs))) >= observed
        for signs in product([-1, 1], repeat=len(values))
    )
    return (sum(ranks) - observed) / 4, extreme / 2 ** len(values)


def chart(path, title, labels, pairs, legends):
    """Plot each pair on a common linear scale with its values printed at right."""
    height = 115 + len(pairs) * 26
    values = [v for pair in pairs for v in pair]
    lo, hi = min(values), max(values)

    def x(v):
        return 114 + (v - lo) * 380 / (hi - lo or 1)

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="720" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Segoe UI, sans-serif" fill="#192d41" font-size="13">',
        f'<text x="20" y="28" font-size="18" font-weight="bold">{title}</text>',
    ]
    colors = ("#00796c", "#b54708")
    for j, name in enumerate(legends):
        svg.append(f'<text x="{558 + 83 * j}" y="57" fill="{colors[j]}">{name}</text>')
    for i, (label, pair) in enumerate(zip(labels, pairs)):
        y = 81 + 26 * i
        svg.append(
            f'<text x="20" y="{y + 4}">{label}</text>'
            f'<path d="M{x(pair[0])} {y} H{x(pair[1])}" stroke="#98aaba" stroke-width="2"/>'
        )
        for j, v in enumerate(pair):
            svg.append(
                f'<circle cx="{x(v)}" cy="{y}" r="{5 - j * 2}" fill="{colors[j]}"/>'
                f'<text x="{558 + 83 * j}" y="{y + 4}" fill="{colors[j]}">{v:.4f}</text>'
            )
    for v in (lo, hi):
        svg.append(f'<text x="{x(v)}" y="{height - 14}" text-anchor="middle">{v:.3g}</text>')
    path.write_text("\n".join(svg + ["</g></svg>"]), encoding="utf8")


def network(graph, path):
    # Each non-start node in the accepted graph has exactly one predecessor.
    parent = {e["target"]: e["source"] for e in graph["edges"]}
    if len(parent) != len(graph["edges"]):
        raise ValueError("unexpected merge in the Heating graph")
    paths = []
    for node in graph["nodes"]:
        if node["is_end"]:
            chain = [node["id"]]
            while chain[-1] in parent:
                chain.append(parent[chain[-1]])
            paths.append((chain[-1], node["groups"][0], chain[::-1]))
    paths.sort()
    if len(paths) != 30 or len({n for _, _, chain in paths for n in chain}) != 1943:
        raise ValueError("incomplete Heating trajectories")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="756">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Segoe UI, sans-serif" font-size="15" fill="#192d41">',
        '<text x="28" y="30" font-size="20">Heating · 30 paths from 11 shared starts</text>',
        '<text x="28" y="57">Each dot marks a new best genotype. Horizontal distance counts improvements.</text>',
        '<text x="830" y="30" fill="#00796c">Inflation 0.2</text>',
        '<text x="990" y="30" fill="#b54708">Inflation 0.7</text>',
    ]
    dx = 1040 / max(len(chain) for _, _, chain in paths)
    for i, (start, group, chain) in enumerate(paths):
        y = 90 + 22 * i
        siblings = [90 + 22 * j for j, p in enumerate(paths) if p[0] == start]
        center = (min(siblings) + max(siblings)) / 2
        color = "#00796c" if "0.2" in group else "#b54708"
        if y == min(siblings):
            svg.append(f'<circle cx="40" cy="{center}" r="4" fill="#192d41"/>')
        svg.append(
            f'<path d="M40 {center} L90 {y} H{90 + dx * (len(chain) - 2)}" stroke="{color}" fill="none"/>'
        )
        for j, node in enumerate(chain[1:]):
            svg.append(
                f'<circle cx="{90 + j * dx}" cy="{y}" r="2.6" fill="{color}"><title>{node}</title></circle>'
            )
    path.write_text("\n".join(svg + ["</g></svg>"]), encoding="utf8")


def summarize(study, out, cfg):
    out.mkdir()
    with (study / "metrics/heating_summary.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    keyed = {(r["group"], int(r["seed"])): r for r in rows}
    groups = ["SLIM+SIG2 (p_inflate=0.2)", "SLIM+SIG2 (p_inflate=0.7)"]
    seeds = cfg["heating_seeds"]
    if len(rows) != len(keyed) or set(keyed) != set(product(groups, seeds)):
        raise ValueError("unpaired or duplicate Heating seeds")
    results = []
    for field, title in [
        ("test_fitness", "Test RMSE"),
        ("final_size", "Blocks"),
        ("deflate_share", "Deflate share"),
    ]:
        pairs = [[float(keyed[g, s][field]) for g in groups] for s in seeds]
        delta = [y - x for x, y in pairs]
        w, p = signed_rank(delta)
        a, b = zip(*pairs)
        results.append(
            dict(
                metric=field,
                median_02=median(a),
                median_07=median(b),
                median_delta=median(delta),
                W=w,
                two_sided_p=p,
                bonferroni=min(1, p * 3),
            )
        )
        chart(
            out / f"{field}.svg",
            f"Heating · {title} by search seed",
            [f"Seed {s}" for s in seeds],
            pairs,
            ["p = 0.2", "p = 0.7"],
        )
    write(out, "paired.csv", results)
    graph = json.loads((study / "stn/heating_genotype_stn.json").read_bytes())
    ids = {n["id"] for n in graph["nodes"]}
    shared = [n for n in graph["nodes"] if n["is_shared"]]
    if (len(ids), len(graph["edges"]), len(shared)) != (1943, 1932, 11) or not (
        all(n["is_start"] for n in shared)
        and all(
            e["source"] in ids
            and e["target"] in ids
            and e["dominant_direction"] == "Improving"
            and e["mean_fitness_delta"] < 0
            for e in graph["edges"]
        )
    ):
        raise ValueError("unexpected Heating graph")
    (out / "network.json").write_text(json.dumps(graph["metrics"], indent=2))
    network(graph, out / "network.svg")
    blocks = []
    for split in ("train", "test"):
        report = json.loads((study / f"models/concrete_slim_explain_{split}.json").read_bytes())
        for i, block in enumerate(report["blocks"]):
            c = block["contribution"]
            if i and not isclose(
                c["loo_fitness"] - report["full_fitness"],
                c["loo_fitness_degradation"],
                abs_tol=1e-12,
            ):
                raise ValueError("inconsistent block removal score")
            blocks.append(dict(split=split, block=i, nodes=block["nodes"], **c))
        if not isclose(blocks[-1]["cumulative_fitness"], report["full_fitness"]):
            raise ValueError("final block score differs from model score")
    write(out, "blocks.csv", blocks)
    train, test = blocks[:11], blocks[11:]
    chart(
        out / "concrete.svg",
        "Concrete · cumulative RMSE (MPa)",
        [f"Block {b['block']}" for b in train],
        [(a["cumulative_fitness"], b["cumulative_fitness"]) for a, b in zip(train, test)],
        ["Train", "Test"],
    )
