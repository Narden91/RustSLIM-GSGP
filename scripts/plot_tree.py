"""Plot a reconstructed SLIM model from a campaign run as a standalone SVG."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from html import escape
from pathlib import Path

COLORS = {
    "Model": "#286497",
    "Block": "#c44038",
    "Mutation": "#a85a08",
    "Step": "#edf1f6",
    "Operator": "#14784d",
    "Variable": "#78429b",
    "Constant": "#087976",
}
VERSIONS = {
    prefix + suffix: "SLIM" + sign + suffix.upper()
    for prefix, sign in (("Plus", "+"), ("Mul", "*"))
    for suffix in ("Sig1", "Sig2", "Abs")
}


@dataclass
class Node:
    kind: str
    label: str
    children: list[Node] = field(default_factory=list)
    x: float = 0
    y: int = 0


def number(kind, value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"invalid {kind.lower()} value")
    return Node(kind, str(value))


def expression(tokens):
    # Reverse prefix order puts the left operand on top of the stack.
    stack = []
    for token in reversed(tokens):
        ((kind, value),) = token.items()
        if kind == "Terminal" and type(value) is int and value >= 0:
            stack.append(Node("Variable", f"x{value}"))
        elif kind == "Constant":
            stack.append(number("Constant", value))
        elif kind == "Binary" and value in ("Add", "Subtract", "Multiply", "Divide"):
            if len(stack) < 2:
                raise ValueError(f"missing operand for {value}")
            stack.append(Node("Operator", value.lower(), [stack.pop(), stack.pop()]))
        else:
            raise ValueError(f"invalid expression token {kind}")
    if len(stack) != 1:
        raise ValueError("expected one complete expression per tree")
    return stack[0]


def model_tree(model):
    if not model.get("blocks"):
        raise ValueError("expected a SLIM model with reconstructed blocks")
    version = VERSIONS[model["version"]]
    root = Node("Model", version)
    for i, block in enumerate(model["blocks"]):
        ((kind, data),) = block.items()
        if i == 0 and kind == "Base":
            child = expression(data)
        else:
            two = version.endswith("SIG2")
            expected = "TwoTreeDelta" if two else "OneTreeDelta"
            if (
                i == 0
                or kind != expected
                or data["operator"] != ("Sum" if "+" in version else "Mul")
            ):
                raise ValueError(f"inconsistent block {i + 1} for {version}")
            if not two and data["sigmoid"] is not version.endswith("SIG1"):
                raise ValueError(f"inconsistent normalization in block {i + 1}")
            trees = ("tree1", "tree2") if two else ("tree",)
            operands = [expression(data[key]) for key in trees]
            operands.append(number("Step", data["ms"]))
            child = Node("Mutation", f"Δ {version[5:]}", operands)
        root.children.append(Node("Block", f"Block {i + 1}", [child]))
    if len(root.children) != model["size"]:
        raise ValueError("block count differs from model size")
    return root


def layout(root):
    # Give each leaf its own column, then center parents over their children.
    nodes = []
    pending = [(root, 0)]
    column = 0
    while pending:
        node, depth = pending.pop()
        nodes.append(node)
        node.y = 142 + depth * 100
        if not node.children:
            node.x = column
            column += 92
        elif node.kind == "Block":
            column += 24
        pending.extend((child, depth + 1) for child in reversed(node.children))
    for node in reversed(nodes):
        if node.children:
            node.x = (node.children[0].x + node.children[-1].x) / 2
    width = max(840, column + 40)
    for node in nodes:
        node.x += (width - column) / 2 + 34
    root.x = width / 2
    return nodes, width, max(node.y for node in nodes) + 92


def draw_node(node):
    x, y = node.x, node.y
    color = COLORS[node.kind]
    label = node.label
    if node.kind in ("Step", "Constant"):
        label = f"{float(label):.4g}"
    if node.kind in ("Model", "Block", "Mutation"):
        w = 132 if node.kind == "Model" else 86
        shape = f'<rect x="{-w / 2}" y="-22" width="{w}" height="44" rx="8"/>'
    else:
        shape = '<circle r="38"/>'
    ink = "#1c3550" if node.kind == "Step" else "white"
    size = min(14, 104 / len(label))
    return (
        f'<g transform="translate({x} {y})" fill="{color}" stroke="#243b5330">'
        f"<title>{node.kind} · {escape(node.label)}</title>{shape}"
        f'<text fill="{ink}" stroke="none" y="4" font-size="{size}">{escape(label)}</text></g>'
    )


def render(model):
    root = model_tree(model)
    nodes, width, height = layout(root)
    center = width / 2
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Segoe UI, sans-serif" '
        'font-weight="600" text-anchor="middle" fill="#243b53">',
        f"<title>{root.label} tree structure</title>",
        '<defs><marker id="arrow" markerWidth="7" markerHeight="7" refX="6" refY="3" '
        'orient="auto"><path d="M0 0L6 3L0 6Z" fill="#566e86"/></marker></defs>',
        '<rect width="100%" height="100%" fill="#f8fafc"/>',
        f'<text x="{center}" y="36" font-size="24">SLIM Tree Structure</text>',
    ]
    for i, (kind, color) in enumerate(COLORS.items()):
        x = center + (i - 3) * 112
        parts.append(
            f'<circle cx="{x - 38}" cy="73" r="7" fill="{color}" stroke="#788ca4"/>'
        )
        parts.append(f'<text x="{x + 6}" y="78" font-size="14">{kind}</text>')
    for parent in nodes:
        for child in parent.children:
            start = parent.y + (38 if parent.kind == "Operator" else 22)
            end = child.y - (25 if child.kind in ("Block", "Mutation") else 41)
            mid = (start + end) / 2
            parts.append(
                f'<path d="M{parent.x} {start} C{parent.x} {mid} {child.x} {mid} {child.x} {end}" '
                'stroke="#566e86" stroke-width="1.5" fill="none" marker-end="url(#arrow)"/>'
            )
    parts.extend(map(draw_node, nodes))
    parts.append(
        f'<text x="{center}" y="{height - 18}" font-size="15">'
        f"Blocks: {len(root.children)} · Model nodes: {int(model['nodes_count'])}</text></svg>"
    )
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="run directory, result.json or model.json"
    )
    parser.add_argument(
        "-o", "--output", type=Path, help="SVG path (default: tree.svg beside model)"
    )
    args = parser.parse_args()
    source = args.source
    if source.is_dir():
        source /= "model.json"
    try:
        if source.name == "result.json":
            result = json.loads(source.read_text(encoding="utf-8"))
            if not result["model_summary"].get("model_path"):
                raise ValueError(
                    "no model saved; rerun with algorithm.reconstruct and output.save_model enabled"
                )
            source = source.with_name(result["model_summary"]["model_path"])
        if not source.is_file():
            raise ValueError(
                f"missing {source}; check the run path and enable algorithm.reconstruct and output.save_model"
            )
        output = args.output or source.with_name("tree.svg")
        if output.suffix.lower() != ".svg" or output.resolve() == source.resolve():
            raise ValueError("choose a separate .svg output file")
        svg = render(json.loads(source.read_text(encoding="utf-8")))
        output.write_text(svg, encoding="utf-8")
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        OverflowError,
    ) as error:
        parser.error(f"{source}: {error}")
    print(output)


if __name__ == "__main__":
    main()
