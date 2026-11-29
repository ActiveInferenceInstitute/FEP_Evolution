#!/usr/bin/env python3
"""Generate a small report and visualization summarizing the Lean project.

Produces:
- output/data/lean_build_summary.json is read and included in the report
- output/data/lean_visualization_mapping_resolved.json is read (if present)
- counts of `theorem` and `def` per file in `lean/src/`
- a bar chart `output/figures/lean_proof_summary.png` with theorem counts
"""

import json
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


# Helper: search multiple candidate locations for JSON outputs (root and lean/)
def read_json_candidates(names: list[Path]) -> dict[str, Any] | None:
    for p in names:
        if p.exists():
            try:
                return json.loads(p.read_text())
            except (OSError, ValueError):
                continue
    return None


def extract_docstring_before(def_pos: int, text: str) -> str | None:
    """Try to extract a doc/comment block immediately preceding a def/theorem.

    Strategy:
    - Prefer a block comment '/- ... -/' that ends before def_pos.
    - Fallback to contiguous single-line comments '--' immediately above.
    """
    # Try block comment ending before def_pos: look for '-/' then find matching '/-'
    block_end = text.rfind("-/", 0, def_pos)
    if block_end != -1:
        block_start = text.rfind("/-", 0, block_end)
        if block_start != -1 and block_start < block_end:
            inner = text[block_start + 2 : block_end]
            return re.sub(r"\s+", " ", inner.strip())

    # Fallback: gather contiguous '--' lines immediately above
    lines = text[:def_pos].splitlines()
    doc_lines: list[str] = []
    # iterate backwards from last line
    for ln in reversed(lines[-20:]):
        if ln.strip().startswith("--"):
            doc_lines.append(ln.strip().lstrip("-").strip())
        elif ln.strip() == "":
            # stop at blank line
            break
        else:
            # non-comment line -> stop
            break
    if doc_lines:
        return " ".join(reversed(doc_lines))
    return None


ROOT = Path(__file__).resolve().parents[1]
LEAN_SRC = ROOT / "lean" / "src"
OUT_DATA = ROOT / "output" / "data"
OUT_FIG = ROOT / "output" / "figures"
LEAN_OUT_DATA = ROOT / "lean" / "output" / "data"
LEAN_OUT_FIG = ROOT / "lean" / "output" / "figures"
OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_FIG.mkdir(parents=True, exist_ok=True)
LEAN_OUT_DATA.mkdir(parents=True, exist_ok=True)
LEAN_OUT_FIG.mkdir(parents=True, exist_ok=True)


def read_json(path: Path):
    if path.exists():
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            return None
    return None


def count_symbols(file_path: Path):
    text = file_path.read_text()
    n_theorems = len(re.findall(r"^theorem\b", text, flags=re.MULTILINE))
    n_defs = len(re.findall(r"^def\b", text, flags=re.MULTILINE))
    return n_theorems, n_defs


def extract_symbols_with_docs(file_path: Path) -> list[dict[str, Any]]:
    text = file_path.read_text()
    results: list[dict[str, Any]] = []
    for m in re.finditer(
        r"^(?:def|theorem)\s+([A-Za-z0-9_]+)", text, flags=re.MULTILINE
    ):
        name = m.group(1)
        pos = m.start()
        doc = extract_docstring_before(pos, text)
        results.append({"name": name, "doc": doc})
    return results


def find_compiled_artifacts(root: Path) -> list[str]:
    # Search for common Lean compiled artifacts (*.olean) under the lean tree
    arts = []
    for p in root.rglob("*.olean"):
        arts.append(str(p.relative_to(root)))
    return arts


def main():
    # Prefer reading summaries from lean/ mirrored outputs, then fallback to root output
    build_summary = read_json_candidates(
        [
            LEAN_OUT_DATA / "lean_build_summary.json",
            OUT_DATA / "lean_build_summary.json",
        ]
    )
    viz_map = read_json_candidates(
        [
            LEAN_OUT_DATA / "lean_visualization_mapping_resolved.json",
            OUT_DATA / "lean_visualization_mapping_resolved.json",
        ]
    )

    files = list(LEAN_SRC.rglob("*.lean"))
    counts = {}
    symbols = {}
    for f in files:
        th, df = count_symbols(f)
        rel = str(f.relative_to(ROOT))
        counts[rel] = {"theorems": th, "defs": df}
        symbols[rel] = extract_symbols_with_docs(f)

    compiled_artifacts = find_compiled_artifacts(ROOT / "lean")

    # Merge compiled artifacts from resolved mapping if available
    compiled_from_viz: list[str] = []
    if viz_map and isinstance(viz_map, dict):
        compiled_from_viz = viz_map.get("compiled_artifacts", []) or []
    compiled_set = set(compiled_artifacts) | set(compiled_from_viz)

    # Map file stems to relative source paths for coarse-grained proven status
    stem_to_rel: dict[str, str] = {}
    for rel in counts:
        stem = Path(rel).stem
        stem_to_rel[stem] = rel

    compiled_files: set = set()
    for art in compiled_set:
        stem = Path(art).stem
        if stem in stem_to_rel:
            compiled_files.add(stem_to_rel[stem])
        else:
            # try to match by substring
            for s, rel in stem_to_rel.items():
                if s in art or art in rel:
                    compiled_files.add(rel)

    # Parse build output for error mentions of specific symbols
    failed_symbols: set = set()
    error_lines: list[str] = []
    if build_summary and isinstance(build_summary, dict):
        out_snip = build_summary.get("output_snippet")
        if out_snip:
            text = "\n".join(out_snip)
            for line in out_snip:
                if "error:" in line.lower() or "warning:" in line.lower():
                    error_lines.append(line)
            # Attempt to find symbol names in error text by scanning known symbols
            joined = text
            for rel, syms in symbols.items():
                for sd in syms:
                    name = sd.get("name")
                    if name and name in joined:
                        failed_symbols.add(name)

    # Assign status per symbol: 'proven' if file compiled, 'failed' if error mentioned, else 'unknown'
    for rel, syms in symbols.items():
        for sd in syms:
            name = sd.get("name")
            status = "unknown"
            notes = None
            if name in failed_symbols:
                status = "failed"
                notes = "mentioned in build output errors"
            elif rel in compiled_files:
                status = "proven"
            sd["status"] = status
            if notes:
                sd["notes"] = notes

    report = {
        "build_summary": build_summary,
        "visualization_mapping": viz_map,
        "counts": counts,
        "symbols": symbols,
        "compiled_artifacts": list(compiled_set),
        "compiled_files": list(compiled_files),
        "error_lines": error_lines,
    }

    out_report = OUT_DATA / "lean_report.json"
    out_report.write_text(json.dumps(report, indent=2))
    print(f"Wrote report to {out_report}")
    # Mirror into lean/ local outputs for convenience
    lean_out_report = LEAN_OUT_DATA / "lean_report.json"
    lean_out_report.write_text(json.dumps(report, indent=2))
    print(f"Wrote report to {lean_out_report}")

    # Create bar chart of theorem counts
    labels = list(counts.keys())
    theorems = [counts[k]["theorems"] for k in labels]
    plt.figure(figsize=(max(6, len(labels) * 0.6), 4))
    plt.bar(range(len(labels)), theorems)
    plt.xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
    plt.ylabel("Number of theorems")
    plt.title("Lean theorem counts per file")
    plt.tight_layout()
    out_fig = OUT_FIG / "lean_proof_summary.png"
    plt.savefig(out_fig, dpi=150)
    print(f"Wrote figure to {out_fig}")
    # Mirror figure into lean/ outputs
    try:
        import shutil

        shutil.copy2(out_fig, LEAN_OUT_FIG / "lean_proof_summary.png")
        print(f"Copied figure to {LEAN_OUT_FIG / 'lean_proof_summary.png'}")
    except OSError:
        pass

    # Additional visualization: stacked bars for defs and theorems
    labels = list(counts.keys())
    defs = [counts[k]["defs"] for k in labels]
    theorems = [counts[k]["theorems"] for k in labels]
    x = range(len(labels))
    plt.figure(figsize=(max(6, len(labels) * 0.6), 4))
    plt.bar(x, defs, label="defs")
    plt.bar(x, theorems, bottom=defs, label="theorems")
    plt.xticks(x, labels, rotation=45, ha="right", fontsize=8)
    plt.ylabel("Count")
    plt.title("Lean defs and theorem counts per file")
    plt.legend()
    plt.tight_layout()
    stacked_out = OUT_FIG / "lean_defs_theorems_stacked.png"
    plt.savefig(stacked_out, dpi=150)
    print(f"Wrote stacked figure to {stacked_out}")
    try:
        shutil.copy2(stacked_out, LEAN_OUT_FIG / "lean_defs_theorems_stacked.png")
    except OSError:
        pass


if __name__ == "__main__":
    main()
