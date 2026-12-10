"""Compare a from-scratch reproduction against the published results (Phase XX, step 85).

    python scripts/compare_reproduction.py <original_repo> <reproduction_repo> [--out report.md]

Checks, in order of strictness:
  1. data curation must match exactly (counts, scene groups, label flags, split SHA-256 hashes);
  2. the tuned contour configuration (exact, reported if different);
  3. every number in paper/numbers.tex, graded by size of the difference;
  4. the paper's headline conclusions, re-evaluated on the reproduced numbers.
Bit-exact training is not expected (a few CUDA kernels are non-deterministic), so step 3 is graded, not pass/fail.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

MACRO = re.compile(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$")
EXACT_KEYS = (
    "n_ingested",
    "n_after_cleaning",
    "dedup",
    "scene_groups",
    "cleanlab_flagged",
    "split_sizes",
    "split_sha256",
)


def macros(root: Path) -> dict[str, str]:
    out = {}
    for line in (root / "paper" / "numbers.tex").read_text(encoding="utf-8").splitlines():
        m = MACRO.match(line.strip())
        if m:
            out[m.group(1)] = m.group(2)
    return out


def number(s: str) -> tuple[float, bool] | None:
    """Parse a LaTeX-formatted number; returns (value, is_percent) or None for text."""
    t = s.replace("{,}", "").replace("$-$", "-").replace("\\,", "").replace("$", "")
    pct = "\\%" in t
    t = t.replace("\\%", "").replace("+", "").strip()
    try:
        return float(t), pct
    except ValueError:
        return None


def grade(a: float, b: float, pct: bool) -> str:
    d = abs(a - b)
    if d == 0:
        return "identical"
    if pct:
        return "close" if d <= 1.0 else "moderate" if d <= 2.0 else "large"
    if max(abs(a), abs(b)) <= 1.0:
        return "close" if d <= 0.01 else "moderate" if d <= 0.02 else "large"
    rel = d / max(abs(a), abs(b))
    return "close" if rel <= 0.02 else "moderate" if rel <= 0.05 else "large"


def curation(root: Path) -> dict:
    for p in (
        root / "data" / "processed" / "curation_report.json",
        root / "splits" / "curation_report.json",
    ):
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"no curation_report.json under {root}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("original", type=Path)
    ap.add_argument("repro", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    lines: list[str] = ["# Reproduction comparison", ""]

    lines += ["## 1. Data curation (must be identical)", ""]
    co, cr = curation(a.original), curation(a.repro)
    data_ok = True
    for k in EXACT_KEYS:
        same = co.get(k) == cr.get(k)
        data_ok &= same
        lines.append(
            f"- `{k}`: {'identical' if same else f'DIFFERENT: {co.get(k)} vs {cr.get(k)}'}"
        )
    lines += ["", f"Data curation identical: **{data_ok}**", ""]

    lines += ["## 2. Tuned contour configuration", ""]
    yo = (a.original / "configs" / "ac_tuned.yaml").read_text(encoding="utf-8")
    yr = (a.repro / "configs" / "ac_tuned.yaml").read_text(encoding="utf-8")
    lines += ["identical" if yo == yr else f"different:\n\n```\n{yr}\n```", ""]

    lines += ["## 3. Every paper number", ""]
    mo, mr = macros(a.original), macros(a.repro)
    rows, counts = (
        [],
        {"identical": 0, "close": 0, "moderate": 0, "large": 0, "text": 0, "missing": 0},
    )
    for k, vo in mo.items():
        vr = mr.get(k)
        if vr is None:
            counts["missing"] += 1
            rows.append((k, vo, "-", "missing"))
            continue
        po, pr = number(vo), number(vr)
        if po is None or pr is None:
            g = "identical" if vo == vr else "text"
            counts[g] += 1
            if g != "identical":
                rows.append((k, vo, vr, g))
            continue
        g = grade(po[0], pr[0], po[1])
        counts[g] += 1
        if g in ("moderate", "large"):
            rows.append((k, vo, vr, g))
    lines.append(", ".join(f"{k}: {v}" for k, v in counts.items()) + f" (of {len(mo)})")
    lines += ["", "Close = within 0.01 (or 1 percentage point, or 2 % relative for counts).", ""]
    if rows:
        lines += ["| Number | Published | Reproduced | Grade |", "|---|---|---|---|"]
        lines += [f"| `{k}` | {o} | {r} | {g} |" for k, o, r, g in rows]
    lines.append("")

    lines += ["## 4. Headline conclusions on the reproduced numbers", ""]

    def v(k: str) -> float:
        return number(mr[k])[0]

    checks = {
        "contour guidance not significant (Holm p > 0.05)": v("acgPHolm") > 0.05,
        "guided-vs-plain 95% CI includes zero": v("acgDeltaLo") <= 0 <= v("acgDeltaHi"),
        "shuffled-contour control not significant": v("shufPHolm") > 0.05,
        "ellipse control not significant": v("ellPHolm") > 0.05,
        "contour Dice above central ellipse": v("acDice") > v("ellDice"),
    }
    for name, ok in checks.items():
        lines.append(f"- {name}: {'holds' if ok else 'DOES NOT HOLD'}")
    lines.append("")

    text = "\n".join(lines)
    print(text)
    if a.out:
        a.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
