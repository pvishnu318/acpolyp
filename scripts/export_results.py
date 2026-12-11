"""Export outputs/results/site_results.json for the web dashboard (all values come from the analysis JSON)."""

from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from acpolyp.data.contracts import POLYP_IDX
from acpolyp.evaluation.aggregate import ALIASES, load_deep
from acpolyp.paths import PROCESSED, RESULTS
from acpolyp.training.metrics import expected_calibration_error, reliability_curve

PLAIN, GUIDED = "ab_none", "ab_acg"


def clean(o):
    """Recursively replace NaN/inf by None so the file is strict JSON (browsers reject NaN)."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def load(p):
    return json.loads(p.read_text()) if p.exists() else {}


def main() -> None:
    A, E, Q = (
        load(RESULTS / "analysis.json"),
        load(RESULTS / "eda.json"),
        load(RESULTS / "ac_quality.json"),
    )
    C = load(PROCESSED / "curation_report.json")
    out: dict = {}
    lb = [r for r in A.get("leaderboard", [])]
    deep = [r for r in lb if r["kind"] == "deep"]
    best = max(deep, key=lambda r: r["macro_f1"][0]) if deep else None
    out["hero"] = [
        {"value": f"{best['macro_f1'][0]:.3f}", "label": f"test macro-F1, {best['name']}"}
        if best
        else None,
        {"value": f"{best['polyp_auroc'][0]:.3f}", "label": f"polyp-vs-rest AUROC, {best['name']}"}
        if best
        else None,
        {
            "value": f"{C.get('n_after_cleaning', 0):,}",
            "label": f"images after audit (of {C.get('n_ingested', 0):,})",
        },
        {
            "value": f"{E['shortcut_probes'][1]['region_acc']:.1%}" if E else "–",
            "label": "upper-GI vs colon from resolution alone",
        },
    ]
    out["hero"] = [h for h in out["hero"] if h]
    out["leaderboard"] = lb
    out["leaderboard_note"] = (
        "Best value per column in teal. Deep models: mean ± SD over 3 seeds; classical models and the linear probe: "
        "mean ± SD over 5 seeds. Logistic regression and the linear probe are seed-independent, and the RBF-SVM was "
        "fitted once (seed 0) and reused, so their SD is 0 by construction; the last three rows are single runs. "
        "ECE after temperature scaling."
    )
    if "ablation" in A:
        out["ablation"] = [
            {k: r[k] for k in ("label", "macro_f1", "delta", "ci", "p_adj")} for r in A["ablation"]
        ]
        out["ablation_note"] = (
            "Δ is the seed-averaged macro-F1 difference to plain ConvNeXt-T; intervals are 95% paired bootstrap over test images; "
            "p is Holm-adjusted. Controls: shuffled contours, central ellipse, extra non-contour features."
        )
    if "confusion" in A:
        out["confusion"] = A["confusion"]
    g = load_deep(PLAIN if best is None else {"ConvNeXt-T": PLAIN}.get(best["name"], PLAIN))
    guided = load_deep(GUIDED)
    if g:
        y = g.y
        curves = []
        for nm, grp in (("plain ConvNeXt-T", g), ("ACG-ConvNeXt", guided)):
            if grp is None or (nm != "plain ConvNeXt-T" and ALIASES.get(grp.tag, grp.tag) == g.tag):
                continue
            yb, sc = (y == POLYP_IDX).astype(int), grp.probs[0][:, POLYP_IDX]
            fpr, tpr, _ = roc_curve(yb, sc)
            idx = np.linspace(0, len(fpr) - 1, min(200, len(fpr))).astype(int)
            curves.append(
                {
                    "name": nm,
                    "fpr": fpr[idx].tolist(),
                    "tpr": tpr[idx].tolist(),
                    "auc": float(roc_auc_score(yb, sc)),  # AUC of the plotted (seed-0) curve
                    "auc_mean": grp.mean_sd("polyp_auroc")[0],
                }
            )
        out["roc"] = {
            "curves": curves,
            "note": "seed 0 curves; AUC of that curve, 3-seed mean in brackets",
        }
        rel = (
            guided if guided is not None else g
        )  # same model as A["calibration_conformal"] (ACG-ConvNeXt)
        out["reliability"] = {
            "model": "ACG-ConvNeXt, seed 0" if guided is not None else "ConvNeXt-T, seed 0",
            "raw": reliability_curve(rel.raw_probs[0], y),
            "cal": reliability_curve(rel.probs[0], y),
            "ece_raw": expected_calibration_error(rel.raw_probs[0], y),
            "ece_cal": expected_calibration_error(rel.probs[0], y),
            "ece_raw_mean": A["calibration_conformal"]["ece_raw"][0],
            "ece_cal_mean": A["calibration_conformal"]["ece_cal"][0],
        }
    if "risk_coverage" in A:
        rc = A["risk_coverage"]
        out["risk_coverage"] = {
            "scale": 10,
            "curves": [
                {
                    "name": "ACG-ConvNeXt, seed 0, most confident first",
                    "coverage": rc["coverage"],
                    "risk": rc["risk"],
                }
            ],
        }
    if Q:
        out["ac"] = [
            {
                "value": f"{Q['tuned']['mean']:.3f}",
                "label": f"Dice, tuned contour (n={Q['n_test_images']}, 95% CI {Q['tuned']['ci_low']:.3f}–{Q['tuned']['ci_high']:.3f})",
            },
            {"value": f"{Q['ellipse']['mean']:.3f}", "label": "Dice, trivial central ellipse"},
            {
                "value": f"{Q['tuned_minus_ellipse']['mean']:+.3f}",
                "label": f"difference (paired Wilcoxon p = {Q['wilcoxon_p_tuned_vs_ellipse']:.1e})",
            },
            {
                "value": f"{Q['dice_by_gt_size']['small (<10% of FOV)']:.2f}",
                "label": "Dice on small polyps (<10% of FOV)",
            },
        ]
        out["ac_note"] = (
            "Unsupervised contours are a weak localiser: better than a centre prior, but they over-segment "
            f"(median {Q['median_pred_over_gt_area']:.1f}× the expert area) and miss small polyps."
        )
    if E and C:
        sp = E["shortcut_probes"]
        out["audit"] = {
            "items": [
                {
                    "value": f"{C['dedup']['rows_dropped']}",
                    "title": "duplicate frames removed",
                    "detail": "incl. one file labelled as two different classes",
                },
                {
                    "value": f"{C['cleanlab_flagged']}",
                    "title": f"suspected label errors ({C['cleanlab_flagged'] / C['n_after_cleaning']:.1%})",
                    "detail": "mostly esophagitis vs z-line and the two dyed classes",
                },
                {
                    "value": f"{sp[1]['region_acc']:.1%}",
                    "title": "region predictable from resolution",
                    "detail": f"majority baseline {sp[0]['region_acc']:.1%}",
                },
                {
                    "value": f"{E['teal_box_share_by_class']['normal-cecum']:.0%}",
                    "title": "cecum frames with ScopeGuide box",
                    "detail": "0% of upper-GI frames; masked in every frame",
                },
                {
                    "value": f"{C['leakage_audit_random']['group_overlap_train_test']}",
                    "title": "scene groups a random split would leak",
                    "detail": "grouped split: 0",
                },
            ],
            "shortcut": [
                {"name": s["name"], "acc": s["region_acc"], "f1_8class": s["f1"]} for s in sp
            ],
            "shortcut_note": (
                "Accuracy of predicting upper-GI vs colon from acquisition metadata only (no pixels; LightGBM, "
                "held-out test split, mean of 5 seeds). The same metadata reach an 8-class macro-F1 of at most "
                f"{max(s['f1'] for s in sp):.2f} (chance 0.125): they give away the organ, not the class."
            ),
        }
    (RESULTS / "site_results.json").write_text(
        json.dumps(clean(out), indent=2, default=float, allow_nan=False), encoding="utf-8"
    )
    print("exported", list(out))


if __name__ == "__main__":
    main()
