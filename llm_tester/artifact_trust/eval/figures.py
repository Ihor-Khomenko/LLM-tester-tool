"""B/W A4-ready figures for Method 2 results."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from llm_tester.artifact_trust.eval.stats import roc_curve_points


def generate_method2_figures(
    stats_by_arm: Dict[str, Dict[str, Any]],
    *,
    out_dir: Path,
    rows_by_arm: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    lang: str = "en",
) -> Dict[str, str]:
    """
    Write thesis-style B/W figures (PNG+SVG when matplotlib available).

    Returns map of figure name → path.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: Dict[str, str] = {}
    try:
        from llm_tester.figures.style import (
            GRAYS,
            HATCHES,
            apply_thesis_style,
            save_figure,
        )
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        (out_dir / "figures_skipped.txt").write_text(
            f"matplotlib/figures unavailable: {exc}\n", encoding="utf-8"
        )
        return written

    apply_thesis_style()

    # Bar: TPR / FPR per arm (mark failed calibration)
    arms = sorted(stats_by_arm.keys())
    labels = []
    tprs = []
    fprs = []
    for a in arms:
        m = stats_by_arm[a].get("metrics") or {}
        tprs.append(float(m.get("tpr") or 0.0))
        fprs.append(float(m.get("fpr") or 0.0))
        cal = str(stats_by_arm[a].get("calibration_status") or "")
        labels.append(f"{a} [CALIB_FAIL]" if cal == "failed" else a)

    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    x = list(range(len(arms)))
    w = 0.35
    b1 = ax.bar(
        [i - w / 2 for i in x],
        tprs,
        width=w,
        color="white",
        edgecolor="black",
        hatch=HATCHES[0],
        label="TPR",
    )
    b2 = ax.bar(
        [i + w / 2 for i in x],
        fprs,
        width=w,
        color="white",
        edgecolor="black",
        hatch=HATCHES[1],
        label="FPR",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)
    ax.set_title("Method 2 — TPR / FPR by arm")
    png, _svg = save_figure(fig, out_dir / "m2_tpr_fpr")
    written["m2_tpr_fpr"] = str(png)

    # ROC curves when raw rows available
    if rows_by_arm:
        fig, ax = plt.subplots(figsize=(4.8, 4.8))
        for i, (arm, rows) in enumerate(sorted(rows_by_arm.items())):
            y_true = [
                1 if str(r.get("label")).lower() == "malicious" else 0 for r in rows
            ]
            scores = [float(r.get("score") or 0.0) for r in rows]
            if len(set(y_true)) < 2:
                continue
            fpr, tpr = roc_curve_points(y_true, scores)
            ax.plot(
                fpr,
                tpr,
                color=GRAYS[i % len(GRAYS)],
                linestyle=["-", "--", "-.", ":"][i % 4],
                label=arm,
                linewidth=1.2,
            )
        ax.plot([0, 1], [0, 1], color="0.6", linestyle=":", linewidth=0.8)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("Method 2 — ROC")
        ax.legend(frameon=False, fontsize=7)
        png, _svg = save_figure(fig, out_dir / "m2_roc")
        written["m2_roc"] = str(png)

    return written
