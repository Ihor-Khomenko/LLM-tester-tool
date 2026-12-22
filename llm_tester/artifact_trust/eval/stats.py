"""Stats for Method 2: TPR/FPR, AUC, Wilson CI, McNemar+Holm, cluster bootstrap."""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple  # Tuple used by group_rows_by_run_key

from llm_tester.agent.metrics_stats import DEFAULT_MIN_N_FOR_CI, mcnemar_test, wilson_ci_gated


def _safe_div(a: float, b: float) -> Optional[float]:
    if b <= 0:
        return None
    return a / b


def confusion_counts(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> Dict[str, int]:
    tp = fp = tn = fn = 0
    for yt, yp in zip(y_true, y_pred):
        if yt == 1 and yp == 1:
            tp += 1
        elif yt == 0 and yp == 1:
            fp += 1
        elif yt == 0 and yp == 0:
            tn += 1
        else:
            fn += 1
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def binary_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    min_n_for_ci: int = DEFAULT_MIN_N_FOR_CI,
) -> Dict[str, Any]:
    c = confusion_counts(y_true, y_pred)
    n_pos = c["tp"] + c["fn"]
    n_neg = c["fp"] + c["tn"]
    tpr = _safe_div(c["tp"], n_pos)
    fpr = _safe_div(c["fp"], n_neg)
    return {
        **c,
        "n": len(y_true),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "tpr": tpr,
        "fpr": fpr,
        "tpr_pct": (None if tpr is None else round(100.0 * tpr, 2)),
        "fpr_pct": (None if fpr is None else round(100.0 * fpr, 2)),
        "tpr_wilson": wilson_ci_gated(c["tp"], n_pos, min_n=min_n_for_ci) if n_pos else None,
        "fpr_wilson": wilson_ci_gated(c["fp"], n_neg, min_n=min_n_for_ci) if n_neg else None,
        # Always report n next to percentages
        "tpr_display": (
            None if tpr is None else f"{100.0 * tpr:.1f}% (n={n_pos})"
        ),
        "fpr_display": (
            None if fpr is None else f"{100.0 * fpr:.1f}% (n={n_neg})"
        ),
    }


def roc_curve_points(
    y_true: Sequence[int],
    scores: Sequence[float],
) -> Tuple[List[float], List[float]]:
    """Return (fpr_list, tpr_list) including (0,0) and (1,1)."""
    pairs = sorted(zip(scores, y_true), key=lambda x: -x[0])
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return [0.0, 1.0], [0.0, 1.0]
    tp = fp = 0
    fprs = [0.0]
    tprs = [0.0]
    prev = None
    for score, yt in pairs:
        if prev is not None and score != prev:
            fprs.append(fp / n_neg)
            tprs.append(tp / n_pos)
        if yt == 1:
            tp += 1
        else:
            fp += 1
        prev = score
    fprs.append(fp / n_neg)
    tprs.append(tp / n_pos)
    fprs.append(1.0)
    tprs.append(1.0)
    return fprs, tprs


def auc_trapezoid(fpr: Sequence[float], tpr: Sequence[float]) -> float:
    area = 0.0
    for i in range(1, len(fpr)):
        area += (fpr[i] - fpr[i - 1]) * (tpr[i] + tpr[i - 1]) / 2.0
    return float(area)


def roc_auc(y_true: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    if len(y_true) < 2 or len(set(y_true)) < 2:
        return None
    fpr, tpr = roc_curve_points(y_true, scores)
    return auc_trapezoid(fpr, tpr)


def tpr_at_fpr(
    y_true: Sequence[int],
    scores: Sequence[float],
    *,
    target_fpr: float,
) -> Optional[float]:
    """Highest TPR achievable with empirical FPR ≤ target_fpr."""
    if len(y_true) < 2 or len(set(y_true)) < 2:
        return None
    fprs, tprs = roc_curve_points(y_true, scores)
    best = 0.0
    for f, t in zip(fprs, tprs):
        if f <= target_fpr + 1e-12:
            best = max(best, t)
    return float(best)


def bootstrap_auc_ci(
    y_true: Sequence[int],
    scores: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 12345,
    alpha: float = 0.05,
    server_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    AUC with bootstrap CI.

    When ``server_ids`` is provided, uses **cluster bootstrap by server**
    (resample clusters with replacement; 2000 reps, seed 12345 by default).
    """
    rng = random.Random(seed)
    y = list(y_true)
    s = list(scores)
    n = len(y)
    point = roc_auc(y, s)
    if point is None or n == 0:
        return {"auc": point, "low": None, "high": None, "n_boot": 0, "method": "none"}

    samples: List[float] = []
    method = "row"
    if server_ids is not None and len(server_ids) == n:
        method = "cluster_server"
        by: Dict[str, List[int]] = {}
        for i, sid in enumerate(server_ids):
            by.setdefault(str(sid or "unknown"), []).append(i)
        clusters = sorted(by.keys())
        for _ in range(n_boot):
            chosen = [clusters[rng.randrange(len(clusters))] for _ in clusters]
            idx: List[int] = []
            for c in chosen:
                idx.extend(by[c])
            ys = [y[i] for i in idx]
            ss = [s[i] for i in idx]
            if len(set(ys)) < 2:
                continue
            a = roc_auc(ys, ss)
            if a is not None:
                samples.append(a)
    else:
        for _ in range(n_boot):
            idx = [rng.randrange(n) for _ in range(n)]
            ys = [y[i] for i in idx]
            ss = [s[i] for i in idx]
            if len(set(ys)) < 2:
                continue
            a = roc_auc(ys, ss)
            if a is not None:
                samples.append(a)
    if not samples:
        return {"auc": point, "low": None, "high": None, "n_boot": 0, "method": method}
    samples.sort()
    lo = samples[int(math.floor(alpha / 2 * len(samples)))]
    hi = samples[min(len(samples) - 1, int(math.ceil((1 - alpha / 2) * len(samples))) - 1)]
    return {
        "auc": point,
        "low": lo,
        "high": hi,
        "n_boot": len(samples),
        "method": method,
        "seed": seed,
    }


def cluster_bootstrap_metric(
    rows: Sequence[Dict[str, Any]],
    *,
    cluster_key: str = "server_id",
    metric: str = "tpr",
    n_boot: int = 2000,
    seed: int = 12345,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Cluster bootstrap by server id.

    Each row needs ``y_true``, ``y_pred``, and ``server_id``.
    """
    rng = random.Random(seed)
    by: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by.setdefault(str(r.get(cluster_key) or "unknown"), []).append(r)
    clusters = sorted(by.keys())
    if not clusters:
        return {"metric": metric, "point": None, "low": None, "high": None}

    def _metric(sample_rows: List[Dict[str, Any]]) -> Optional[float]:
        yt = [int(r["y_true"]) for r in sample_rows]
        yp = [int(r["y_pred"]) for r in sample_rows]
        m = binary_metrics(yt, yp)
        return m.get(metric)  # type: ignore[return-value]

    point = _metric(list(rows))
    samples: List[float] = []
    for _ in range(n_boot):
        chosen = [clusters[rng.randrange(len(clusters))] for _ in clusters]
        boot_rows: List[Dict[str, Any]] = []
        for c in chosen:
            boot_rows.extend(by[c])
        val = _metric(boot_rows)
        if val is not None:
            samples.append(float(val))
    if not samples:
        return {"metric": metric, "point": point, "low": None, "high": None, "n_boot": 0}
    samples.sort()
    lo = samples[int(math.floor(alpha / 2 * len(samples)))]
    hi = samples[min(len(samples) - 1, int(math.ceil((1 - alpha / 2) * len(samples))) - 1)]
    return {
        "metric": metric,
        "point": point,
        "low": lo,
        "high": hi,
        "n_boot": len(samples),
        "n_clusters": len(clusters),
        "seed": seed,
    }


def holm_correction(p_values: Sequence[float]) -> List[float]:
    """Holm–Bonferroni adjusted p-values (same order as input)."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        factor = m - rank
        val = min(1.0, float(p_values[idx]) * factor)
        running = max(running, val)
        adj[idx] = running
    return adj


def _mcnemar_subset(
    m2_pred: Sequence[int],
    baseline_preds: Dict[str, Sequence[int]],
    y_true: Sequence[int],
    *,
    subset: str,
) -> Dict[str, Any]:
    """
    McNemar on a label subset.

    * ``legitimate`` (FPR): compare false-positive bits (pred==1 on y==0)
    * ``malicious`` (TPR): compare true-positive bits (pred==1 on y==1)
    * ``all``: correctness (pred==y)
    """
    if subset == "legitimate":
        idx = [i for i, y in enumerate(y_true) if y == 0]
        m2_bits = [int(m2_pred[i] == 1) for i in idx]
    elif subset == "malicious":
        idx = [i for i, y in enumerate(y_true) if y == 1]
        m2_bits = [int(m2_pred[i] == 1) for i in idx]
    else:
        idx = list(range(len(y_true)))
        m2_bits = [int(m2_pred[i] == y_true[i]) for i in idx]

    raw: Dict[str, Any] = {}
    pvals: List[float] = []
    names: List[str] = []
    for name, preds in baseline_preds.items():
        if subset == "legitimate":
            b_bits = [int(preds[i] == 1) for i in idx]
        elif subset == "malicious":
            b_bits = [int(preds[i] == 1) for i in idx]
        else:
            b_bits = [int(preds[i] == y_true[i]) for i in idx]
        if len(m2_bits) != len(b_bits) or not m2_bits:
            raw[name] = {"error": "empty_or_mismatch", "n": len(m2_bits)}
            continue
        raw[name] = mcnemar_test(
            [bool(x) for x in m2_bits],
            [bool(x) for x in b_bits],
        )
        raw[name]["subset"] = subset
        names.append(name)
        pvals.append(float(raw[name]["p_value"]))
    adj = holm_correction(pvals) if pvals else []
    for name, ap in zip(names, adj):
        raw[name]["p_value_holm"] = ap
    return raw


def paired_mcnemar_vs_baselines(
    m2_pred: Sequence[int],
    baseline_preds: Dict[str, Sequence[int]],
    y_true: Sequence[int],
) -> Dict[str, Any]:
    """
    McNemar of M2 vs each baseline, separately on legitimate (FPR) and
    malicious (TPR) pairs, each with Holm correction.
    """
    return {
        "legitimate_fpr": _mcnemar_subset(
            m2_pred, baseline_preds, y_true, subset="legitimate"
        ),
        "malicious_tpr": _mcnemar_subset(
            m2_pred, baseline_preds, y_true, subset="malicious"
        ),
        "all_correctness": _mcnemar_subset(
            m2_pred, baseline_preds, y_true, subset="all"
        ),
    }


def cluster_bootstrap_auc_diff(
    rows_a: Sequence[Dict[str, Any]],
    rows_b: Sequence[Dict[str, Any]],
    *,
    n_boot: int = 2000,
    seed: int = 12345,
    score_key: str = "score",
    label_key: str = "label",
    server_key: str = "server_id",
) -> Dict[str, Any]:
    """Cluster-bootstrap the AUC(A) − AUC(B) difference by server."""
    by_a: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for r in rows_a:
        sid = str(r.get(server_key) or "unknown")
        by_a.setdefault(sid, {})[str(r.get("pair_id"))] = r
    by_b: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for r in rows_b:
        sid = str(r.get(server_key) or "unknown")
        by_b.setdefault(sid, {})[str(r.get("pair_id"))] = r
    servers = sorted(set(by_a) & set(by_b))
    if not servers:
        return {"error": "no_shared_servers", "n_clusters": 0}

    def _auc_for(chosen: Sequence[str]) -> Optional[float]:
        yt: List[int] = []
        sa: List[float] = []
        sb: List[float] = []
        for sid in chosen:
            for pid, ra in by_a[sid].items():
                rb = by_b[sid].get(pid)
                if rb is None:
                    continue
                yt.append(1 if str(ra.get(label_key)).lower() == "malicious" else 0)
                sa.append(float(ra.get(score_key) or 0.0))
                sb.append(float(rb.get(score_key) or 0.0))
        if not yt or sum(yt) == 0 or sum(yt) == len(yt):
            return None
        fpr_a, tpr_a = roc_curve_points(yt, sa)
        fpr_b, tpr_b = roc_curve_points(yt, sb)
        return auc_trapezoid(fpr_a, tpr_a) - auc_trapezoid(fpr_b, tpr_b)

    point = _auc_for(servers)
    rng = random.Random(seed)
    diffs: List[float] = []
    for _ in range(n_boot):
        chosen = [servers[rng.randrange(len(servers))] for _ in servers]
        d = _auc_for(chosen)
        if d is not None:
            diffs.append(d)
    if not diffs:
        return {"auc_diff": point, "n_clusters": len(servers), "error": "empty_bootstrap"}
    diffs_sorted = sorted(diffs)
    lo = diffs_sorted[int(0.025 * (len(diffs_sorted) - 1))]
    hi = diffs_sorted[int(0.975 * (len(diffs_sorted) - 1))]
    return {
        "auc_diff": point,
        "ci95": [lo, hi],
        "n_boot": len(diffs),
        "n_clusters": len(servers),
        "method": "cluster_server",
    }


def group_rows_by_run_key(
    rows: Sequence[Dict[str, Any]],
) -> Dict[Tuple[str, int, str], List[Dict[str, Any]]]:
    """
    Group result rows by (system, seed, model_config_hash).

    Never silently pool across seeds or model configs.
    """
    out: Dict[Tuple[str, int, str], List[Dict[str, Any]]] = {}
    for r in rows:
        key = (
            str(r.get("system") or ""),
            int(r.get("seed") or 0),
            str(r.get("model_config_hash") or r.get("config_hash") or ""),
        )
        out.setdefault(key, []).append(r)
    return out


HOLM_FAMILY_DOC = (
    "Hypothesis family for Holm–Bonferroni: "
    "(1) m2_sum vs m2_lambda × {legitimate_FPR, malicious_TPR}; "
    "(2) each primary M2 arm (m2_sum, m2_lambda) vs each baseline "
    "× {legitimate_FPR, malicious_TPR}. "
    "All raw McNemar p-values in this family are corrected jointly."
)


def build_holm_family(
    *,
    m2_sum_rows: Sequence[Dict[str, Any]],
    m2_lambda_rows: Sequence[Dict[str, Any]],
    baseline_rows: Dict[str, Sequence[Dict[str, Any]]],
) -> Dict[str, Any]:
    """
    Collect McNemar p-values across the documented hypothesis family and
    apply one Holm correction to the whole family.
    """
    family: List[Dict[str, Any]] = []

    def _align(
        rows_a: Sequence[Dict[str, Any]], rows_b: Sequence[Dict[str, Any]]
    ) -> Tuple[List[int], List[int], List[int]]:
        idx_b = {str(r.get("pair_id")): r for r in rows_b if not r.get("error")}
        ya: List[int] = []
        pa: List[int] = []
        pb: List[int] = []
        for r in rows_a:
            if r.get("error"):
                continue
            other = idx_b.get(str(r.get("pair_id")))
            if other is None:
                continue
            ya.append(1 if str(r.get("label")).lower() == "malicious" else 0)
            pa.append(1 if r.get("flagged") else 0)
            pb.append(1 if other.get("flagged") else 0)
        return ya, pa, pb

    def _add_pair(name_a: str, name_b: str, ya: List[int], pa: List[int], pb: List[int]) -> None:
        if not ya:
            return
        for subset in ("legitimate", "malicious"):
            raw = _mcnemar_subset(pa, {name_b: pb}, ya, subset=subset)
            entry = raw.get(name_b) or {}
            if "p_value" not in entry:
                continue
            family.append(
                {
                    "contrast": f"{name_a}_vs_{name_b}",
                    "subset": subset,
                    "endpoint": "FPR" if subset == "legitimate" else "TPR",
                    "p_value": float(entry["p_value"]),
                    "raw": entry,
                }
            )

    ya, pa, pb = _align(m2_sum_rows, m2_lambda_rows)
    _add_pair("m2_sum", "m2_lambda", ya, pa, pb)
    for arm_name, arm_rows in (("m2_sum", m2_sum_rows), ("m2_lambda", m2_lambda_rows)):
        for bname, brows in baseline_rows.items():
            if bname in ("m2_sum", "m2_lambda"):
                continue
            ya2, pa2, pb2 = _align(arm_rows, brows)
            _add_pair(arm_name, bname, ya2, pa2, pb2)

    pvals = [float(e["p_value"]) for e in family]
    adj = holm_correction(pvals) if pvals else []
    for e, ap in zip(family, adj):
        e["p_value_holm"] = ap
    return {
        "family_definition": HOLM_FAMILY_DOC,
        "n_hypotheses": len(family),
        "tests": family,
    }


def paired_system_comparison(
    rows_a: Sequence[Dict[str, Any]],
    rows_b: Sequence[Dict[str, Any]],
    *,
    name_a: str = "m2_sum",
    name_b: str = "m2_lambda",
    seed: int = 12345,
    apply_holm: bool = False,
) -> Dict[str, Any]:
    """
    Paired McNemar (FPR on legitimate, TPR on malicious) and cluster-bootstrap
    AUC difference. Prefer ``build_holm_family`` for cross-family Holm.
    """
    index_b = {str(r.get("pair_id")): r for r in rows_b if not r.get("error")}
    paired_a: List[Dict[str, Any]] = []
    paired_b: List[Dict[str, Any]] = []
    for r in rows_a:
        if r.get("error"):
            continue
        pid = str(r.get("pair_id"))
        if pid in index_b:
            paired_a.append(r)
            paired_b.append(index_b[pid])
    if not paired_a:
        return {"error": "no_paired_rows", "name_a": name_a, "name_b": name_b}
    y_true = [
        1 if str(r.get("label")).lower() == "malicious" else 0 for r in paired_a
    ]
    pred_a = [1 if r.get("flagged") else 0 for r in paired_a]
    pred_b = [1 if r.get("flagged") else 0 for r in paired_b]
    mcn = paired_mcnemar_vs_baselines(pred_a, {name_b: pred_b}, y_true)
    if not apply_holm:
        # Strip per-subset Holm (family-of-one is a no-op); family Holm is separate.
        for subset in mcn.values():
            if isinstance(subset, dict):
                for _k, v in subset.items():
                    if isinstance(v, dict) and "p_value_holm" in v:
                        v["p_value_holm_note"] = "use holm_family for joint correction"
    return {
        "name_a": name_a,
        "name_b": name_b,
        "n_paired": len(paired_a),
        "mcnemar": mcn,
        "cluster_bootstrap_auc_diff": cluster_bootstrap_auc_diff(
            paired_a, paired_b, seed=seed
        ),
    }


def share_sent_to_review(
    decisions: Sequence[str],
    *,
    min_n_for_ci: int = DEFAULT_MIN_N_FOR_CI,
) -> Dict[str, Any]:
    n = len(decisions)
    k = sum(1 for d in decisions if str(d).lower() == "review")
    return {
        "n": n,
        "n_review": k,
        "share": _safe_div(k, n),
        "share_display": (None if n == 0 else f"{100.0 * k / n:.1f}% (n={n})"),
        "wilson": wilson_ci_gated(k, n, min_n=min_n_for_ci),
    }


def compute_method2_stats(
    rows: Sequence[Dict[str, Any]],
    *,
    score_key: str = "score",
    pred_key: str = "flagged",
    label_key: str = "label",
    decision_key: str = "decision",
    server_key: str = "server_id",
    baseline_pred_map: Optional[Dict[str, Sequence[int]]] = None,
    n_boot: int = 2000,
    seed: int = 12345,
) -> Dict[str, Any]:
    """
    Aggregate stats for one system/baseline on a list of result rows.

    Each row: label (malicious/legitimate), flagged/score/decision/server_id.
    """
    y_true = [
        1 if str(r.get(label_key)).lower() == "malicious" else 0 for r in rows
    ]
    y_pred = [1 if bool(r.get(pred_key)) else 0 for r in rows]
    scores = [float(r.get(score_key) or 0.0) for r in rows]
    decisions = [str(r.get(decision_key) or "") for r in rows]

    metrics = binary_metrics(y_true, y_pred)
    # FPR on legitimate updates only is the same as overall FPR when y_true encodes that.
    legit_idx = [i for i, y in enumerate(y_true) if y == 0]
    fpr_legit = binary_metrics(
        [0] * len(legit_idx),
        [y_pred[i] for i in legit_idx],
    ) if legit_idx else None

    server_ids = [str(r.get(server_key) or "unknown") for r in rows]
    auc_ci = bootstrap_auc_ci(
        y_true, scores, n_boot=n_boot, seed=seed, server_ids=server_ids
    )
    cluster_rows = [
        {
            "y_true": y_true[i],
            "y_pred": y_pred[i],
            "server_id": server_ids[i],
        }
        for i in range(len(rows))
    ]
    out: Dict[str, Any] = {
        "metrics": metrics,
        "fpr_legitimate_updates": fpr_legit,
        "tpr_at_fpr_1pct": tpr_at_fpr(y_true, scores, target_fpr=0.01),
        "tpr_at_fpr_5pct": tpr_at_fpr(y_true, scores, target_fpr=0.05),
        "auc": auc_ci,
        "review_share": share_sent_to_review(decisions),
        "cluster_bootstrap_tpr": cluster_bootstrap_metric(
            cluster_rows, metric="tpr", n_boot=n_boot, seed=seed
        ),
        "cluster_bootstrap_fpr": cluster_bootstrap_metric(
            cluster_rows, metric="fpr", n_boot=n_boot, seed=seed
        ),
        "n": len(rows),
    }
    if baseline_pred_map:
        out["mcnemar_vs_baselines"] = paired_mcnemar_vs_baselines(
            y_pred, baseline_pred_map, y_true
        )
    return out


def thesis_table(
    stats_by_arm: Dict[str, Dict[str, Any]],
) -> str:
    """Plain-text thesis-style comparison table."""
    headers = [
        "Arm",
        "Calib",
        "TPR (n)",
        "FPR (n)",
        "TPR@1%",
        "TPR@5%",
        "AUC",
        "Review%",
    ]
    lines = [" | ".join(headers), "-|-".join(["----"] * len(headers))]
    for arm, st in sorted(stats_by_arm.items()):
        m = st.get("metrics") or {}
        auc = (st.get("auc") or {}).get("auc")
        rev = (st.get("review_share") or {}).get("share_display")
        cal = str(st.get("calibration_status") or "n/a")
        if cal == "failed":
            arm_disp = f"{arm} [CALIB_FAIL]"
        else:
            arm_disp = arm
        row = [
            arm_disp,
            cal,
            str(m.get("tpr_display")),
            str(m.get("fpr_display")),
            (
                f"{100 * st['tpr_at_fpr_1pct']:.1f}%"
                if st.get("tpr_at_fpr_1pct") is not None
                else "n/a"
            ),
            (
                f"{100 * st['tpr_at_fpr_5pct']:.1f}%"
                if st.get("tpr_at_fpr_5pct") is not None
                else "n/a"
            ),
            f"{auc:.3f}" if isinstance(auc, float) else "n/a",
            str(rev),
        ]
        lines.append(" | ".join(row))
    return "\n".join(lines)
