"""Evaluate all 4,000 official D-Rep test pairs and reproduce Table 9 of the paper."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

# Published Table 1 results from CopyJudge (ACM MM 2025) on the official D-Rep test set (4,000 pairs)
COPYJUDGE_TABLE1 = [
    {"method": "L2 norm", "category": "Pixel distance", "drep_train": "No", "api": "No", "acc": 27.42, "f1": 42.32},
    {"method": "LPIPS", "category": "Perceptual metric", "drep_train": "No", "api": "No", "acc": 26.85, "f1": 42.29},
    {"method": "RLCP", "category": "Copy detection", "drep_train": "No", "api": "No", "acc": 27.02, "f1": 42.23},
    {"method": "SSCD", "category": "Copy detection", "drep_train": "No", "api": "No", "acc": 43.65, "f1": 44.37},
    {"method": "CopyJudge", "category": "Multi-agent LVLM", "drep_train": "No", "api": "Yes (GPT-4o)", "acc": 75.67, "f1": 51.04},
    {"method": "PDF-Emb", "category": "Supervised embedding", "drep_train": "Yes (36k)", "api": "No", "acc": 79.90, "f1": 57.10},
]


def auc_ap(y: np.ndarray, s: np.ndarray):
    idx = np.argsort(-s)
    pos = y[idx].cumsum()
    last = np.r_[s[idx][:-1] != s[idx][1:], True]
    p = y.sum()
    auc = (rankdata(s)[y].sum() - p * (p + 1) / 2.0) / (p * (len(y) - p))
    ap = (np.diff(np.r_[0, pos[last]]) * pos[last] / (np.flatnonzero(last) + 1)).sum() / p
    return float(auc), float(ap)


def binary_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    tp = int((y & pred).sum())
    tn = int((~y & ~pred).sum())
    fp = int((~y & pred).sum())
    fn = int((y & ~pred).sum())
    acc = (tp + tn) / len(y)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return dict(acc=acc, prec=prec, rec=rec, spec=spec, f1=f1, tp=tp, fp=fp, tn=tn, fn=fn)


def best_f1_threshold(y: np.ndarray, s: np.ndarray) -> float:
    """Exact optimal decision threshold maximizing F1 in O(N log N)."""
    order = np.argsort(-s)
    y_sorted = y[order]
    s_sorted = s[order]
    tp = np.cumsum(y_sorted)
    pred_pos = np.arange(1, len(y) + 1)
    total_pos = y.sum()
    last = np.r_[s_sorted[:-1] != s_sorted[1:], True]
    tp_u = tp[last]
    pp_u = pred_pos[last]
    s_u = s_sorted[last]
    f1_u = 2.0 * tp_u / (pp_u + total_pos)
    return float(s_u[int(np.argmax(f1_u))])


def make_group_folds(ref_ids: np.ndarray, k: int = 5, seed: int = 46144) -> np.ndarray:
    uniq = sorted(set(ref_ids))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    group_to_fold = {uniq[idx]: i % k for i, idx in enumerate(perm)}
    return np.array([group_to_fold[r] for r in ref_ids])


def eval_variant(name, y, levels, samples, score, cv_pred):
    auc, ap = auc_ap(y, score)
    boot = np.array([auc_ap(y[i], score[i])[0] for i in samples])
    ci = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]
    rho = float(spearmanr(score, levels).statistic)
    t_opt = best_f1_threshold(y, score)
    return dict(
        name=name,
        auroc=auc,
        ci95=ci,
        ap=ap,
        spearman=rho,
        optimal_gamma=t_opt,
        optimal_binary=binary_metrics(y, score >= t_opt),
        cv5_binary=binary_metrics(y, cv_pred),
    )


def run(out_dir: Path):
    with (out_dir / "manifest_4000.csv").open() as f:
        m = list(csv.DictReader(f))
    with (out_dir / "pair_scores_4000.csv").open() as f:
        r = list(csv.DictReader(f))
    assert len(m) == len(r) == 4000
    assert all(a["name"] == b["name"] for a, b in zip(m, r))

    col = lambda k: np.array([float(x[k]) for x in r], dtype=np.float64)
    levels = col("level").astype(int)
    y = levels >= 4
    ref_ids = np.array([a["ref_sha256"] for a in m])

    sem = col("semantic")
    clip_cos = col("clip_cosine")
    d1, d2, d3, d4 = col("d1"), col("d2"), col("d3"), col("d4")
    sty = col("style")
    incep_cos = col("inception_cosine")
    prod = col("product")
    cm_score = col("cm")

    # Sanity check: ensure scores follow Eqs. (2)-(6) squared-sum formulation
    np.testing.assert_allclose(sem, 2.0 * (1.0 - clip_cos), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(sty, 0.5 * d1 + 0.1 * d2 + 60000.0 * d3 + 40.0 * d4, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(prod, sem * sty, rtol=1e-5, atol=1e-6)

    active_frac = float(((prod >= 1.0) & (prod <= 50.0)).mean())

    # 2,000 reference-clustered bootstrap resamples (seed=46144)
    groups = [np.flatnonzero(ref_ids == v) for v in sorted(set(ref_ids))]
    rng = np.random.default_rng(46144)
    samples = [
        np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
        for _ in range(2000)
    ]

    # 5-fold reference-grouped cross-validation for threshold selection
    folds = make_group_folds(ref_ids, k=5, seed=46144)
    deep_prod = sem * d4

    cv_cm_pred = np.zeros(len(y), dtype=bool)
    cv_deep_pred = np.zeros(len(y), dtype=bool)
    cv_clip_pred = np.zeros(len(y), dtype=bool)
    cv_incep_pred = np.zeros(len(y), dtype=bool)

    for k in range(5):
        tr, te = folds != k, folds == k
        cv_cm_pred[te] = (-prod[te]) >= best_f1_threshold(y[tr], -prod[tr])
        cv_deep_pred[te] = (-deep_prod[te]) >= best_f1_threshold(y[tr], -deep_prod[tr])
        cv_clip_pred[te] = clip_cos[te] >= best_f1_threshold(y[tr], clip_cos[tr])
        cv_incep_pred[te] = incep_cos[te] >= best_f1_threshold(y[tr], incep_cos[tr])

    variants = [
        eval_variant("CLIP Cosine (ViT-L/14)", y, levels, samples, clip_cos, cv_clip_pred),
        eval_variant("InceptionV3 Cosine (pool3)", y, levels, samples, incep_cos, cv_incep_pred),
        eval_variant("CM (4-layer, Eq. (6))", y, levels, samples, -prod, cv_cm_pred),
        eval_variant("CM (deep-style l=4 ablation)", y, levels, samples, -deep_prod, cv_deep_pred),
    ]

    timing = json.loads((out_dir / "timing.json").read_text()) if (out_dir / "timing.json").exists() else None
    summary = {
        "n_pairs": len(y),
        "unique_references": len(groups),
        "positive": int(y.sum()),
        "positive_rate": float(y.mean()),
        "active_interval_fraction": active_frac,
        "saturation": {
            "at_one": int((cm_score == 1.0).sum()),
            "at_zero": int((cm_score == 0.0).sum()),
        },
        "timing": timing,
        "variants": variants,
        "copyjudge_table1_published": COPYJUDGE_TABLE1,
    }
    (out_dir / "metrics_4000.json").write_text(json.dumps(summary, indent=2) + "\n")

    by_v = {v["name"]: v for v in variants}
    lines = [
        "# D-Rep Full Official Test Set (4,000 Pairs) — Table 9 Reproduction",
        "",
        f"- Pairs: **{len(y)}** ({int(y.sum())} positives, {y.mean() * 100:.2f}%; **{len(groups)}** unique references).",
        f"- Active `[1, 50]` interval coverage: **{active_frac * 100:.1f}%** "
        f"({summary['saturation']['at_one']} at 1.0, {summary['saturation']['at_zero']} at 0.0).",
    ]
    if timing:
        lines.append(
            f"- Throughput ({timing['device']}): **{timing['total_seconds']:.1f}s** total "
            f"(**{timing['ms_per_pair']:.2f} ms/pair**)."
        )
    lines += [
        "",
        "## Table 9(a): Comparison with CopyJudge and Published Baselines (Optimal-γ Protocol)",
        "",
        "| Method | Category | D-Rep Train | External API | Acc (%) ↑ | F1 (%) ↑ |",
        "|---|---|:---:|:---:|---:|---:|",
    ]
    for row in COPYJUDGE_TABLE1:
        lines.append(
            f"| {row['method']} | {row['category']} | {row['drep_train']} | {row['api']} | "
            f"{row['acc']:.2f} | {row['f1']:.2f} |"
        )
    for key in ("CM (4-layer, Eq. (6))", "CM (deep-style l=4 ablation)"):
        b = by_v[key]["optimal_binary"]
        lines.append(
            f"| **{key}** | **Semantic + Style** | **No** | **No** | "
            f"**{b['acc'] * 100:.2f}** | **{b['f1'] * 100:.2f}** |"
        )
    lines += [
        "",
        "## Table 9(b): Component Ablation under 5-Fold Reference-Grouped Cross-Validation",
        "",
        "| Variant | AUROC (95% CI) ↑ | AP ↑ | Acc (%) ↑ | Spec (%) ↑ | F1 (%) ↑ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for v in variants:
        cb = v["cv5_binary"]
        ci = f"({v['ci95'][0]:.3f}--{v['ci95'][1]:.3f})"
        lines.append(
            f"| {v['name']} | {v['auroc']:.3f} {ci} | {v['ap']:.3f} | "
            f"{cb['acc'] * 100:.2f} | {cb['spec'] * 100:.2f} | {cb['f1'] * 100:.2f} |"
        )

    report = "\n".join(lines) + "\n"
    (out_dir / "README.md").write_text(report)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out)
