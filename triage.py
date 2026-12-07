"""Aggregate complaint-triage diagnostics; no review text or identifiers exported."""
import numpy as np

def triage(y, scores, threshold):
    y = np.asarray(y, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    if y.ndim != 1 or scores.shape != y.shape or not len(y):
        raise ValueError("Expected matching nonempty one-dimensional arrays")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)) or not 0 <= threshold <= 1:
        raise ValueError("Scores and threshold must be finite probabilities")
    flagged = scores >= threshold
    tp = int(np.sum(y & flagged))
    fp = int(np.sum(~y & flagged))
    fn = int(np.sum(y & ~flagged))
    tn = int(np.sum(~y & ~flagged))
    return {"threshold": float(threshold), "true_positive": tp, "false_positive": fp,
            "false_negative": fn, "true_negative": tn, "flagged": tp + fp,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "workload_fraction": (tp + fp) / len(y)}

def bootstrap_triage(y, scores, groups, threshold, repeats=1000, seed=42):
    """Percentile intervals resampling entire held-out customer groups."""
    y, scores, groups = np.asarray(y), np.asarray(scores), np.asarray(groups)
    if groups.shape != y.shape or repeats < 100:
        raise ValueError("Require aligned customer groups and at least 100 replicates")
    point = triage(y, scores, threshold)
    _, inverse = np.unique(groups, return_inverse=True)
    n = int(inverse.max()) + 1
    if n < 2:
        raise ValueError("At least two independent groups required")
    flagged = scores >= threshold
    truth = y.astype(bool)
    cells = np.stack([np.bincount(inverse, weights=a, minlength=n)
                      for a in (truth & flagged, ~truth & flagged, truth & ~flagged, ~truth & ~flagged)], axis=1)
    rng = np.random.default_rng(seed)
    draws = {"precision": [], "recall": [], "workload_fraction": []}
    for _ in range(repeats):
        tp, fp, fn, tn = cells[rng.integers(0, n, n)].sum(axis=0)
        if tp + fp: draws["precision"].append(tp / (tp + fp))
        if tp + fn: draws["recall"].append(tp / (tp + fn))
        draws["workload_fraction"].append((tp + fp) / (tp + fp + fn + tn))
    return {"point": point, "customer_groups": n, "replicates": repeats,
            "intervals": {k: {"lower": float(np.quantile(v, .025)), "upper": float(np.quantile(v, .975)),
                              "valid_replicates": len(v)} if v else None for k,v in draws.items()}}

def length_breakdown(texts, y, scores, threshold):
    lengths = np.array([len(t.split()) for t in texts])
    y, scores = np.asarray(y), np.asarray(scores)
    if lengths.shape != y.shape or scores.shape != y.shape:
        raise ValueError("Inputs must align")
    result = []
    for name, mask in [("1–10 words", lengths <= 10), ("11–30 words", (lengths > 10) & (lengths <= 30)),
                       ("31–100 words", (lengths > 30) & (lengths <= 100)), ("101+ words", lengths > 100)]:
        if mask.sum() >= 30:
            result.append({"cohort": name, "reviews": int(mask.sum()), **triage(y[mask], scores[mask], threshold)})
    return result
