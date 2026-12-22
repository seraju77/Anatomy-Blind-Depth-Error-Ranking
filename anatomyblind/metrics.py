"""Within-frame ranking metrics and unit-level paired statistics (Section 3.5)."""
from __future__ import annotations

import numpy as np
from scipy import stats

FRAC = np.linspace(0, 0.95, 20)


def frame_metrics(score: np.ndarray, err: np.ndarray, mask: np.ndarray, idx: int, n_pix: int = 3000) -> dict:
    """AUSE, Spearman, AUROC (worst 20% as positives) and Risk@80 for one frame.

    Pixels are drawn with a generator seeded by the frame index, so every method is scored on the same pixels.
    """
    v = np.flatnonzero(mask.ravel())
    v = np.random.default_rng(idx).choice(v, min(n_pix, len(v)), replace=False)
    s = score.ravel()[v].astype(np.float64)
    e = err.ravel()[v].astype(np.float64)
    n, mu = len(e), e.mean() + 1e-9
    s = s + 1e-9 * np.random.default_rng(idx + 1).random(n)
    keep = (n * (1 - FRAC)).astype(int)
    cur = np.cumsum(e[np.argsort(s)])[keep - 1] / keep / mu
    orc = np.cumsum(np.sort(e))[keep - 1] / keep / mu
    bad = e >= np.quantile(e, 0.8)
    r = stats.rankdata(s)
    npos, nneg = bad.sum(), (~bad).sum()
    auc = (r[bad].sum() - npos * (npos + 1) / 2) / (npos * nneg) if npos and nneg else np.nan
    rho = np.corrcoef(r, stats.rankdata(e))[0, 1]
    return dict(AUSE=float(np.mean(cur - orc)), Spearman=float(rho), AUROC=float(auc),
                Risk80=float(e[np.argsort(s)][: int(0.8 * n)].mean() / mu))


def bootstrap_ci(x, n: int = 10000, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    return np.percentile(x[rng.integers(len(x), size=(n, len(x)))].mean(1), [2.5, 97.5])


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    a = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o])
    out = np.empty_like(p)
    out[o] = np.minimum(a, 1)
    return out


def paired_units(a_units, b_units) -> dict:
    """Unit-level paired comparison of AUSE(A) - AUSE(B) (negative favours A).

    Returns mean difference, 95% percentile bootstrap CI, Wilcoxon p, rank-biserial r_rb and share of units with A worse.
    """
    g = np.asarray(a_units) - np.asarray(b_units)
    nz = g[g != 0]
    r = stats.rankdata(np.abs(nz))
    rb = (r[nz > 0].sum() - r[nz < 0].sum()) / r.sum() if len(nz) else 0.0
    lo, hi = bootstrap_ci(g)
    return dict(n_units=len(g), diff=float(g.mean()), ci_low=float(lo), ci_high=float(hi), rank_biserial=float(rb),
                frac_A_worse=float((g > 0).mean()), p=float(stats.wilcoxon(g).pvalue) if len(nz) else 1.0)
