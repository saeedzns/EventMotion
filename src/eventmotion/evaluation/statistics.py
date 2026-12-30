"""Paired statistics used by the confirmatory analysis (see ``docs/research_protocol.md``, Section 7)."""

from __future__ import annotations

import itertools

import numpy as np
from scipy.stats import spearmanr

CAP = 10.0


def normalised_error(vel_rmse, signal_rms):
    """Velocity RMSE over RMS reference speed, capped; non-finite (diverged) runs receive the cap."""
    r = np.asarray(vel_rmse, float) / np.asarray(signal_rms, float)
    return np.minimum(np.where(np.isfinite(r), r, CAP), CAP)


def sign_flip_test(d: np.ndarray) -> float:
    """Exact two-sided sign-flip permutation p-value for a zero mean of paired differences ``d``."""
    d = np.asarray(d, float)
    if not 1 <= len(d) <= 20:
        raise ValueError("exact enumeration supports 1 to 20 pairs")
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=len(d))))
    stat = np.abs(signs @ d)
    return float(np.mean(stat >= abs(d.sum()) - 1e-12))


def bootstrap_mean_ci(d: np.ndarray, n: int = 5000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean over independent units."""
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    a = 50 * (1 - level)
    lo, hi = np.percentile(m, [a, 100 - a])
    return float(lo), float(hi)


def paired_block_ratio(
    blocks_a: list[list[float]], blocks_b: list[list[float]], n: int = 5000, seed: int = 0, level: float = 0.95
) -> tuple[float, float, float]:
    """Log RMSE ratio a/b with a paired block-bootstrap interval.

    ``blocks_x[r][k]`` is the mean squared error of replicate ``r`` in block ``k``. The same block indices are drawn for
    both models and all replicates, so shared difficulty cancels and replicates are not treated as independent.
    """
    A, B = np.asarray(blocks_a, float), np.asarray(blocks_b, float)
    if A.shape != B.shape or A.ndim != 2 or A.shape[1] < 2:
        raise ValueError("need equally shaped replicate x block arrays with at least two blocks")
    idx = np.random.default_rng(seed).integers(0, A.shape[1], (n, A.shape[1]))

    def ratio(i):
        return 0.5 * np.mean(np.log(A[:, i].mean(-1) / B[:, i].mean(-1)), axis=0)

    a = 50 * (1 - level)
    lo, hi = np.percentile(ratio(idx), [a, 100 - a])
    return float(ratio(np.arange(A.shape[1]))), float(lo), float(hi)


def holm(p: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values."""
    out, running = {}, 0.0
    items = sorted(p.items(), key=lambda kv: kv[1])
    for i, (k, v) in enumerate(items):
        running = max(running, min(1.0, (len(items) - i) * v))
        out[k] = running
    return out


def cohen_dz(d: np.ndarray) -> float:
    """Standardised mean of paired differences."""
    d = np.asarray(d, float)
    s = d.std(ddof=1)
    return float(d.mean() / s) if s > 0 else float("nan")


def blocked_spearman(
    x: np.ndarray, y: np.ndarray, block: np.ndarray, n: int = 1000, seed: int = 0
) -> tuple[float, float, float]:
    """Spearman correlation with a block-bootstrap 95 % interval; ``block`` labels time blocks."""
    x, y, block = np.asarray(x), np.asarray(y), np.asarray(block)
    ids = np.unique(block)
    groups = [np.flatnonzero(block == b) for b in ids]
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n):
        i = np.concatenate([groups[j] for j in rng.integers(0, len(ids), len(ids))])
        reps.append(spearmanr(x[i], y[i])[0])
    lo, hi = np.nanpercentile(reps, [2.5, 97.5])
    return float(spearmanr(x, y)[0]), float(lo), float(hi)
