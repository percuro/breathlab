"""Multivariate group differences on distances: PERMANOVA and PERMDISP.

PERMANOVA (Anderson 2001) tests whether the group centroids differ in the space of a
chosen distance; its pseudo-F reacts to differences in spread as well, above all with
unequal group sizes (Anderson & Walsh 2013). PERMDISP (Anderson 2006) therefore tests
the spread (distances to the group centroid) separately; both are read together.

Descriptive only (DESIGN §5.5). Observations must be exchangeable under the null
hypothesis: the callers pass one row per person (or per person and group for paired
designs, with permutations restricted to within a person).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.spatial.distance import pdist, squareform

# NEW: default number of permutations of vegan's adonis2 and permutest.betadisper
# (Oksanen et al., vegan R package [unverified]); the smallest attainable p is 1/1000.
N_PERMUTATIONS = 999


def distance_matrix(X: np.ndarray, metric: str) -> np.ndarray:
    """Square matrix of pairwise distances (``euclidean`` or ``braycurtis``)."""
    return squareform(pdist(X, metric=metric))


def _codes(labels: np.ndarray) -> tuple[np.ndarray, int]:
    _, codes = np.unique(labels, return_inverse=True)
    return codes, int(codes.max()) + 1


def _within(d2: np.ndarray, codes: np.ndarray, k: int) -> float:
    """Within-group sum of squares: sum over groups of (1/n_g) * sum_{i<j in g} d_ij^2."""
    total = 0.0
    for g in range(k):
        idx = np.flatnonzero(codes == g)
        if len(idx):
            total += d2[np.ix_(idx, idx)].sum() / (2 * len(idx))
    return total


def pseudo_f(d2: np.ndarray, codes: np.ndarray, k: int) -> tuple[float, float]:
    """PERMANOVA pseudo-F and R^2 = SS_between / SS_total (Anderson 2001, eq. 1-4)."""
    n = len(codes)
    ss_total = d2.sum() / (2 * n)
    ss_within = _within(d2, codes, k)
    ss_between = ss_total - ss_within
    if ss_within <= 0 or k < 2 or n <= k:
        return np.nan, np.nan
    return float((ss_between / (k - 1)) / (ss_within / (n - k))), float(ss_between / ss_total)


def permutation_p(observed: float, permuted: np.ndarray) -> float:
    """(1 + #{permuted >= observed}) / (1 + n): never 0 (Phipson & Smyth 2010)."""
    if np.isnan(observed):
        return np.nan
    return float((1 + np.sum(permuted >= observed - 1e-12)) / (1 + len(permuted)))


def within_blocks(
    blocks: np.ndarray, rng: np.random.Generator
) -> Callable[[np.ndarray], np.ndarray]:
    """Permutations that shuffle labels only among the rows of the same block (person):
    the exchangeable units of a paired design."""
    members = [np.flatnonzero(blocks == b) for b in np.unique(blocks)]

    def shuffle(labels: np.ndarray) -> np.ndarray:
        out = labels.copy()
        for idx in members:
            if len(idx) > 1:
                out[idx] = labels[rng.permutation(idx)]
        return out

    return shuffle


def permanova(
    D: np.ndarray,
    labels: np.ndarray,
    n_perm: int,
    shuffle: Callable[[np.ndarray], np.ndarray],
) -> dict[str, float]:
    """Pseudo-F, R^2 and permutation p-value of one grouping factor."""
    codes, k = _codes(np.asarray(labels))
    d2 = D**2
    f, r2 = pseudo_f(d2, codes, k)
    permuted = np.array([pseudo_f(d2, shuffle(codes), k)[0] for _ in range(n_perm)])
    return {"pseudo_f": f, "r2": r2, "p": permutation_p(f, permuted), "n_perm": n_perm}


def pcoa(D: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Principal coordinates of a distance matrix: (coordinates of the positive axes,
    coordinates of the negative axes). Non-Euclidean distances (Bray-Curtis) give
    negative eigenvalues; their axes enter distances with a minus sign (Anderson 2006)."""
    n = len(D)
    J = np.eye(n) - 1 / n
    G = -0.5 * J @ (D**2) @ J
    values, vectors = np.linalg.eigh(G)
    tol = 1e-10 * max(np.abs(values).max(), 1.0)
    pos, neg = values > tol, values < -tol
    return vectors[:, pos] * np.sqrt(values[pos]), vectors[:, neg] * np.sqrt(-values[neg])


def centroid_distances(D: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Distance of every row to its group centroid in principal-coordinate space."""
    codes, k = _codes(np.asarray(labels))
    pos, neg = pcoa(D)
    z2 = np.zeros(len(D))
    for g in range(k):
        idx = codes == g
        z2[idx] += ((pos[idx] - pos[idx].mean(axis=0)) ** 2).sum(axis=1)
        z2[idx] -= ((neg[idx] - neg[idx].mean(axis=0)) ** 2).sum(axis=1)
    return np.sqrt(np.clip(z2, 0, None))


def _anova_f(values: np.ndarray, codes: np.ndarray, k: int) -> float:
    n = len(values)
    means = np.array([values[codes == g].mean() for g in range(k)])
    fitted = means[codes]
    ss_between = ((fitted - values.mean()) ** 2).sum()
    ss_within = ((values - fitted) ** 2).sum()
    if ss_within <= 0 or n <= k:
        return np.nan
    return float((ss_between / (k - 1)) / (ss_within / (n - k)))


def permdisp(
    D: np.ndarray, labels: np.ndarray, n_perm: int, rng: np.random.Generator
) -> dict[str, float]:
    """F of a one-way ANOVA on the distances to the group centroids; p from permuting
    the residuals of the group means (Anderson 2006; as vegan's permutest.betadisper).
    With Euclidean distances on one variable the F equals Levene's test (mean-centred)."""
    codes, k = _codes(np.asarray(labels))
    z = centroid_distances(D, labels)
    f = _anova_f(z, codes, k)
    means = np.array([z[codes == g].mean() for g in range(k)])
    residuals = z - means[codes]
    permuted = np.array([_anova_f(rng.permutation(residuals), codes, k) for _ in range(n_perm)])
    levels = np.unique(np.asarray(labels))
    spread = {str(levels[g]): float(z[codes == g].mean()) for g in range(k)}
    return {"f": f, "p": permutation_p(f, permuted), "n_perm": n_perm, "mean_distance": spread}
