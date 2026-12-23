"""PERMANOVA / PERMDISP against closed-form one-dimensional equivalents."""

import numpy as np
from scipy import stats

from breathlab.stats.multivariate import (
    centroid_distances,
    distance_matrix,
    permanova,
    permdisp,
    within_blocks,
)


def sample(seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = np.repeat(["a", "b", "c"], [8, 11, 9])
    x = (
        rng.normal(size=len(labels))
        + (labels == "b") * 0.8
        + (labels == "c") * 2.0 * rng.normal(size=len(labels))
    )
    return x.reshape(-1, 1), labels


def test_permanova_on_one_variable_is_the_anova_f() -> None:
    X, labels = sample()
    rng = np.random.default_rng(0)
    out = permanova(distance_matrix(X, "euclidean"), labels, 199, rng.permutation)
    groups = [X[labels == g, 0] for g in "abc"]
    assert np.isclose(out["pseudo_f"], stats.f_oneway(*groups).statistic)
    assert 1 / 200 <= out["p"] <= 1
    assert 0 < out["r2"] < 1


def test_permdisp_on_one_variable_is_levenes_test() -> None:
    X, labels = sample(2)
    out = permdisp(distance_matrix(X, "euclidean"), labels, 199, np.random.default_rng(0))
    groups = [X[labels == g, 0] for g in "abc"]
    assert np.isclose(out["f"], stats.levene(*groups, center="mean").statistic)
    assert set(out["mean_distance"]) == {"a", "b", "c"}


def test_centroid_distances_match_euclidean_geometry_in_several_dimensions() -> None:
    rng = np.random.default_rng(3)
    X = rng.normal(size=(12, 4))
    labels = np.repeat(["a", "b"], 6)
    z = centroid_distances(distance_matrix(X, "euclidean"), labels)
    expected = np.concatenate(
        [np.linalg.norm(X[labels == g] - X[labels == g].mean(axis=0), axis=1) for g in "ab"]
    )
    assert np.allclose(z, expected)


def test_braycurtis_runs_with_negative_eigenvalues() -> None:
    rng = np.random.default_rng(4)
    X = rng.gamma(2.0, size=(20, 6))
    labels = np.repeat(["a", "b"], 10)
    D = distance_matrix(X, "braycurtis")
    assert np.isfinite(permdisp(D, labels, 99, rng)["f"])
    assert np.isfinite(permanova(D, labels, 99, rng.permutation)["pseudo_f"])


def test_null_p_values_are_roughly_uniform_and_detect_a_shift() -> None:
    rng = np.random.default_rng(5)
    labels = np.repeat(["a", "b"], 10)
    ps = []
    for _ in range(60):
        X = rng.normal(size=(20, 5))
        ps.append(permanova(distance_matrix(X, "euclidean"), labels, 99, rng.permutation)["p"])
    assert 0.03 < np.mean(np.array(ps) < 0.2) < 0.4  # about 20 % below 0.2
    X = rng.normal(size=(20, 5)) + (labels == "b")[:, None] * 1.5
    assert permanova(distance_matrix(X, "euclidean"), labels, 199, rng.permutation)["p"] < 0.01


def test_within_block_permutations_keep_each_person_complete() -> None:
    blocks = np.repeat(np.arange(6), 2)
    labels = np.tile([0, 1], 6)
    shuffle = within_blocks(blocks, np.random.default_rng(0))
    for _ in range(20):
        out = shuffle(labels)
        assert all(sorted(out[blocks == b]) == [0, 1] for b in range(6))
