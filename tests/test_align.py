"""Tests for Procrustes alignment options (centring, scaling, validation, disparity)."""

import numpy as np
import pytest

from ml_xray.embed.align import orthogonal_procrustes, procrustes_disparity


def _rotation(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@pytest.fixture
def source():
    return np.random.default_rng(1).normal(size=(80, 3))


def test_defaults_unchanged_pure_rotation(source):
    target = source @ _rotation(0.4)
    aligned, r = orthogonal_procrustes(source, target)
    assert np.allclose(aligned, target, atol=1e-8)
    assert np.allclose(r @ r.T, np.eye(3), atol=1e-10)


def test_translation_needs_center(source):
    target = source @ _rotation(0.9) + np.array([5.0, -3.0, 10.0])
    plain, _ = orthogonal_procrustes(source, target)
    assert not np.allclose(plain, target, atol=1e-3)
    aligned, r = orthogonal_procrustes(source, target, center=True)
    assert np.allclose(aligned, target, atol=1e-8)
    assert np.allclose(r, _rotation(0.9), atol=1e-8)


def test_scale_and_translation_recovered(source):
    target = 2.5 * (source @ _rotation(-1.1)) + 7.0
    aligned, _ = orthogonal_procrustes(source, target, center=True, scale=True)
    assert np.allclose(aligned, target, atol=1e-8)
    # Without scale the fit cannot be exact.
    unscaled, _ = orthogonal_procrustes(source, target, center=True)
    assert not np.allclose(unscaled, target, atol=1e-3)


def test_scale_with_proper_rotation_only(source):
    reflect = np.diag([1.0, 1.0, -1.0])
    target = 0.5 * (source @ reflect)
    aligned, r = orthogonal_procrustes(
        source, target, allow_reflection=False, center=True, scale=True
    )
    assert np.isclose(np.linalg.det(r), 1.0)
    # Best proper rotation can't reproduce a reflection, but must stay a valid,
    # non-negative-scale fit no worse than mapping everything to the mean.
    resid = np.sum((aligned - target) ** 2)
    assert resid < np.sum((target - target.mean(0)) ** 2)


def test_dimension_mismatch_padded():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(30, 2))
    b = np.hstack([a, np.zeros((30, 1))]) @ _rotation(0.3) * 3.0
    aligned, r = orthogonal_procrustes(a, b, center=True, scale=True)
    assert aligned.shape == (30, 3) and r.shape == (3, 3)
    assert np.allclose(aligned, b, atol=1e-8)


def test_zero_source_scale_is_zero():
    a = np.zeros((10, 2))
    b = np.random.default_rng(3).normal(size=(10, 2))
    aligned, _ = orthogonal_procrustes(a, b, center=True, scale=True)
    assert np.allclose(aligned, b.mean(axis=0))


@pytest.mark.parametrize(
    "a, b, msg",
    [
        (np.ones((5, 2)), np.ones((4, 2)), "row-aligned"),
        (np.ones(5), np.ones((5, 2)), "2-D"),
        (np.ones((0, 2)), np.ones((0, 2)), "at least one row"),
        (np.array([[1.0, np.nan]]), np.ones((1, 2)), "NaN"),
        (np.ones((1, 2)), np.array([[np.inf, 1.0]]), "NaN or infinite"),
    ],
)
def test_validation(a, b, msg):
    with pytest.raises(ValueError, match=msg):
        orthogonal_procrustes(a, b)


def test_disparity_zero_for_similarity_transform(source):
    target = 3.0 * (source @ _rotation(2.0)) - 4.0
    assert procrustes_disparity(source, target) == pytest.approx(0.0, abs=1e-12)


def test_disparity_near_one_for_unrelated(source):
    other = np.random.default_rng(99).normal(size=source.shape)
    d = procrustes_disparity(source, other)
    assert 0.8 < d <= 1.0


def test_disparity_monotone_in_noise(source):
    rng = np.random.default_rng(5)
    noise = rng.normal(size=source.shape)
    ds = [
        procrustes_disparity(source, source @ _rotation(0.5) + k * noise) for k in (0.1, 0.5, 2.0)
    ]
    assert ds[0] < ds[1] < ds[2] < 1.0


def test_disparity_constant_target():
    a = np.random.default_rng(4).normal(size=(6, 2))
    assert procrustes_disparity(np.zeros((6, 2)), np.ones((6, 2))) == 0.0
    assert procrustes_disparity(a, np.ones((6, 2)), center=False) == float("inf")
