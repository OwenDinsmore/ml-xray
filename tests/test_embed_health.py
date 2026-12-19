"""Tests for single-space embedding health checks: each planted defect is found
(and only that one), clean isotropic data passes, stats match brute-force
definitions, and the ``embed-health`` CLI gates and serializes."""

from __future__ import annotations

import json

import numpy as np
import pytest

from ml_xray.cli import main
from ml_xray.embed import EmbeddingHealth
from ml_xray.embed.health import effective_rank, mean_pairwise_cosine
from ml_xray.lint import Severity


def _clean(n=600, d=32, seed=0):
    return np.random.default_rng(seed).normal(size=(n, d))


def _checks(report):
    return {f.check for f in report.findings}


def _finding(report, check):
    hits = [f for f in report.findings if f.check == check]
    assert hits, f"no {check} finding in {_checks(report)}"
    return hits[0]


def test_clean_isotropic_space_has_no_findings():
    report = EmbeddingHealth().fit(_clean()).report()
    assert report.findings == []
    assert report
    assert report.stats["effective_rank_ratio"] > 0.9
    assert abs(report.stats["mean_cosine"]) < 0.05
    assert report.stats["hubness_skew"] < 1.0


def test_unit_normalized_clean_space_passes():
    x = _clean()
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    report = EmbeddingHealth().fit(x).report()
    assert report.findings == []
    assert report.stats["unit_normalized"] is True


def test_non_finite_rows_are_error_and_excluded():
    x = _clean()
    x[[3, 77], 5] = np.nan
    x[100, 0] = np.inf
    report = EmbeddingHealth().fit(x).report()
    f = _finding(report, "non_finite")
    assert f.severity == Severity.ERROR
    assert sorted(f.rows) == [3, 77, 100]
    assert not report  # ERROR -> falsy
    # Other statistics are still computed on the finite rows.
    assert np.isfinite(report.stats["effective_rank"])
    assert np.isfinite(report.stats["hubness_skew"])
    assert _checks(report) == {"non_finite"}


def test_zero_vectors_warn_then_error():
    x = _clean()
    x[[10, 20]] = 0.0
    report = EmbeddingHealth().fit(x).report()
    f = _finding(report, "zero_vectors")
    assert f.severity == Severity.WARN and sorted(f.rows) == [10, 20]
    # Zero rows are excluded from cosine hubness rather than crashing it.
    assert 10 not in report.hubness_rows.tolist()

    x[:80] = 0.0  # >10% zero rows
    report = EmbeddingHealth().fit(x).report()
    assert _finding(report, "zero_vectors").severity == Severity.ERROR


def test_duplicate_vectors_grouped_and_counted():
    x = _clean()
    x[[1, 2, 3]] = x[0]  # one group of 4
    x[50] = x[49]  # one group of 2
    x[60] = -0.0 * x[60]  # -0.0 vs 0.0 must not matter
    x[61] = 0.0 * x[61]
    report = EmbeddingHealth().fit(x).report()
    f = _finding(report, "duplicate_vectors")
    assert f.detail["n_groups"] == 3  # incl. the two zero rows
    assert f.detail["n_redundant_rows"] == 5
    assert f.detail["largest_group"] == 4
    assert f.rows[:4] == [0, 1, 2, 3]  # largest group listed first
    assert report.stats["duplicate_rows"] == 5


def test_many_duplicates_escalate_to_warn():
    x = _clean()
    x[:20] = x[0]  # fallback vector returned for 20 inputs
    report = EmbeddingHealth().fit(x).report()
    assert _finding(report, "duplicate_vectors").severity == Severity.WARN


def test_duplicates_do_not_break_hubness_self_removal():
    x = _clean(n=200)
    x[:30] = x[0]  # more identical rows than k: self may fall outside the k+1 list
    report = EmbeddingHealth(k=5).fit(x).report()
    occ = report.k_occurrence
    assert occ.sum() == 5 * occ.size  # every row contributes exactly k neighbors
    assert np.isfinite(report.stats["hubness_skew"])


def test_dead_dimensions_found():
    x = _clean(d=40)
    x[:, [7, 8, 9, 30]] = 0.25
    report = EmbeddingHealth().fit(x).report()
    f = _finding(report, "dead_dimensions")
    assert f.detail["dims"] == [7, 8, 9, 30]
    assert f.severity == Severity.WARN  # 4/40 = 10%


def test_norm_outliers_robust_z():
    x = _clean(d=64)
    x[5] *= 12.0
    x[6] *= 0.02
    report = EmbeddingHealth().fit(x).report()
    f = _finding(report, "norm_outliers")
    assert f.detail["mode"] == "robust_z"
    assert sorted(f.rows) == [5, 6]
    assert f.rows[0] == 5  # most extreme first


def test_partially_normalized_space_flagged():
    x = _clean()
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    x[[11, 12]] *= 3.0  # rows that skipped normalization
    report = EmbeddingHealth().fit(x).report()
    f = _finding(report, "norm_outliers")
    assert f.detail["mode"] == "not_unit_norm"
    assert sorted(f.rows) == [11, 12]
    assert report.stats["unit_normalized"] is False


def test_anisotropic_cone_flagged_and_centering_fixes_it():
    x = _clean(d=64) + 2.5
    report = EmbeddingHealth().fit(x).report()
    f = _finding(report, "anisotropy")
    assert f.detail["mean_cosine"] > 0.8
    centered = EmbeddingHealth().fit(x - x.mean(axis=0)).report()
    assert "anisotropy" not in _checks(centered)


def test_dimensional_collapse_and_dominant_direction():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(800, 3)) * np.array([6.0, 1.0, 1.0])
    x = z @ rng.normal(size=(3, 128)) + 0.01 * rng.normal(size=(800, 128))
    report = EmbeddingHealth().fit(x).report()
    collapse = _finding(report, "dimensional_collapse")
    assert collapse.detail["ratio"] < 0.1
    assert collapse.detail["dims_for_90pct_variance"] <= 3
    assert "dominant_direction" in _checks(report)


def test_effective_rank_matches_definition():
    # r equal singular values -> effective rank r.
    rng = np.random.default_rng(2)
    q, _ = np.linalg.qr(rng.normal(size=(50, 50)))
    x = q[:, :5] * 3.0  # five orthogonal columns, equal norms
    assert effective_rank(x, center=False) == pytest.approx(5.0, rel=1e-6)
    # And against an explicit SVD on random data.
    y = rng.normal(size=(40, 12)) @ np.diag(np.linspace(0.1, 3, 12))
    s = np.linalg.svd(y - y.mean(axis=0), compute_uv=False)
    p = s / s.sum()
    assert effective_rank(y) == pytest.approx(float(np.exp(-(p * np.log(p)).sum())), rel=1e-8)


def test_mean_pairwise_cosine_matches_brute_force():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(60, 7)) + 0.7
    x[4] = 0.0  # ignored
    keep = np.linalg.norm(x, axis=1) > 0
    u = x[keep] / np.linalg.norm(x[keep], axis=1, keepdims=True)
    sims = u @ u.T
    n = u.shape[0]
    brute = (sims.sum() - np.trace(sims)) / (n * (n - 1))
    assert mean_pairwise_cosine(x) == pytest.approx(brute, rel=1e-10)


def test_hubness_planted_hub_found_with_ids():
    # Euclidean k-NN in high dimension: points near the data mean are hubs.
    rng = np.random.default_rng(4)
    x = rng.normal(size=(1000, 200))
    x[0] = x.mean(axis=0)
    ids = [f"doc-{i}" for i in range(1000)]
    report = EmbeddingHealth(metric="euclidean").fit(x, ids=ids).report()
    f = _finding(report, "hubness")
    assert f.severity == Severity.WARN
    assert f.rows[0] == 0
    assert report.hubs[0] == "doc-0"
    assert f.detail["ids"][0] == "doc-0"
    assert report.stats["antihub_fraction"] > 0.1
    assert len(report.antihubs) == int(round(report.stats["antihub_fraction"] * 1000))
    # k-occurrence matches a brute-force k-NN count.
    d2 = ((x[:, None, :] - x[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    nn = np.argsort(d2, axis=1)[:, :10]
    assert np.array_equal(np.bincount(nn.ravel(), minlength=1000), report.k_occurrence)


def test_hubness_sampling_is_seeded():
    x = _clean(n=900)
    r1 = EmbeddingHealth(max_points=300, seed=7).fit(x).report()
    r2 = EmbeddingHealth(max_points=300, seed=7).fit(x).report()
    assert r1.hubness_rows.size == 300 and r1.stats["hubness_sampled"] is True
    assert np.array_equal(r1.hubness_rows, r2.hubness_rows)
    assert np.array_equal(r1.k_occurrence, r2.k_occurrence)


def test_to_dict_is_json_safe_and_summary_readable():
    x = _clean()
    x[0, 0] = np.nan
    x[[1, 2]] = x[3]
    ids = np.arange(600) + 1000  # numpy ints must serialize
    report = EmbeddingHealth().fit(x, ids=ids).report()
    payload = json.loads(json.dumps(report.to_dict()))
    assert payload["passed"] is False
    assert payload["counts"]["ERROR"] == 1
    assert payload["findings"][0]["check"] == "non_finite"  # most severe first
    assert payload["findings"][0]["detail"]["ids"] == [1000]
    text = report.summary()
    assert "FAIL" in text and "non_finite" in text


def test_tiny_and_degenerate_inputs():
    report = EmbeddingHealth().fit(np.ones((2, 3))).report()
    assert np.isnan(report.stats["hubness_skew"])  # < 3 rows: skipped, no crash
    assert "duplicate_vectors" in _checks(report)
    report = EmbeddingHealth(k=50).fit(_clean(n=20, d=4)).report()
    assert report.k == 19  # capped at n - 1


@pytest.mark.parametrize(
    "kwargs",
    [{"metric": "manhattan"}, {"k": 0}, {"max_points": 1}],
)
def test_bad_parameters_raise(kwargs):
    with pytest.raises(ValueError):
        EmbeddingHealth(**kwargs)


def test_bad_inputs_raise():
    with pytest.raises(ValueError, match="2-D"):
        EmbeddingHealth().fit(np.zeros(5))
    with pytest.raises(ValueError, match="ids"):
        EmbeddingHealth().fit(_clean(n=10), ids=[1, 2])
    with pytest.raises(RuntimeError):
        EmbeddingHealth().report()


def test_cli_embed_health_gate_and_json(tmp_path, capsys):
    clean = tmp_path / "clean.npy"
    np.save(clean, _clean())
    assert main(["embed-health", str(clean), "--fail-on", "warn"]) == 0
    assert "PASS" in capsys.readouterr().out

    bad = _clean()
    bad[0, 0] = np.nan
    bad_path = tmp_path / "bad.npy"
    np.save(bad_path, bad)
    out_json = tmp_path / "health.json"
    code = main(["embed-health", str(bad_path), "--fail-on", "error", "--json", str(out_json)])
    assert code == 1
    payload = json.loads(out_json.read_text())
    assert payload["findings"][0]["check"] == "non_finite"

    capsys.readouterr()
    assert main(["embed-health", str(bad_path), "--json", "-"]) == 0  # no gate -> 0
    assert json.loads(capsys.readouterr().out)["passed"] is False


def test_cli_embed_health_ids_and_errors(tmp_path, capsys):
    path = tmp_path / "e.npy"
    np.save(path, _clean(n=50))
    ids = tmp_path / "ids.txt"
    ids.write_text("\n".join(f"item{i}" for i in range(49)))  # one short
    assert main(["embed-health", str(path), "--ids", str(ids)]) == 2
    assert "ids" in capsys.readouterr().err
    assert main(["embed-health", str(tmp_path / "missing.npy")]) == 2
