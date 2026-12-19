"""Tests for optional-dependency helpers and viz backend selection."""

from __future__ import annotations

import pytest

from ml_xray import _optional, _viz

MISSING = "ml_xray_definitely_not_installed_pkg"


def _fake_import(missing: set[str]):
    real = _optional.importlib.import_module

    def fake(name, *args, **kwargs):
        if name in missing or name.split(".", 1)[0] in missing:
            raise ModuleNotFoundError(f"No module named {name!r}")
        return real(name, *args, **kwargs)

    return fake


def test_have_module_true_and_false():
    assert _optional.have_module("numpy") is True
    assert _optional.have_module(MISSING) is False


def test_optional_import_returns_module_or_none():
    import numpy

    assert _optional.optional_import("numpy") is numpy
    assert _optional.optional_import(MISSING) is None


def test_require_extra_returns_module_when_installed():
    import json

    assert _optional.require_extra("json") is json


@pytest.mark.parametrize(
    "module, extra",
    [
        ("umap", "embeddings"),
        ("riskplot", "viz"),
        ("plotly", "viz"),
        ("matplotlib", "viz"),
        ("cleanlab", "noise"),
        ("matplotlib.pyplot", "viz"),
        ("umap.umap_", "embeddings"),
        (MISSING, "all"),
    ],
)
def test_require_extra_names_correct_extra(monkeypatch, module, extra):
    top = module.split(".", 1)[0]
    monkeypatch.setattr(_optional.importlib, "import_module", _fake_import({top}))
    with pytest.raises(ImportError) as info:
        _optional.require_extra(module)
    msg = str(info.value)
    assert f"'{module}'" in msg
    assert f'pip install "ml-xray[{extra}]"' in msg
    assert isinstance(info.value.__cause__, ImportError)


def test_require_extra_explicit_extra_wins(monkeypatch):
    monkeypatch.setattr(_optional.importlib, "import_module", _fake_import({"umap"}))
    with pytest.raises(ImportError, match=r"ml-xray\[custom\]"):
        _optional.require_extra("umap", "custom")


def _only(available: set[str]):
    return lambda name: name in available


def test_select_backend_default_preference(monkeypatch):
    monkeypatch.setattr(_viz, "have_module", _only({"riskplot", "plotly", "matplotlib"}))
    assert _viz.select_backend() == "riskplot"
    monkeypatch.setattr(_viz, "have_module", _only({"plotly", "matplotlib"}))
    assert _viz.select_backend() == "plotly"
    monkeypatch.setattr(_viz, "have_module", _only({"matplotlib"}))
    assert _viz.select_backend() == "matplotlib"


def test_select_backend_none_available(monkeypatch):
    monkeypatch.setattr(_viz, "have_module", _only(set()))
    assert _viz.select_backend() is None
    assert _viz.select_backend(prefer="plotly") is None


def test_select_backend_prefer_and_fallback(monkeypatch):
    monkeypatch.setattr(_viz, "have_module", _only({"riskplot", "matplotlib"}))
    assert _viz.select_backend(prefer="matplotlib") == "matplotlib"
    # Preferred backend missing -> fall back to the default order.
    assert _viz.select_backend(prefer="plotly") == "riskplot"


def test_select_backend_does_not_mutate_preference(monkeypatch):
    monkeypatch.setattr(_viz, "have_module", _only({"riskplot", "plotly", "matplotlib"}))
    _viz.select_backend(prefer="matplotlib")
    assert _viz._PREFERENCE == ("riskplot", "plotly", "matplotlib")
    assert _viz.select_backend() == "riskplot"


@pytest.mark.parametrize("bad", ["plotyl", "seaborn", "Plotly", ""])
def test_select_backend_rejects_unknown_prefer(bad):
    with pytest.raises(ValueError, match="unknown viz backend"):
        _viz.select_backend(prefer=bad)
