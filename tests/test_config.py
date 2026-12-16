"""Tests for JSON problem and optimiser configuration loading."""
import json

import pytest

from path_optimizer import config

# ── Bundled presets ──────────────────────────────────────────────────────────

def test_bundled_configs_lists_mbb_fibre_files():
    names = config.bundled_configs()
    assert "mbb_fibre_problem.json" in names
    assert "mbb_fibre_optimizer.json" in names


def test_load_bundled_mbb_fibre_problem():
    prob = config.load_problem("mbb_fibre")
    assert prob.lx == pytest.approx(0.100)
    assert prob.ly == pytest.approx(0.025)
    assert prob.thickness == pytest.approx(10e-3)
    assert prob.load == pytest.approx(1.0e3)
    assert prob.lamina.E1 == pytest.approx(140.0e9)
    assert prob.lamina.E2 == pytest.approx(10.0e9)
    assert prob.lamina.G12 == pytest.approx(5.0e9)
    assert prob.lamina.nu12 == pytest.approx(0.30)
    assert prob.matrix is None
    assert prob.volume_fraction == pytest.approx(0.4)

    # Full filename and stem resolve to the exact same specification.
    assert config.load_problem("mbb_fibre_problem.json") == prob
    assert config.load_problem("mbb_fibre_problem") == prob


def test_load_bundled_mbb_fibre_optimizer():
    opt = config.load_optimizer("mbb_fibre")
    assert opt.nx == 200
    assert opt.ny == 50
    assert opt.rho_bounds == (1e-3, 1.0)
    assert opt.filter_radius is None
    assert opt.filter_radius_elements == pytest.approx(3.5)
    assert opt.max_iter == 150
    assert opt.e_min == pytest.approx(1e-9)
    assert opt.sgn_beta == pytest.approx(2.0)
    assert opt.weights == config.RegulariserWeights(ud=0.5, mag=0.5, smooth=0.0)
    assert set(opt.continuations) == {"penalty", "beta"}
    assert opt.continuations["penalty"] == config.ContinuationSpec(
        initial=1.0, final=3.0, update_every=40, step=0.5
    )
    assert opt.continuations["beta"] == config.ContinuationSpec(
        initial=1.0, final=8.0, update_every=40, step=2.0
    )

    assert config.load_optimizer("mbb_fibre_optimizer.json") == opt
    assert config.load_optimizer("mbb_fibre_optimizer") == opt


def test_resolve_filter_radius_from_elements_and_absolute():
    prob = config.load_problem("mbb_fibre")
    opt = config.load_optimizer("mbb_fibre")
    expected = 3.5 * (0.100 / 200)
    assert opt.resolve_filter_radius(prob) == pytest.approx(expected)
    assert opt.resolve_filter_radius(0.100) == pytest.approx(expected)

    abs_opt = config.OptimizerConfig(
        nx=200,
        ny=50,
        rho_bounds=(1e-3, 1.0),
        max_iter=100,
        e_min=1e-9,
        sgn_beta=2.0,
        weights=config.RegulariserWeights(ud=0.5, mag=0.5, smooth=0.0),
        continuations={},
        filter_radius=0.002,
    )
    assert abs_opt.resolve_filter_radius(prob) == pytest.approx(0.002)


# ── Custom files & round-tripping ────────────────────────────────────────────

def test_problem_save_and_reload_roundtrip_with_matrix(tmp_path):
    original = config.ProblemConfig(
        lx=0.2,
        ly=0.05,
        thickness=0.005,
        load=500.0,
        lamina=config.LaminaSpec(E1=120e9, E2=8e9, G12=4e9, nu12=0.28),
        matrix=config.PolymerSpec(E=2.0e9, nu=0.40),
        volume_fraction=0.35,
    )
    path = original.save(tmp_path / "custom_problem.json")
    assert config.load_problem(path) == original
    assert config.load_problem(str(path)) == original


def test_optimizer_save_and_reload_roundtrip_absolute_radius(tmp_path):
    original = config.OptimizerConfig(
        nx=100,
        ny=25,
        rho_bounds=(1e-4, 1.0),
        max_iter=80,
        e_min=1e-8,
        sgn_beta=3.0,
        weights=config.RegulariserWeights(ud=0.4, mag=0.6, smooth=0.1),
        continuations={
            "penalty": config.ContinuationSpec(1.0, 3.0, update_every=20, step=0.5),
        },
        filter_radius=0.004,
    )
    path = original.save(tmp_path / "custom_optimizer.json")
    assert config.load_optimizer(path) == original


def test_missing_explicit_path_does_not_fall_back_to_bundled(tmp_path):
    missing = tmp_path / "mbb_fibre_problem.json"
    with pytest.raises(FileNotFoundError, match="not found"):
        config.load_problem(missing)


# ── Validation ───────────────────────────────────────────────────────────────

def test_problem_rejects_unknown_and_missing_keys(tmp_path):
    data = config.load_problem("mbb_fibre").to_dict()
    data["extra_typo"] = 123
    bad = tmp_path / "bad_problem.json"
    bad.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown key"):
        config.load_problem(bad)

    del data["extra_typo"]
    del data["volume_fraction"]
    bad.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required key"):
        config.load_problem(bad)


def test_optimizer_rejects_both_or_neither_filter_radius(tmp_path):
    data = config.load_optimizer("mbb_fibre").to_dict()
    data["filter_radius"] = 0.002
    bad = tmp_path / "both_radii.json"
    bad.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly one"):
        config.load_optimizer(bad)

    del data["filter_radius"]
    del data["filter_radius_elements"]
    bad.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly one"):
        config.load_optimizer(bad)


def test_optimizer_rejects_bool_as_number(tmp_path):
    data = config.load_optimizer("mbb_fibre").to_dict()
    data["max_iter"] = True
    bad = tmp_path / "bool_iter.json"
    bad.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="integer"):
        config.load_optimizer(bad)


# ── Runtime builders (need feax) ─────────────────────────────────────────────

def test_runtime_builders_match_package_types():
    pytest.importorskip("feax")
    from path_optimizer import Continuation, Lamina, Polymer

    prob = config.load_problem("mbb_fibre")
    lamina = prob.to_lamina()
    assert isinstance(lamina, Lamina)
    assert lamina.E1 == pytest.approx(140.0e9)
    assert prob.to_matrix() is None

    with_matrix = config.ProblemConfig(
        lx=prob.lx,
        ly=prob.ly,
        thickness=prob.thickness,
        load=prob.load,
        lamina=prob.lamina,
        matrix=config.PolymerSpec(E=2.0e9, nu=0.40),
        volume_fraction=prob.volume_fraction,
    )
    poly = with_matrix.to_matrix()
    assert isinstance(poly, Polymer)
    assert poly.E == pytest.approx(2.0e9)

    opt = config.load_optimizer("mbb_fibre")
    conts = opt.to_continuations()
    assert set(conts) == {"penalty", "beta"}
    assert all(isinstance(c, Continuation) for c in conts.values())
