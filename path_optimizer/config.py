"""JSON configuration loaders for optimisation problems and solver settings.

Specifications are split into two independent JSON files so that a concrete
physical problem (domain size, load, material, volume fraction) can be paired
with different optimiser settings (mesh resolution, filter radius, iterations,
regulariser weights, continuation schedules) — and vice versa.

Bundled presets live in ``path_optimizer/configs/`` and are installed as part
of the package so notebooks running on Colab can load them by name without
cloning the repository.  Any local file path can be passed instead to override
a preset::

    from path_optimizer import config

    problem = config.load_problem("mbb_fibre")
    opt = config.load_optimizer("mbb_fibre")

    # Or load custom JSON files from disk:
    problem = config.load_problem("/path/to/my_problem.json")
    opt = config.load_optimizer("/path/to/my_optimizer.json")

Every physical quantity uses SI units (metres, newtons, pascals).  Unknown keys
and missing required keys are rejected explicitly rather than silently ignored
or filled with defaults.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from feax.gene.optimizer import Continuation

    from path_optimizer.materials import Lamina, Polymer

__all__ = [
    "LaminaSpec",
    "PolymerSpec",
    "ProblemConfig",
    "ContinuationSpec",
    "RegulariserWeights",
    "OptimizerConfig",
    "bundled_configs",
    "load_problem",
    "load_optimizer",
]


# ── Helpers ──────────────────────────────────────────────────────────────────

def _require_mapping(data: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(data, Mapping):
        raise ValueError(f"{context} must be a JSON object, got {type(data).__name__}")
    return data


def _check_keys(
    mapping: Mapping[str, Any],
    *,
    required: set[str],
    optional: set[str] = frozenset(),
    context: str,
) -> None:
    keys = set(mapping.keys())
    missing = sorted(required - keys)
    if missing:
        raise ValueError(f"{context}: missing required key(s): {', '.join(missing)}")
    unknown = sorted(keys - (required | optional))
    if unknown:
        raise ValueError(f"{context}: unknown key(s): {', '.join(unknown)}")


def _as_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    return float(value)


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    return int(value)


def _configs_dir():
    return resources.files("path_optimizer").joinpath("configs")


def bundled_configs() -> list[str]:
    """Names of the JSON configuration files bundled in the package."""
    root = _configs_dir()
    return sorted(entry.name for entry in root.iterdir() if entry.name.endswith(".json"))


def _read_json(source: str | Path, *, suffix: str) -> tuple[dict[str, Any], str]:
    """Load JSON from a filesystem path or a bundled preset name.

    Resolution order:
    1. An existing file on disk at ``source``.
    2. If ``source`` is a bare name (no directory components), a bundled file
       in ``path_optimizer/configs/`` matching ``source``, ``{source}.json``,
       or ``{source}_{suffix}.json``.
    """
    path = Path(source)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8")), str(path)

    # Only fall back to bundled presets for bare names, never explicit paths.
    if isinstance(source, str) and path.parent == Path(".") and not path.is_absolute():
        candidates = [source]
        if not source.endswith(".json"):
            candidates.append(f"{source}.json")
            if not source.endswith(f"_{suffix}"):
                candidates.append(f"{source}_{suffix}.json")

        root = _configs_dir()
        for name in candidates:
            resource = root.joinpath(name)
            if resource.is_file():
                return json.loads(resource.read_text(encoding="utf-8")), f"bundled:{name}"

    available = ", ".join(bundled_configs())
    raise FileNotFoundError(
        f"config {source!r} not found as a local file or bundled preset "
        f"(bundled: {available})"
    )


# ── Problem specification ────────────────────────────────────────────────────

@dataclass(frozen=True)
class LaminaSpec:
    """Orthotropic lamina properties loaded from a problem JSON file."""

    E1: float
    E2: float
    G12: float
    nu12: float
    G13: float | None = None
    G23: float | None = None
    alpha_1: float = 0.0
    alpha_2: float = 0.0
    thickness: float | None = None

    def __post_init__(self):
        for name, val in (("E1", self.E1), ("E2", self.E2), ("G12", self.G12)):
            if val <= 0.0:
                raise ValueError(f"lamina.{name} must be positive, got {val}")
        if (self.G13 is None) != (self.G23 is None):
            raise ValueError("lamina: give both G13 and G23 or neither")
        if self.G13 is not None and (self.G13 <= 0.0 or self.G23 <= 0.0):
            raise ValueError("lamina: G13 and G23 must be positive")
        if self.thickness is not None and self.thickness <= 0.0:
            raise ValueError(f"lamina.thickness must be positive, got {self.thickness}")

    def to_lamina(self) -> Lamina:
        """Build a :class:`path_optimizer.materials.Lamina` instance."""
        from path_optimizer.materials import Lamina

        return Lamina(
            E1=self.E1,
            E2=self.E2,
            G12=self.G12,
            nu12=self.nu12,
            G13=self.G13,
            G23=self.G23,
            alpha_1=self.alpha_1,
            alpha_2=self.alpha_2,
            thickness=self.thickness,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "E1": self.E1,
            "E2": self.E2,
            "G12": self.G12,
            "nu12": self.nu12,
        }
        if self.G13 is not None:
            out["G13"] = self.G13
            out["G23"] = self.G23
        if self.alpha_1 != 0.0:
            out["alpha_1"] = self.alpha_1
        if self.alpha_2 != 0.0:
            out["alpha_2"] = self.alpha_2
        if self.thickness is not None:
            out["thickness"] = self.thickness
        return out


@dataclass(frozen=True)
class PolymerSpec:
    """Isotropic matrix material loaded from a problem JSON file."""

    E: float
    nu: float
    alpha: float = 0.0
    shear_modulus: float | None = None

    def __post_init__(self):
        if self.E <= 0.0:
            raise ValueError(f"matrix.E must be positive, got {self.E}")
        if self.shear_modulus is not None and self.shear_modulus <= 0.0:
            raise ValueError(
                f"matrix.shear_modulus must be positive, got {self.shear_modulus}"
            )

    def to_polymer(self) -> Polymer:
        """Build a :class:`path_optimizer.materials.Polymer` instance."""
        from path_optimizer.materials import Polymer

        return Polymer(
            E=self.E,
            nu=self.nu,
            alpha=self.alpha,
            shear_modulus=self.shear_modulus,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"E": self.E, "nu": self.nu}
        if self.alpha != 0.0:
            out["alpha"] = self.alpha
        if self.shear_modulus is not None:
            out["shear_modulus"] = self.shear_modulus
        return out


@dataclass(frozen=True)
class ProblemConfig:
    """Concrete physical specification of a 2D fibre-optimisation problem.

    Parameters
    ----------
    lx, ly : float
        Domain span and height, m.
    thickness : float
        Out-of-plane thickness, m.
    load : float
        Total applied load magnitude, N.
    lamina : LaminaSpec
        Orthotropic fibre lamina elastic constants.
    matrix : PolymerSpec or None
        Isotropic matrix filling the low-density phase, or ``None`` for void.
    volume_fraction : float
        Target material volume fraction in ``(0, 1]``.
    """

    lx: float
    ly: float
    thickness: float
    load: float
    lamina: LaminaSpec
    matrix: PolymerSpec | None
    volume_fraction: float

    def __post_init__(self):
        if self.lx <= 0.0 or self.ly <= 0.0:
            raise ValueError(f"geometry lx and ly must be positive, got ({self.lx}, {self.ly})")
        if self.thickness <= 0.0:
            raise ValueError(f"geometry.thickness must be positive, got {self.thickness}")
        if not 0.0 < self.volume_fraction <= 1.0:
            raise ValueError(
                f"volume_fraction must be in (0, 1], got {self.volume_fraction}"
            )

    def to_lamina(self) -> Lamina:
        """Build the :class:`~path_optimizer.materials.Lamina` for this problem."""
        return self.lamina.to_lamina()

    def to_matrix(self) -> Polymer | None:
        """Build the :class:`~path_optimizer.materials.Polymer`, or ``None`` for void."""
        return None if self.matrix is None else self.matrix.to_polymer()

    def to_dict(self) -> dict[str, Any]:
        """Serialise back to the JSON schema."""
        return {
            "geometry": {
                "lx": self.lx,
                "ly": self.ly,
                "thickness": self.thickness,
            },
            "load": self.load,
            "material": {
                "lamina": self.lamina.to_dict(),
                "matrix": None if self.matrix is None else self.matrix.to_dict(),
            },
            "volume_fraction": self.volume_fraction,
        }

    def save(self, path: str | Path) -> Path:
        """Write this specification to a JSON file."""
        target = Path(path)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return target


# ── Optimiser settings ───────────────────────────────────────────────────────

@dataclass(frozen=True)
class ContinuationSpec:
    """Continuation schedule for one parameter (serialisable form of ``Continuation``)."""

    initial: float
    final: float
    update_every: int
    step: float

    def __post_init__(self):
        if self.update_every <= 0:
            raise ValueError(
                f"continuation.update_every must be positive, got {self.update_every}"
            )
        if self.step == 0.0:
            raise ValueError("continuation.step must be non-zero")

    def to_continuation(self) -> Continuation:
        """Build a :class:`path_optimizer.Continuation` instance."""
        from feax.gene.optimizer import Continuation

        return Continuation(
            self.initial,
            self.final,
            update_every=self.update_every,
            step=self.step,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "initial": self.initial,
            "final": self.final,
            "update_every": self.update_every,
            "step": self.step,
        }


@dataclass(frozen=True)
class RegulariserWeights:
    """Objective weights for the orientation regularisers."""

    ud: float
    mag: float
    smooth: float

    def __post_init__(self):
        for name, val in (("ud", self.ud), ("mag", self.mag), ("smooth", self.smooth)):
            if val < 0.0:
                raise ValueError(f"weights.{name} must be non-negative, got {val}")

    def to_dict(self) -> dict[str, float]:
        return {"ud": self.ud, "mag": self.mag, "smooth": self.smooth}


@dataclass(frozen=True)
class OptimizerConfig:
    """Optimiser and discretisation settings, decoupled from the physical problem.

    Give exactly one of ``filter_radius`` (absolute length, m) or
    ``filter_radius_elements`` (multiple of the element size ``lx / nx``).
    Use :meth:`resolve_filter_radius` to obtain the physical radius in metres.
    """

    nx: int
    ny: int
    rho_bounds: tuple[float, float]
    max_iter: int
    e_min: float
    sgn_beta: float
    weights: RegulariserWeights
    continuations: dict[str, ContinuationSpec]
    filter_radius: float | None = None
    filter_radius_elements: float | None = None

    def __post_init__(self):
        if self.nx <= 0 or self.ny <= 0:
            raise ValueError(f"mesh nx and ny must be positive, got ({self.nx}, {self.ny})")
        lo, hi = self.rho_bounds
        if not (0.0 <= lo < hi <= 1.0):
            raise ValueError(
                f"rho_bounds must satisfy 0 <= lo < hi <= 1, got {self.rho_bounds}"
            )
        if self.max_iter <= 0:
            raise ValueError(f"max_iter must be positive, got {self.max_iter}")
        if not 0.0 <= self.e_min < 1.0:
            raise ValueError(f"e_min must be in [0, 1), got {self.e_min}")
        if self.sgn_beta <= 0.0:
            raise ValueError(f"sgn_beta must be positive, got {self.sgn_beta}")
        if (self.filter_radius is None) == (self.filter_radius_elements is None):
            raise ValueError(
                "specify exactly one of filter_radius or filter_radius_elements, not both"
            )
        if self.filter_radius is not None and self.filter_radius <= 0.0:
            raise ValueError(f"filter_radius must be positive, got {self.filter_radius}")
        if self.filter_radius_elements is not None and self.filter_radius_elements <= 0.0:
            raise ValueError(
                "filter_radius_elements must be positive, "
                f"got {self.filter_radius_elements}"
            )

    def resolve_filter_radius(self, problem: ProblemConfig | float) -> float:
        """Physical Helmholtz filter radius in metres.

        Parameters
        ----------
        problem : ProblemConfig or float
            The paired problem specification (or its span ``lx`` in metres).
            Only needed when ``filter_radius_elements`` is used.
        """
        if self.filter_radius is not None:
            return self.filter_radius
        lx = problem.lx if isinstance(problem, ProblemConfig) else float(problem)
        assert self.filter_radius_elements is not None
        return self.filter_radius_elements * (lx / self.nx)

    def to_continuations(self) -> dict[str, Continuation]:
        """Build the ``{name: Continuation}`` mapping expected by :func:`path_optimizer.run`."""
        return {k: spec.to_continuation() for k, spec in self.continuations.items()}

    def to_dict(self) -> dict[str, Any]:
        """Serialise back to the JSON schema."""
        out: dict[str, Any] = {
            "mesh": {"nx": self.nx, "ny": self.ny},
            "rho_bounds": [self.rho_bounds[0], self.rho_bounds[1]],
        }
        if self.filter_radius_elements is not None:
            out["filter_radius_elements"] = self.filter_radius_elements
        else:
            out["filter_radius"] = self.filter_radius
        out.update(
            {
                "max_iter": self.max_iter,
                "e_min": self.e_min,
                "sgn_beta": self.sgn_beta,
                "weights": self.weights.to_dict(),
                "continuations": {k: v.to_dict() for k, v in self.continuations.items()},
            }
        )
        return out

    def save(self, path: str | Path) -> Path:
        """Write these settings to a JSON file."""
        target = Path(path)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return target


# ── Loaders ──────────────────────────────────────────────────────────────────

def load_problem(source: str | Path = "mbb_fibre") -> ProblemConfig:
    """Load a :class:`ProblemConfig` from a JSON file or bundled preset name.

    Parameters
    ----------
    source : str or Path, default ``"mbb_fibre"``
        Path to a JSON file on disk, or the name of a bundled preset
        (``"mbb_fibre"`` or ``"mbb_fibre_problem.json"``).
    """
    raw, label = _read_json(source, suffix="problem")
    root = _require_mapping(raw, label)
    _check_keys(
        root,
        required={"geometry", "load", "material", "volume_fraction"},
        context=label,
    )

    geom = _require_mapping(root["geometry"], f"{label}: geometry")
    _check_keys(geom, required={"lx", "ly", "thickness"}, context=f"{label}: geometry")

    mat = _require_mapping(root["material"], f"{label}: material")
    _check_keys(mat, required={"lamina"}, optional={"matrix"}, context=f"{label}: material")

    lam_raw = _require_mapping(mat["lamina"], f"{label}: material.lamina")
    _check_keys(
        lam_raw,
        required={"E1", "E2", "G12", "nu12"},
        optional={"G13", "G23", "alpha_1", "alpha_2", "thickness"},
        context=f"{label}: material.lamina",
    )
    lamina = LaminaSpec(
        E1=_as_float(lam_raw["E1"], "material.lamina.E1"),
        E2=_as_float(lam_raw["E2"], "material.lamina.E2"),
        G12=_as_float(lam_raw["G12"], "material.lamina.G12"),
        nu12=_as_float(lam_raw["nu12"], "material.lamina.nu12"),
        G13=(None if lam_raw.get("G13") is None
             else _as_float(lam_raw["G13"], "material.lamina.G13")),
        G23=(None if lam_raw.get("G23") is None
             else _as_float(lam_raw["G23"], "material.lamina.G23")),
        alpha_1=_as_float(lam_raw.get("alpha_1", 0.0), "material.lamina.alpha_1"),
        alpha_2=_as_float(lam_raw.get("alpha_2", 0.0), "material.lamina.alpha_2"),
        thickness=(None if lam_raw.get("thickness") is None
                   else _as_float(lam_raw["thickness"], "material.lamina.thickness")),
    )

    matrix_raw = mat.get("matrix")
    if matrix_raw is None:
        matrix = None
    else:
        matrix_map = _require_mapping(matrix_raw, f"{label}: material.matrix")
        _check_keys(
            matrix_map,
            required={"E", "nu"},
            optional={"alpha", "shear_modulus"},
            context=f"{label}: material.matrix",
        )
        matrix = PolymerSpec(
            E=_as_float(matrix_map["E"], "material.matrix.E"),
            nu=_as_float(matrix_map["nu"], "material.matrix.nu"),
            alpha=_as_float(matrix_map.get("alpha", 0.0), "material.matrix.alpha"),
            shear_modulus=(
                None
                if matrix_map.get("shear_modulus") is None
                else _as_float(matrix_map["shear_modulus"], "material.matrix.shear_modulus")
            ),
        )

    return ProblemConfig(
        lx=_as_float(geom["lx"], "geometry.lx"),
        ly=_as_float(geom["ly"], "geometry.ly"),
        thickness=_as_float(geom["thickness"], "geometry.thickness"),
        load=_as_float(root["load"], "load"),
        lamina=lamina,
        matrix=matrix,
        volume_fraction=_as_float(root["volume_fraction"], "volume_fraction"),
    )


def load_optimizer(source: str | Path = "mbb_fibre") -> OptimizerConfig:
    """Load an :class:`OptimizerConfig` from a JSON file or bundled preset name.

    Parameters
    ----------
    source : str or Path, default ``"mbb_fibre"``
        Path to a JSON file on disk, or the name of a bundled preset
        (``"mbb_fibre"`` or ``"mbb_fibre_optimizer.json"``).
    """
    raw, label = _read_json(source, suffix="optimizer")
    root = _require_mapping(raw, label)
    _check_keys(
        root,
        required={"mesh", "rho_bounds", "max_iter", "e_min", "sgn_beta", "weights"},
        optional={"filter_radius", "filter_radius_elements", "continuations"},
        context=label,
    )

    mesh = _require_mapping(root["mesh"], f"{label}: mesh")
    _check_keys(mesh, required={"nx", "ny"}, context=f"{label}: mesh")

    bounds_raw = root["rho_bounds"]
    if not isinstance(bounds_raw, list) or len(bounds_raw) != 2:
        raise ValueError(f"{label}: rho_bounds must be a 2-element list [lo, hi]")
    rho_bounds = (
        _as_float(bounds_raw[0], "rho_bounds[0]"),
        _as_float(bounds_raw[1], "rho_bounds[1]"),
    )

    weights_raw = _require_mapping(root["weights"], f"{label}: weights")
    _check_keys(weights_raw, required={"ud", "mag", "smooth"}, context=f"{label}: weights")
    weights = RegulariserWeights(
        ud=_as_float(weights_raw["ud"], "weights.ud"),
        mag=_as_float(weights_raw["mag"], "weights.mag"),
        smooth=_as_float(weights_raw["smooth"], "weights.smooth"),
    )

    cont_raw = _require_mapping(root.get("continuations", {}), f"{label}: continuations")
    continuations: dict[str, ContinuationSpec] = {}
    for name, spec_raw in cont_raw.items():
        spec_map = _require_mapping(spec_raw, f"{label}: continuations.{name}")
        _check_keys(
            spec_map,
            required={"initial", "final", "update_every", "step"},
            context=f"{label}: continuations.{name}",
        )
        continuations[name] = ContinuationSpec(
            initial=_as_float(spec_map["initial"], f"continuations.{name}.initial"),
            final=_as_float(spec_map["final"], f"continuations.{name}.final"),
            update_every=_as_int(
                spec_map["update_every"], f"continuations.{name}.update_every"
            ),
            step=_as_float(spec_map["step"], f"continuations.{name}.step"),
        )

    filter_radius = (
        None
        if root.get("filter_radius") is None
        else _as_float(root["filter_radius"], "filter_radius")
    )
    filter_radius_elements = (
        None
        if root.get("filter_radius_elements") is None
        else _as_float(root["filter_radius_elements"], "filter_radius_elements")
    )

    return OptimizerConfig(
        nx=_as_int(mesh["nx"], "mesh.nx"),
        ny=_as_int(mesh["ny"], "mesh.ny"),
        rho_bounds=rho_bounds,
        max_iter=_as_int(root["max_iter"], "max_iter"),
        e_min=_as_float(root["e_min"], "e_min"),
        sgn_beta=_as_float(root["sgn_beta"], "sgn_beta"),
        weights=weights,
        continuations=continuations,
        filter_radius=filter_radius,
        filter_radius_elements=filter_radius_elements,
    )
