"""Numerical-scheme keys that no solver read are refused."""

import pytest

from zutil.validate import validate_zcfd_comprehensive
from zutil.validate.schemas.numerical_schemes_schemas import (
    FVCompressibleEulerNumericalScheme,
    FVCompressibleLESNumericalScheme,
    FVCompressibleRANSNumericalScheme,
    FVCompressibleViscousNumericalScheme,
    FVIncompressibleLESNumericalScheme,
    FVIncompressibleRANSNumericalScheme,
    FVIncompressibleViscousNumericalScheme,
)
from zutil.validate.schemas.retired import RETIRED_SETTINGS
from zutil.validate.tests.test_buoyancy_placement import (
    _incompressible_buoyancy_config,
)
from zutil.validate.tests.test_output_variable_names import _deck


def _compressible_deck():
    deck = _deck(volume_variables=["p"])
    deck["solver"].pop("numerical scheme", None)
    return deck


def _incompressible_deck():
    deck = _incompressible_buoyancy_config()
    deck["solver"].pop("numerical_scheme", None)
    return deck


def _errors(scheme, deck=None):
    deck = _compressible_deck() if deck is None else deck
    deck["solver"]["numerical scheme"] = {"order": "second", **scheme}
    _, nodes = validate_zcfd_comprehensive(deck)
    return [
        (n["field_path"], n["display_message"])
        for n in nodes
        if n.get("severity", "error") == "error"
    ]


def test_no_compressible_scheme_declares_the_keys():
    for scheme in (
        FVCompressibleEulerNumericalScheme,
        FVCompressibleViscousNumericalScheme,
        FVCompressibleRANSNumericalScheme,
        FVCompressibleLESNumericalScheme,
    ):
        assert "roe_entropy_fix_coefficient" not in scheme.model_fields
        assert "viscous_time_step_factor" not in scheme.model_fields


def test_no_incompressible_scheme_declares_viscous_time_step_factor():
    for scheme in (
        FVIncompressibleViscousNumericalScheme,
        FVIncompressibleRANSNumericalScheme,
        FVIncompressibleLESNumericalScheme,
    ):
        assert "viscous_time_step_factor" not in scheme.model_fields


def test_roe_entropy_fix_coefficient_points_to_entropy_fix():
    assert _errors({"roe entropy fix coefficient": 0.001}) == [
        (
            "solver.numerical_scheme.roe_entropy_fix_coefficient",
            RETIRED_SETTINGS[("numerical scheme", "roe_entropy_fix_coefficient")],
        )
    ]


@pytest.mark.parametrize("deck", [_compressible_deck, _incompressible_deck])
def test_viscous_time_step_factor_is_retired_on_every_solver(deck):
    assert _errors({"viscous time step factor": 1.0}, deck()) == [
        (
            "solver.numerical_scheme.viscous_time_step_factor",
            RETIRED_SETTINGS[("numerical scheme", "viscous_time_step_factor")],
        )
    ]
