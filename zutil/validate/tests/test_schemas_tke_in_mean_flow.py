"""turbulence.tke_in_mean_flow: the switch for -2/3 rho k in the mean-flow stress and rho k in the
total energy.

Its schema default is None, not False. SolverModelConst::setConstants reads the key only when it
is present and otherwise leaves the switch off, so a deck that never mentions it must not emit it:
every existing deck then keeps producing the same C++ dict.

The field only means something for a model with a transported k (SST, SAS, SST transition). A
Spalart-Allmaras deck that sets it would silently get nothing, so the applicability clause must
reject it.
"""

import pytest
from pydantic import ValidationError

from zutil.validate import validate_zcfd_input
from zutil.validate.error_handling import ValidationErrorHandler
from zutil.validate.schemas.equations_schemas import TurbulenceModel


def _config(solver_type, turbulence):
    return {
        "config_version": 2,
        "solver": {
            "solver_settings": {"type": solver_type},
            "equations": {"type": "rans", "turbulence": turbulence},
            "fluid_properties": {"material": "air"},
            "reference_conditions": {
                "ic_1": {
                    "temperature": 288.0,
                    "pressure": 101325.0,
                    "v": [10.0, 0.0, 0.0],
                    "reynolds_no": 1.0e6,
                },
            },
            "initialisation": {"initial_conditions": "ic_1"},
            "time_settings": {"type": "steady"},
            "convergence_control": {"cycles": 10},
            "numerical_scheme": {"order": "second"},
            "output_settings": {"solution": {}, "report": {"frequency": 10}},
        },
        "model": {
            "mesh1": {
                "mesh": "mesh1.h5",
                "boundary_conditions": {"bc_wall": {"type": "wall", "zones": [1]}},
            },
        },
    }


def _turbulence_dict(solver_type, turbulence):
    model = validate_zcfd_input(_config(solver_type, turbulence))
    return model.to_cpp_dict()["solver"]["equations"]["turbulence"]


def test_default_is_none_so_existing_decks_emit_nothing():
    assert TurbulenceModel(model="sst").tke_in_mean_flow is None
    assert "tke_in_mean_flow" not in _turbulence_dict("compressible", {"model": "sst"})


@pytest.mark.parametrize("solver_type", ["compressible", "incompressible"])
@pytest.mark.parametrize("value", [True, False])
def test_sst_round_trips_to_the_cpp_dict(solver_type, value):
    turbulence = {"model": "sst", "tke_in_mean_flow": value}
    assert _turbulence_dict(solver_type, turbulence)["tke_in_mean_flow"] is value


@pytest.mark.parametrize("model", ["sas", "sst-transition"])
def test_other_k_models_accept_it(model):
    turbulence = {"model": model, "tke_in_mean_flow": True}
    assert _turbulence_dict("compressible", turbulence)["tke_in_mean_flow"] is True


@pytest.mark.parametrize("model", ["sa-neg", "spalart-allmaras"])
def test_models_without_k_reject_it(model):
    with pytest.raises((ValidationError, ValidationErrorHandler)) as excinfo:
        validate_zcfd_input(
            _config("compressible", {"model": model, "tke_in_mean_flow": True})
        )
    assert "tke in mean flow" in str(excinfo.value)


def test_a_non_boolean_is_rejected():
    with pytest.raises(ValidationError):
        TurbulenceModel(model="sst", tke_in_mean_flow="maybe")
