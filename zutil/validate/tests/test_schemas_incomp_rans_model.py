"""Incompressible RANS accepts only the models the incompressible solver implements.

The incompressible solver maps `sst` and `sa-neg` to a turbulence model and nothing else.
Any other name left the model unset, so the case ran laminar with no warning.
"""

import pytest

from zutil.validate import validate_zcfd_input
from zutil.validate.schemas.equations_schemas import turbulence_model_types

_IMPLEMENTED = ("sst", "sa-neg")


def _config(solver_type, model):
    return {
        "config_version": 2,
        "solver": {
            "solver_settings": {"type": solver_type},
            "equations": {"type": "rans", "turbulence": {"model": model}},
            "fluid_properties": {"material": "air"},
            "reference_conditions": {
                "ic_1": {
                    "temperature": 288.15,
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


_REJECTED = sorted(set(turbulence_model_types.__args__) - set(_IMPLEMENTED))


def test_rejected_set_is_not_empty():
    assert {"sas", "sst-transition", "spalart-allmaras"} <= set(_REJECTED)


@pytest.mark.parametrize("model", _IMPLEMENTED)
def test_implemented_model_reaches_the_cpp_dict(model):
    cpp = validate_zcfd_input(_config("incompressible", model)).to_cpp_dict()
    assert cpp["solver"]["equations"]["turbulence"]["model"] == model


@pytest.mark.parametrize("model", _REJECTED)
def test_unimplemented_model_is_rejected(model):
    with pytest.raises(Exception) as raised:
        validate_zcfd_input(_config("incompressible", model))
    message = str(raised.value)
    assert f"'{model}'" in message
    assert "only applies when" in message
    assert "implements only 'sst' and 'sa-neg'" in message


@pytest.mark.parametrize("model", _REJECTED)
def test_compressible_rans_still_accepts_the_model(model):
    validate_zcfd_input(_config("compressible", model))
