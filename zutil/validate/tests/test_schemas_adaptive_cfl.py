"""
Adaptive CFL (``adaptive_cfl`` and its ``_max``, ``_start`` and ``_min``) is accepted by the two
schemes whose implicit step the controller can judge: mf-gmres and implicit
euler. SolverBase.cxx reads the keys from either scheme with hasKey(), so an
unset key must stay out of the dict the solver receives, and a set one must
arrive unchanged. The maximum only means something with the control on, and
both keys belong to those two schemes alone.
"""

import copy

import pytest

from zutil.validate.error_handling import ValidationErrorHandler
from zutil.validate import validate_zcfd_input
from zutil.validate.zcfd_schema import ZCFDInputModelBase

ADAPTIVE_SCHEMES = ["implicit euler", "mf-gmres"]


def _config(scheme):
    return {
        "config_version": 2,
        "solver": {
            "solver_settings": {"type": "compressible"},
            "equations": {"type": "rans", "turbulence": {"model": "sst"}},
            "numerical_scheme": {"order": "second"},
            "fluid_properties": {"material": "air"},
            "reference_conditions": {
                "IC_1": {
                    "temperature": 300.0,
                    "pressure": 101325.0,
                    "v": [10.0, 0.0, 0.0],
                    "reynolds_no": 1.0e6,
                },
            },
            "initialisation": {"initial_conditions": "IC_1"},
            "time_settings": {"type": "steady"},
            "convergence_control": {"cycles": 10, "scheme": scheme},
            "output_settings": {
                "solution": {"frequency": 10},
                "report": {"frequency": 10},
            },
        },
        "model": {
            "base": {
                "mesh": "base.h5",
                "boundary_conditions": {
                    "bc1": {"zones": [1], "type": "wall", "kind": "no slip"},
                },
            },
        },
    }


def _cpp_scheme(scheme):
    model = ZCFDInputModelBase.model_validate(_config(scheme))
    return model.to_cpp_dict()["solver"]["convergence_control"]["scheme"]


@pytest.mark.parametrize("name", ADAPTIVE_SCHEMES)
def test_unset_keys_never_reach_the_solver(name):
    assert set(_cpp_scheme({"name": name})) <= {"name", "stage"}


@pytest.mark.parametrize("name", ADAPTIVE_SCHEMES)
def test_both_keys_arrive_unchanged(name):
    cpp = _cpp_scheme({"name": name, "adaptive_cfl": True, "adaptive_cfl_max": 900.0})
    assert cpp["adaptive_cfl"] is True
    assert cpp["adaptive_cfl_max"] == 900.0


@pytest.mark.parametrize("name", ADAPTIVE_SCHEMES)
def test_the_maximum_needs_the_control_on(name):
    for scheme in (
        {"name": name, "adaptive_cfl_max": 900.0},
        {"name": name, "adaptive_cfl": False, "adaptive_cfl_max": 900.0},
    ):
        with pytest.raises(ValidationErrorHandler) as excinfo:
            validate_zcfd_input(copy.deepcopy(_config(scheme)))
        assert "'adaptive cfl max' only applies when adaptive cfl is True" in str(
            excinfo.value
        )


@pytest.mark.parametrize("name", ADAPTIVE_SCHEMES)
@pytest.mark.parametrize("bad", [0.0, -10.0])
def test_the_maximum_must_be_positive(name, bad):
    with pytest.raises(ValidationErrorHandler):
        validate_zcfd_input(
            copy.deepcopy(
                _config({"name": name, "adaptive_cfl": True, "adaptive_cfl_max": bad})
            )
        )


@pytest.mark.parametrize("name", ADAPTIVE_SCHEMES)
def test_start_and_min_arrive_unchanged(name):
    cpp = _cpp_scheme(
        {
            "name": name,
            "adaptive_cfl": True,
            "adaptive_cfl_start": 2.0,
            "adaptive_cfl_min": 0.5,
        }
    )
    assert cpp["adaptive_cfl_start"] == 2.0
    assert cpp["adaptive_cfl_min"] == 0.5


@pytest.mark.parametrize("name", ADAPTIVE_SCHEMES)
@pytest.mark.parametrize("key", ["adaptive_cfl_start", "adaptive_cfl_min"])
def test_start_and_min_need_the_control_on_and_a_positive_value(name, key):
    for scheme in (
        {"name": name, key: 1.0},
        {"name": name, "adaptive_cfl": True, key: 0.0},
    ):
        with pytest.raises(ValidationErrorHandler):
            validate_zcfd_input(copy.deepcopy(_config(scheme)))


@pytest.mark.parametrize("name", ADAPTIVE_SCHEMES)
@pytest.mark.parametrize(
    "limits, message",
    [
        (
            {"adaptive_cfl_min": 2.0, "adaptive_cfl_start": 1.0},
            "min' must not exceed 'adaptive cfl start",
        ),
        (
            {"adaptive_cfl_start": 9.0, "adaptive_cfl_max": 5.0},
            "start' must not exceed 'adaptive cfl max",
        ),
        (
            {"adaptive_cfl_min": 9.0, "adaptive_cfl_max": 5.0},
            "min' must not exceed 'adaptive cfl max",
        ),
    ],
)
def test_min_start_and_max_must_be_ordered(name, limits, message):
    with pytest.raises(ValidationErrorHandler) as excinfo:
        validate_zcfd_input(
            copy.deepcopy(_config({"name": name, "adaptive_cfl": True, **limits}))
        )
    assert message in str(excinfo.value)


@pytest.mark.parametrize("name", ["lu-sgs", "runge kutta", "euler"])
def test_other_schemes_reject_the_keys(name):
    with pytest.raises(ValidationErrorHandler) as excinfo:
        validate_zcfd_input(
            copy.deepcopy(_config({"name": name, "adaptive_cfl": True}))
        )
    assert 'Unknown key "adaptive cfl"' in str(excinfo.value)
