"""turbulence.model "ssg-lrr": the SSG/LRR-omega Reynolds stress model.

It is a compile-time variant of the compressible solver (library MENTERRSM), so the incompressible
solver must reject it. It solves the Reynolds stresses directly, so the eddy-viscosity options
(hybrid RANS-LES, QCR, the SST production choice) have nothing to act on: the C++ ignores them in
an RSM build, so a deck that sets one must be rejected rather than silently run without it.
"""

import pytest
from pydantic import ValidationError

from zutil.validate import validate_zcfd_input
from zutil.validate.schemas.equations_schemas import TurbulenceModel
from zutil.validate.tests.test_schemas_tke_in_mean_flow import _config


def test_compressible_deck_reaches_the_cpp_dict() -> None:
    model = validate_zcfd_input(_config("compressible", {"model": "ssg-lrr"}))
    assert (
        model.to_cpp_dict()["solver"]["equations"]["turbulence"]["model"] == "ssg-lrr"
    )


def test_incompressible_solver_rejects_it() -> None:
    with pytest.raises(Exception, match="the incompressible solver implements only"):
        validate_zcfd_input(_config("incompressible", {"model": "ssg-lrr"}))


@pytest.mark.parametrize(
    "option", [{"hybrid": "DDES"}, {"qcr": 2000}, {"production": "vorticity"}]
)
def test_eddy_viscosity_options_are_rejected(option: dict) -> None:
    with pytest.raises(ValidationError, match="does not take " + next(iter(option))):
        TurbulenceModel(model="ssg-lrr", **option)


@pytest.mark.parametrize(
    "option", [{"hybrid": "DDES"}, {"qcr": 2000}, {"production": "vorticity"}]
)
def test_the_same_options_stay_valid_for_sst(option: dict) -> None:
    TurbulenceModel(model="sst", **option)


def test_tke_in_mean_flow_is_accepted() -> None:
    assert (
        TurbulenceModel(model="ssg-lrr", tke_in_mean_flow=True).tke_in_mean_flow is True
    )


def test_solver_selects_the_rsm_library() -> None:
    from zcfd.core.solver import _TURB_MODEL_SOLVER_TYPE

    assert _TURB_MODEL_SOLVER_TYPE["ssg-lrr"] == "MENTERRSM"
