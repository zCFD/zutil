"""SAS options on TurbulenceModel.

SAS is reachable two ways, `model: "sas"` and `hybrid: "SAS"` on an SST model.
The first sets the SAS mode before the solver reads `hybrid`, so a second hybrid
on it would be ignored without a word; the schema rejects that combination.
`sas_wale_limit` selects the high-wavenumber damping and means nothing to any
other model, so it is rejected there. Its default is None so a deck that omits
it leaves the solver default (the von Karman length-scale lower bound) in force.
"""

import pytest
from pydantic import ValidationError

from zutil.validate.schemas.equations_schemas import TurbulenceModel


@pytest.mark.parametrize("hybrid", [None, "SAS"])
def test_sas_model_accepts_no_hybrid_or_the_sas_hybrid(hybrid: str | None) -> None:
    assert TurbulenceModel(model="sas", hybrid=hybrid).model == "sas"


@pytest.mark.parametrize("hybrid", ["DES", "DDES", "IDDES"])
def test_sas_model_rejects_another_hybrid(hybrid: str) -> None:
    with pytest.raises(ValidationError, match="cannot be combined"):
        TurbulenceModel(model="sas", hybrid=hybrid)


def test_wale_limit_defaults_to_none() -> None:
    assert TurbulenceModel(model="sas").sas_wale_limit is None


@pytest.mark.parametrize(
    "fields", [{"model": "sas"}, {"model": "sst", "hybrid": "SAS"}]
)
@pytest.mark.parametrize("value", [True, False])
def test_wale_limit_is_accepted_with_sas(fields: dict, value: bool) -> None:
    assert TurbulenceModel(**fields, sas_wale_limit=value).sas_wale_limit is value


@pytest.mark.parametrize(
    "fields",
    [
        {"model": "sst"},
        {"model": "sst", "hybrid": "DDES"},
        {"model": "sa-neg"},
    ],
)
def test_wale_limit_is_rejected_without_sas(fields: dict) -> None:
    with pytest.raises(ValidationError, match="sas_wale_limit"):
        TurbulenceModel(**fields, sas_wale_limit=True)
