import pytest
from pydantic import ValidationError

from src.state import HiringRequest


@pytest.mark.parametrize(
    "value, expected", [("us", "us"), (" IN ", "in"), ("UK", "gb"), (None, None)]
)
def test_country_is_normalised(value, expected):
    assert HiringRequest(country=value).country == expected


@pytest.mark.parametrize("value", ["", "USA", "India", "u1"])
def test_country_rejects_anything_but_two_letters(value):
    with pytest.raises(ValidationError, match="two-letter"):
        HiringRequest(country=value)
