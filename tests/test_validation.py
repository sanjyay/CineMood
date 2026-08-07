import pandas as pd
import pytest

from cinemood.validation import DataValidationError, validate_batch, validate_columns


def test_rejects_wrong_schema() -> None:
    with pytest.raises(DataValidationError, match="expected columns"):
        validate_columns("movies", ["movieId", "title"])


@pytest.mark.parametrize("rating", [0.0, 5.5, 3.25])
def test_rejects_invalid_rating(rating: float) -> None:
    frame = pd.DataFrame({"userId": [1], "movieId": [1], "rating": [rating], "timestamp": [1]})
    with pytest.raises(DataValidationError, match="half-star"):
        validate_batch("ratings", frame)


def test_rejects_unknown_movie() -> None:
    from cinemood.validation import validate_foreign_keys

    with pytest.raises(DataValidationError, match="unknown IDs"):
        validate_foreign_keys("ratings", {1, 99}, {1, 2}, "movieId")
