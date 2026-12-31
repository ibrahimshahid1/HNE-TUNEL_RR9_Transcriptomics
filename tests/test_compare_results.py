import pandas as pd
import pytest

from scripts.compare_results import condition_comparison


def test_doubled_rows_are_only_used_for_historical_test():
    samples = pd.DataFrame(
        {
            "source_name": list("abcdefgh"),
            "condition": [0] * 4 + [1] * 4,
            "outcome": [1, 2, 3, 4, 3, 4, 5, 6],
        }
    )
    stats = condition_comparison(samples)
    assert stats["n_flight"] == stats["n_ground"] == 4
    assert stats["difference"] == 2
    assert stats["duplicated_welch_p"] < 0.05 < stats["welch_p"]
    with pytest.raises(ValueError, match="one outcome"):
        condition_comparison(pd.concat([samples, samples]))
