"""Cache key contracts for named provider snapshots."""

from macropy.data.storage.cache import LocalCache


def test_source_cache_key_is_independent_of_input_order() -> None:
    left = LocalCache.source_key(
        "BIS", ["DE", "US"], ["CREDIT_GAP", "CB_POLICY_RATE"], "1990", None
    )
    right = LocalCache.source_key(
        "BIS", ["US", "DE"], ["CB_POLICY_RATE", "CREDIT_GAP"], "1990", None
    )

    assert left == right
    assert left.startswith("source_BIS_1990_latest_")
