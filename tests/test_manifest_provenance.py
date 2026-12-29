"""Cross-repository acceptance vectors for signed manifest provenance."""

import pytest

from strategy_evaluation.contracts.factor_manifest import (
    compute_manifest_sha256,
    load_factor_manifest,
)


@pytest.mark.parametrize("schema", ["factor_manifest/1.0", "factor_manifest/1.1"])
@pytest.mark.parametrize("key, value", [
    ("factor_compute_commit", None),
    ("factor_compute_commit", "local-verify"),
    ("factor_evaluation_commit", "unknown"),
    ("factor_evaluation_commit", "0" * 40),
    ("generated_at", None),
    ("generated_at", "2026-02-30T15:00:00Z"),
    ("generated_at", "2026-01-01T15:00:00"),
])
def test_valid_digest_does_not_replace_provenance(schema, key, value):
    data = {
        "schema_version": schema,
        "factor_compute_commit": "a" * 40,
        "factor_evaluation_commit": "b" * 40,
        "generated_at": "2026-01-01T00:00:00+08:00",
        "factors": {},
    }
    data["manifest_sha256"] = compute_manifest_sha256(data)
    load_factor_manifest(data)
    if value is None:
        del data[key]
    else:
        data[key] = value
    data["manifest_sha256"] = compute_manifest_sha256(data)
    with pytest.raises(ValueError, match=key):
        load_factor_manifest(data)
