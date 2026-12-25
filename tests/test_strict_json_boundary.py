"""Regression tests rejecting non-standard NaN/Infinity JSON across SE boundaries."""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest

from strategy_evaluation.bridge.fpe_export import export_passports_for_fpe
from strategy_evaluation.bundle.reference import load_reference_bundle
from strategy_evaluation.contracts._json import loads_strict_json
from strategy_evaluation.contracts.factor_manifest import load_factor_manifest
from strategy_evaluation.gates.portfolio_runner import load_fpe_release_as_profile
from strategy_evaluation.ledger.trial_ledger import TrialLedger
from strategy_evaluation.passport.schema import (
    verify_portfolio_passport,
    verify_strategy_passport,
)


@pytest.mark.parametrize("bad_json", ['{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}'])
def test_loads_strict_json_rejects_non_finite_constants(bad_json: str) -> None:
    with pytest.raises(ValueError, match="Non-standard JSON constant"):
        loads_strict_json(bad_json)


def test_passports_reject_nan_json_cleanly(tmp_path: Path) -> None:
    pp = tmp_path / "s1_passport.json"
    pp.write_text('{"schema_version": "strategy_passport/1.0", "score": NaN}', encoding="utf-8")
    res = verify_strategy_passport(pp)
    assert not res.valid
    assert res.verdict == "INVALID"
    assert any("Non-standard JSON constant" in e for e in res.errors)

    ppp = tmp_path / "p1_passport.json"
    ppp.write_text('{"schema_version": "portfolio_passport/1.0", "score": Infinity}', encoding="utf-8")
    pres = verify_portfolio_passport(ppp)
    assert not pres.valid
    assert pres.verdict == "INVALID"
    assert any("Non-standard JSON constant" in e for e in pres.errors)


def test_manifest_export_ledger_runner_and_bundle_reject_non_finite_json(tmp_path: Path) -> None:
    manifest = tmp_path / "factor_manifest.json"
    manifest.write_text('{"schema_version": "factor_manifest/1.1", "ic": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="Non-standard JSON constant"):
        load_factor_manifest(manifest)

    pp_dir = tmp_path / "passports"
    pp_dir.mkdir()
    (pp_dir / "s1_passport.json").write_text(
        '{"schema_version": "strategy_passport/1.0", "score": NaN}', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Non-standard JSON constant"):
        export_passports_for_fpe(
            passports_dir=pp_dir,
            output_dir=tmp_path / "fpe_out",
            fail_on_invalid=True,
        )

    ledger_path = tmp_path / "trials.jsonl"
    ledger_path.write_text('{"scope": "strategy", "sharpe": NaN}\n', encoding="utf-8")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        records = TrialLedger(ledger_path).load_records()
    assert records == []
    assert any("Skipping malformed JSONL line 1" in str(w.message) for w in caught)

    release = tmp_path / "portfolio_release.json"
    release.write_text('{"decision_level": "STRATEGY_BUDGET", "x": Infinity}', encoding="utf-8")
    with pytest.raises(ValueError, match="Non-standard JSON constant"):
        load_fpe_release_as_profile(release, passports_dir=pp_dir)

    bundle = tmp_path / "ref_bundle"
    bundle.mkdir()
    (bundle / "bundle_meta.json").write_text('{"generated_at": "2026-12-20T00:00:00Z", "x": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="Non-standard JSON constant"):
        load_reference_bundle(bundle)
