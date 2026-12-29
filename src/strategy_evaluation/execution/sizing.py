"""A-share board-aware lot sizing aligned with quant-core and sizing_parity_vectors.json."""

from __future__ import annotations

import math
from dataclasses import dataclass

from strategy_evaluation._normalize import is_finite_number
from strategy_evaluation.data.qdata_lake import canonicalize_a_share_symbol


@dataclass(frozen=True)
class BoardLotRule:
    board: str  # "MAIN" | "STAR" | "BSE"
    min_shares: int
    step_shares: int


@dataclass(frozen=True)
class SizingResult:
    shares: dict[str, int]
    actual_weights: dict[str, float]
    fill_ratio: float
    rejections: dict[str, str]
    total_commission: float
    invested_notional: float


def has_known_industries(industries: dict[str, str] | None) -> bool:
    """True iff industry mapping contains at least one real (non-empty, non-UNKNOWN) industry label."""
    if not industries:
        return False
    return any(bool(v) and str(v).strip().upper() != "UNKNOWN" for v in industries.values())


def canonical_industry_bucket(raw: str | None) -> str:
    """Normalize blank/missing industry strings into a single 'UNKNOWN' bucket."""
    if raw is None:
        return "UNKNOWN"
    s = str(raw).strip()
    return "UNKNOWN" if (not s or s.upper() == "UNKNOWN") else s


def board_lot_rule(symbol: str) -> BoardLotRule:
    """Return A-share board lot rules: Mainboard 100/100, STAR 200/1, BSE 100/1."""
    sym = canonicalize_a_share_symbol(symbol)
    code = sym.split(".")[0]
    if sym.endswith(".BJ") or code.startswith(("43", "83", "87", "92")):
        return BoardLotRule(board="BSE", min_shares=100, step_shares=1)
    if code.startswith(("688", "689")):
        return BoardLotRule(board="STAR", min_shares=200, step_shares=1)
    return BoardLotRule(board="MAIN", min_shares=100, step_shares=100)


def round_buy_shares(symbol: str, target_notional: float, price: float) -> tuple[int, str | None]:
    """Round target notional into valid A-share buy shares for the symbol's board."""
    if not is_finite_number(price) or float(price) <= 0.0:
        return 0, "INVALID_PRICE"
    if not is_finite_number(target_notional) or float(target_notional) <= 0.0:
        return 0, None
    rule = board_lot_rule(symbol)
    raw_shares = math.floor(math.nextafter(target_notional / price, math.inf))
    if raw_shares < rule.min_shares:
        return 0, "LOT_TOO_SMALL"
    extra = raw_shares - rule.min_shares
    rounded = rule.min_shares + (extra // rule.step_shares) * rule.step_shares
    return int(rounded), None


def compute_commission(
    notional: float,
    *,
    commission_rate: float = 0.00025,
    min_commission: float = 5.0,
    is_sell: bool = False,
    stamp_duty_rate: float = 0.0005,
) -> float:
    """Compute A-share trading fee with 5 RMB minimum commission + sell stamp duty."""
    if not is_finite_number(commission_rate) or float(commission_rate) < 0.0:
        raise ValueError(f"commission_rate must be finite >= 0, got {commission_rate!r}")
    if not is_finite_number(min_commission) or float(min_commission) < 0.0:
        raise ValueError(f"min_commission must be finite >= 0, got {min_commission!r}")
    if not is_finite_number(stamp_duty_rate) or float(stamp_duty_rate) < 0.0:
        raise ValueError(f"stamp_duty_rate must be finite >= 0, got {stamp_duty_rate!r}")
    if not is_finite_number(notional) or float(notional) <= 0.0:
        return 0.0
    notional_f = float(notional)
    comm = max(float(min_commission), notional_f * float(commission_rate))
    duty = (notional_f * float(stamp_duty_rate)) if is_sell else 0.0
    return float(comm + duty)


def apply_weight_caps(
    target_weights: dict[str, float],
    industries: dict[str, str] | None = None,
    *,
    max_single_stock_weight: float = 0.06,
    max_industry_weight: float = 0.20,
) -> dict[str, float]:
    """Clip target weights to single-stock and industry caps without re-levering.

    When real industry labels are present in ``industries``, unmapped/``UNKNOWN`` symbols
    are also capped as their own bucket at ``max_industry_weight`` so strategies cannot
    bypass industry concentration limits via ``UNKNOWN`` stocks.
    """
    if not is_finite_number(max_single_stock_weight) or not (0.0 < float(max_single_stock_weight) <= 1.0):
        raise ValueError(
            f"max_single_stock_weight must be finite in (0, 1], got {max_single_stock_weight!r}"
        )
    if not is_finite_number(max_industry_weight) or not (0.0 < float(max_industry_weight) <= 1.0):
        raise ValueError(
            f"max_industry_weight must be finite in (0, 1], got {max_industry_weight!r}"
        )
    max_sw = float(max_single_stock_weight)
    max_iw = float(max_industry_weight)
    clipped = {
        sym: min(max(0.0, float(w)), max_sw)
        for sym, w in target_weights.items()
        if is_finite_number(w) and float(w) > 0.0
    }
    if not has_known_industries(industries) or max_iw >= 1.0:
        out = clipped
    else:
        assert industries is not None
        ind_totals: dict[str, float] = {}
        for sym, w in clipped.items():
            ind = canonical_industry_bucket(industries.get(sym))
            ind_totals[ind] = ind_totals.get(ind, 0.0) + w

        out = {}
        for sym, w in clipped.items():
            ind = canonical_industry_bucket(industries.get(sym))
            tot = ind_totals.get(ind, 0.0)
            if tot > max_iw and tot > 0.0:
                out[sym] = w * (max_iw / tot)
            else:
                out[sym] = w

    # Strict long-only no-leverage guard: gross weight must never exceed 1.0
    total_w = sum(out.values())
    if total_w > 1.0 + 1e-12:
        out = {sym: w / total_w for sym, w in out.items()}
    return out


def size_target_portfolio(
    cash: float,
    target_weights: dict[str, float],
    prices: dict[str, float],
    industries: dict[str, str] | None = None,
    *,
    tranche_divisor: int = 1,
    max_single_stock_weight: float = 0.06,
    max_industry_weight: float = 0.20,
    cash_buffer: float = 0.0,
    tradable_mask: dict[str, bool] | None = None,
    commission_rate: float = 0.00025,
    min_commission: float = 5.0,
) -> SizingResult:
    """Convert target weights into exact A-share lots and fill diagnostics."""
    if not is_finite_number(cash) or float(cash) <= 0.0:
        return SizingResult({}, {}, 0.0, {}, 0.0, 0.0)
    if (
        not is_finite_number(tranche_divisor)
        or int(float(tranche_divisor)) != float(tranche_divisor)
        or int(float(tranche_divisor)) < 1
    ):
        raise ValueError(f"tranche_divisor must be an integer >= 1, got {tranche_divisor!r}")
    if not is_finite_number(cash_buffer) or not (0.0 <= float(cash_buffer) < 1.0):
        raise ValueError(f"cash_buffer must be finite in [0, 1), got {cash_buffer!r}")
    if not is_finite_number(max_single_stock_weight) or not (0.0 < float(max_single_stock_weight) <= 1.0):
        raise ValueError(
            f"max_single_stock_weight must be finite in (0, 1], got {max_single_stock_weight!r}"
        )
    if not is_finite_number(max_industry_weight) or not (0.0 < float(max_industry_weight) <= 1.0):
        raise ValueError(f"max_industry_weight must be finite in (0, 1], got {max_industry_weight!r}")
    if not is_finite_number(commission_rate) or float(commission_rate) < 0.0:
        raise ValueError(f"commission_rate must be finite >= 0, got {commission_rate!r}")
    if not is_finite_number(min_commission) or float(min_commission) < 0.0:
        raise ValueError(f"min_commission must be finite >= 0, got {min_commission!r}")
    td = int(float(tranche_divisor))
    capped = apply_weight_caps(
        target_weights,
        industries,
        max_single_stock_weight=max_single_stock_weight,
        max_industry_weight=max_industry_weight,
    )
    deployable_cash = float(cash) * (1.0 - float(cash_buffer)) / td
    intended_notional = sum(deployable_cash * w for w in capped.values())
    if intended_notional <= 0.0:
        return SizingResult({}, {}, 1.0, {}, 0.0, 0.0)

    shares: dict[str, int] = {}
    rejections: dict[str, str] = {}
    total_comm = 0.0
    invested = 0.0

    for sym in sorted(capped):
        w = capped[sym]
        if tradable_mask is not None and not tradable_mask.get(sym, True):
            rejections[sym] = "UNTRADABLE"
            continue
        raw_px = prices.get(sym)
        px = float(raw_px) if raw_px is not None and is_finite_number(raw_px) else float("nan")
        notional = deployable_cash * w
        qty, reason = round_buy_shares(sym, notional, px)
        if reason is not None:
            rejections[sym] = reason
            continue
        if qty > 0:
            shares[sym] = qty
            used = qty * px
            invested += used
            total_comm += compute_commission(
                used, commission_rate=commission_rate, min_commission=min_commission, is_sell=False
            )

    actual_weights = {
        sym: (qty * float(prices[sym])) / (cash / td) for sym, qty in shares.items()
    }
    fill_ratio = min(1.0, invested / intended_notional) if intended_notional > 0.0 else 1.0
    return SizingResult(
        shares=shares,
        actual_weights=actual_weights,
        fill_ratio=float(fill_ratio),
        rejections=rejections,
        total_commission=float(total_comm),
        invested_notional=float(invested),
    )
