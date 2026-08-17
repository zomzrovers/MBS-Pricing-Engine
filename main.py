"""
main.py — Agency MBS OAS Pricing Engine
=========================================
Demonstrates the full MBS pricing pipeline:
  1. Pool specification
  2. Hull-White rate model calibration
  3. Monte Carlo OAS calculation
  4. Z-Spread and option cost decomposition
  5. Effective duration, convexity, prepayment VEGA
  6. PSA speed sensitivity table
  7. Price / rate profile (negative convexity visualization)

Usage:
    python main.py

Runtime: ~60-90 seconds (5,000 Monte Carlo paths)
"""

import numpy as np
import time
from prepayment_model import PrepaymentModel
from rate_model import HullWhiteModel
from cashflow_engine import MBSCashFlowEngine
from oas_calculator import OASCalculator
from risk_metrics import MBSRiskMetrics


# ── Pool Specification ──────────────────────────────────────────────────────
POOL = {
    'balance':       1_000_000,  # $1M original pool balance
    'wac':           0.065,      # 6.5% Weighted Average Coupon
    'wam':           360,        # 30-year mortgages
    'age':           24,         # 24 months seasoned (WAM remaining = 336 months)
    'servicing_fee': 0.0025,     # 25bps servicing fee (net coupon = 6.25%)
    'market_price':  98.25,      # Market price as % of par ($982,500 on $1M pool)
}

# ── Hull-White Model Parameters ─────────────────────────────────────────────
HW_PARAMS = {
    'a':           0.15,    # Mean reversion speed (calibrated to swaption vols)
    'sigma':       0.0095,  # Short rate vol (calibrated to ATM swaption surface)
    'r0':          0.0525,  # Current SOFR short rate
    'r_long_run':  0.045,   # Long-run rate equilibrium
}

N_PATHS = 5000  # Monte Carlo paths (increase to 10,000 for tighter OAS estimate)


def separator(char='─', width=62):
    print(char * width)


def main():
    print()
    print("=" * 62)
    print("  AGENCY MBS PRICING ENGINE")
    print("  Hull-White Monte Carlo | OAS | Duration | Convexity")
    print("=" * 62)

    # ── Pool Summary ─────────────────────────────────────────────
    remaining_wam = POOL['wam'] - POOL['age']
    print(f"\n  Pool Characteristics")
    separator()
    print(f"  Original Balance     : ${POOL['balance']:>12,.0f}")
    print(f"  WAC                  : {POOL['wac']*100:>10.3f}%  (Gross)")
    print(f"  Net Coupon           : {(POOL['wac']-POOL['servicing_fee'])*100:>10.3f}%  (After {POOL['servicing_fee']*10000:.0f}bps servicing)")
    print(f"  WAM                  : {POOL['wam']:>10}  months (original)")
    print(f"  Seasoning            : {POOL['age']:>10}  months")
    print(f"  Remaining WAM        : {remaining_wam:>10}  months ({remaining_wam/12:.1f} years)")
    print(f"  Market Price         : {POOL['market_price']:>10.2f}  (% of par)")
    print(f"  Market Value         : ${POOL['balance'] * POOL['market_price']/100:>11,.0f}")

    # ── Model Setup ──────────────────────────────────────────────
    print(f"\n  Hull-White Model Parameters")
    separator()
    print(f"  r₀ (current SOFR)    : {HW_PARAMS['r0']*100:>9.3f}%")
    print(f"  Long-run rate        : {HW_PARAMS['r_long_run']*100:>9.3f}%")
    print(f"  Mean reversion (a)   : {HW_PARAMS['a']:>9.4f}")
    print(f"  Volatility (σ)       : {HW_PARAMS['sigma']*100:>9.4f}%")
    print(f"  Monte Carlo paths    : {N_PATHS:>9,}")

    rate_model = HullWhiteModel(**HW_PARAMS)
    prepay_model = PrepaymentModel(psa_speed=1.0)  # PSA 100%
    cf_engine = MBSCashFlowEngine(
        balance=POOL['balance'],
        wac=POOL['wac'],
        wam=POOL['wam'],
        age=POOL['age'],
        servicing_fee=POOL['servicing_fee']
    )

    oas_calc = OASCalculator(rate_model, prepay_model, cf_engine, N_PATHS)

    # ── OAS Calculation ──────────────────────────────────────────
    print(f"\n  Computing OAS via Monte Carlo bisection...")
    t0 = time.time()
    result = oas_calc.calculate_oas(
        market_price_pct=POOL['market_price'],
        n_months=remaining_wam
    )
    t1 = time.time()

    print(f"  Done in {t1-t0:.1f}s ({result['n_iter']} bisection iterations)")

    print(f"\n  OAS Decomposition")
    separator()
    print(f"  Z-Spread             : {result['z_spread_bps']:>9.1f}  bps")
    print(f"  OAS                  : {result['oas_bps']:>9.1f}  bps")
    print(f"  Option Cost          : {result['option_cost_bps']:>9.1f}  bps  ← Value of prepay option (borrower holds)")
    print(f"  Model Price (check)  : {result['model_price_pct']:>9.3f}  % par  (target: {POOL['market_price']:.2f})")

    # ── Risk Metrics ─────────────────────────────────────────────
    print(f"\n  Computing risk metrics (±25bps rate shift)...")
    risk = MBSRiskMetrics(oas_calc)
    oas_bps = result['oas_bps']

    t0 = time.time()
    eff_dur = risk.effective_duration(POOL['market_price'], remaining_wam, oas_bps, 25)
    eff_conv = risk.effective_convexity(POOL['market_price'], remaining_wam, oas_bps, 25)
    vega = risk.prepayment_vega(POOL['market_price'], remaining_wam, oas_bps)
    t1 = time.time()
    print(f"  Done in {t1-t0:.1f}s")

    print(f"\n  Risk Sensitivities")
    separator()
    print(f"  Effective Duration   : {eff_dur:>9.3f}  years")
    print(f"  Effective Convexity  : {eff_conv:>9.3f}  {'← NEGATIVE (typical for MBS)' if eff_conv < 0 else ''}")
    print(f"  Prepayment VEGA      : {vega:>9.4f}  pts per 10% PSA shift")

    # ── PSA Speed Sensitivity ─────────────────────────────────────
    print(f"\n  PSA Speed Sensitivity (OAS held fixed)")
    separator()
    print(f"  {'PSA Speed':<12} {'CPR (steady)':<16} {'Model Price':<14} {'OAS (bps)'}")
    separator()

    for psa_mult in [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]:
        prepay_model.psa_speed = psa_mult
        oas_calc._invalidate_cache()
        r = oas_calc.calculate_oas(POOL['market_price'], remaining_wam)
        steady_cpr = 0.06 * psa_mult * 100
        print(f"  PSA {psa_mult*100:>3.0f}%      {steady_cpr:>6.2f}%           "
              f"{r['model_price_pct']:>10.3f}       {r['oas_bps']:>7.1f}")

    prepay_model.psa_speed = 1.0
    oas_calc._invalidate_cache()

    # ── Rate/Price Profile (Negative Convexity) ──────────────────
    print(f"\n  Price Profile vs Rate Shifts (OAS fixed at {oas_bps:.0f}bps)")
    separator()
    print(f"  {'Rate Shift':<14} {'Price (%par)':<15} {'Δ Price':<12} {'Convexity signal'}")
    separator()

    rate_table = risk.rate_sensitivity_table(
        POOL['market_price'], remaining_wam, oas_bps,
        shifts_bps=[-200, -100, -50, -25, 0, 25, 50, 100, 200]
    )

    for row in rate_table:
        shift = row['shift_bps']
        price = row['price_pct']
        delta = row['price_change_pct']

        # Bullet bond reference: approx duration-based price change
        bullet_dur = 8.0  # Comparable maturity bullet bond duration
        bullet_delta = -bullet_dur * (shift / 10000) * POOL['market_price']
        asymmetry = delta - bullet_delta

        flag = ""
        if shift < 0 and asymmetry < -0.2:
            flag = "↙ capped by prepays (negative convexity)"
        elif shift > 0 and asymmetry > 0.05:
            flag = "↗ extended duration hurts"

        sign = "+" if shift >= 0 else ""
        print(f"  {sign}{shift:>4}bps         {price:>9.3f}        "
              f"{'+' if delta >= 0 else ''}{delta:>7.3f}    {flag}")

    print()
    separator('=')
    print("  SUMMARY")
    separator('=')
    print(f"  OAS: {result['oas_bps']:.1f}bps | "
          f"Z-Spread: {result['z_spread_bps']:.1f}bps | "
          f"Option Cost: {result['option_cost_bps']:.1f}bps")
    print(f"  Eff. Duration: {eff_dur:.2f}y | "
          f"Eff. Convexity: {eff_conv:.2f} | "
          f"VEGA: {vega:.3f}")
    separator('=')
    print()


if __name__ == "__main__":
    main()
