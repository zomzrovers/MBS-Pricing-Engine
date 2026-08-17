"""
risk_metrics.py
===============
Risk sensitivities for MBS: Duration, Convexity, Prepayment VEGA.

Key concept: MBS exhibit NEGATIVE CONVEXITY.

For a plain vanilla bond:
  - Rates fall → price rises (positive convexity, unlimited upside)

For an MBS:
  - Rates fall → prepayments surge → pool shrinks → price is CAPPED
    (borrowers call back the mortgage at par, hurting the investor)
  - Rates rise → prepayments slow → duration EXTENDS at the worst time

This negative convexity (negative second derivative of price w.r.t. rates)
is what investors are compensated for via OAS premium over Treasuries.

Effective Duration vs Modified Duration
----------------------------------------
Modified Duration ignores prepayment optionality — wrong for MBS.
Effective Duration captures it via finite difference on OAS-fixed price:
    Eff. Duration = -(P+ - P-) / (2 × P₀ × Δy)
where P+ and P- are prices when entire rate curve shifts ±Δy.

Effective Convexity:
    Eff. Convexity = (P+ + P- - 2×P₀) / (P₀ × Δy²)
Negative for MBS (unlike positive for regular bonds).

Prepayment VEGA:
    Dollar change in price per 1% change in PSA speed.
Negative for MBS investors (faster prepayments at premium prices → loss).
"""

import numpy as np
from oas_calculator import OASCalculator


class MBSRiskMetrics:
    """
    Computes effective duration, convexity, and prepayment VEGA for an MBS.

    All metrics are computed via finite difference (bump-and-reprice):
    the rate model or prepayment model is perturbed, prices recomputed,
    and sensitivities calculated from the price differences.
    """

    def __init__(self, oas_calculator: OASCalculator):
        self.calc = oas_calculator

    def effective_duration(self,
                           base_price_pct: float,
                           n_months: int,
                           oas_bps: float,
                           shift_bps: float = 25.0) -> float:
        """
        Effective Duration (years).

        Computed by shifting the entire rate curve up and down by `shift_bps`,
        keeping OAS fixed. The price change reflects both discounting and
        the change in prepayment behavior (the key difference from modified duration).

        Formula: Eff. Duration = -(P⁺ - P⁻) / (2 × P₀ × Δy)

        Parameters
        ----------
        base_price_pct : Current price (% of par)
        n_months       : Remaining pool term
        oas_bps        : Fixed OAS (basis points)
        shift_bps      : Rate shift in basis points (default: 25bps)

        Returns
        -------
        Effective duration in years
        """
        shift = shift_bps / 10_000.0

        # Store original parameters
        orig_r0 = self.calc.rate_model.r0
        orig_theta = self.calc.rate_model.theta

        # ── Shift up ────────────────────────────────────────────────
        self.calc.rate_model.r0 = orig_r0 + shift
        self.calc.rate_model.theta = orig_theta + self.calc.rate_model.a * shift
        self.calc._invalidate_cache()
        pv_up = self.calc.price_at_oas(oas_bps, n_months)
        price_up = pv_up / self.calc.cf_engine.balance * 100.0

        # ── Shift down ──────────────────────────────────────────────
        self.calc.rate_model.r0 = orig_r0 - shift
        self.calc.rate_model.theta = orig_theta - self.calc.rate_model.a * shift
        self.calc._invalidate_cache()
        pv_down = self.calc.price_at_oas(oas_bps, n_months)
        price_down = pv_down / self.calc.cf_engine.balance * 100.0

        # ── Restore ─────────────────────────────────────────────────
        self.calc.rate_model.r0 = orig_r0
        self.calc.rate_model.theta = orig_theta
        self.calc._invalidate_cache()

        eff_dur = -(price_up - price_down) / (2.0 * base_price_pct * shift)
        return round(eff_dur, 4)

    def effective_convexity(self,
                            base_price_pct: float,
                            n_months: int,
                            oas_bps: float,
                            shift_bps: float = 25.0) -> float:
        """
        Effective Convexity.

        Formula: Eff. Convexity = (P⁺ + P⁻ - 2×P₀) / (P₀ × Δy²)

        For regular bonds: Convexity > 0 (price rises faster than it falls)
        For MBS:           Convexity < 0 (negative) — prepayments cap the upside

        The more negative the convexity:
          - The more the MBS underperforms in rate rallies
          - The greater the OAS compensation required

        Returns
        -------
        Effective convexity (negative for typical MBS)
        """
        shift = shift_bps / 10_000.0

        orig_r0 = self.calc.rate_model.r0
        orig_theta = self.calc.rate_model.theta

        self.calc.rate_model.r0 = orig_r0 + shift
        self.calc.rate_model.theta = orig_theta + self.calc.rate_model.a * shift
        self.calc._invalidate_cache()
        pv_up = self.calc.price_at_oas(oas_bps, n_months)
        price_up = pv_up / self.calc.cf_engine.balance * 100.0

        self.calc.rate_model.r0 = orig_r0 - shift
        self.calc.rate_model.theta = orig_theta - self.calc.rate_model.a * shift
        self.calc._invalidate_cache()
        pv_down = self.calc.price_at_oas(oas_bps, n_months)
        price_down = pv_down / self.calc.cf_engine.balance * 100.0

        self.calc.rate_model.r0 = orig_r0
        self.calc.rate_model.theta = orig_theta
        self.calc._invalidate_cache()

        convexity = (price_up + price_down - 2.0 * base_price_pct) / \
                    (base_price_pct * shift ** 2)
        return round(convexity, 4)

    def prepayment_vega(self,
                        base_price_pct: float,
                        n_months: int,
                        oas_bps: float,
                        psa_shift: float = 0.10) -> float:
        """
        Prepayment VEGA: price sensitivity to PSA speed.

        Computed as: (P at PSA×(1+shift) - P at PSA×(1-shift)) / (2×shift)

        Interpretation: Dollar-price change per 10% change in PSA speed.
        Negative for MBS at premium prices (faster prepayments return par, a loss).
        Positive for MBS at discount prices (faster prepayments accelerate par recovery).

        Parameters
        ----------
        psa_shift : Fractional perturbation to PSA (default: 10%)

        Returns
        -------
        Price change (in price points) per 10% PSA shift
        """
        orig_speed = self.calc.prepayment_model.psa_speed

        self.calc.prepayment_model.psa_speed = orig_speed * (1.0 + psa_shift)
        self.calc._invalidate_cache()
        pv_up = self.calc.price_at_oas(oas_bps, n_months)
        price_up = pv_up / self.calc.cf_engine.balance * 100.0

        self.calc.prepayment_model.psa_speed = orig_speed * (1.0 - psa_shift)
        self.calc._invalidate_cache()
        pv_down = self.calc.price_at_oas(oas_bps, n_months)
        price_down = pv_down / self.calc.cf_engine.balance * 100.0

        self.calc.prepayment_model.psa_speed = orig_speed
        self.calc._invalidate_cache()

        vega = (price_up - price_down) / 2.0  # Per 10% PSA shift
        return round(vega, 4)

    def rate_sensitivity_table(self,
                               base_price_pct: float,
                               n_months: int,
                               oas_bps: float,
                               shifts_bps: list = None) -> list:
        """
        Price profile across parallel rate curve shifts.

        Shows the asymmetric price response of MBS vs a hypothetical
        bullet bond — the negative convexity pattern.

        Returns
        -------
        List of dicts: {'shift_bps', 'price_pct', 'price_change_pct'}
        """
        if shifts_bps is None:
            shifts_bps = [-200, -100, -50, -25, 0, 25, 50, 100, 200]

        orig_r0 = self.calc.rate_model.r0
        orig_theta = self.calc.rate_model.theta

        results = []
        for shift_bps in shifts_bps:
            shift = shift_bps / 10_000.0
            self.calc.rate_model.r0 = orig_r0 + shift
            self.calc.rate_model.theta = orig_theta + self.calc.rate_model.a * shift
            self.calc._invalidate_cache()

            pv = self.calc.price_at_oas(oas_bps, n_months)
            price = pv / self.calc.cf_engine.balance * 100.0

            results.append({
                'shift_bps': shift_bps,
                'price_pct': round(price, 3),
                'price_change_pct': round(price - base_price_pct, 3)
            })

        # Restore
        self.calc.rate_model.r0 = orig_r0
        self.calc.rate_model.theta = orig_theta
        self.calc._invalidate_cache()

        return results
