"""
oas_calculator.py
=================
Option-Adjusted Spread (OAS) calculation via Monte Carlo simulation.

Background
----------
An MBS contains an embedded prepayment option held by the borrower.
When rates fall, borrowers refinance (prepay), capping the MBS price upside.
When rates rise, prepayments slow, extending duration at the worst time.

Because of this optionality, a simple yield-to-maturity is misleading.
Instead, we use OAS:

    OAS = the constant spread added to EACH POINT on simulated rate paths
          such that the average discounted PV of cash flows equals the market price.

In other words:
    Market Price = E[ Σ_t CF_t / exp(∫₀ᵗ (r_s + OAS) ds) ]

OAS strips out the cost of the prepayment option from the nominal spread:
    OAS = Z-Spread - Option Cost
    Option Cost > 0 for callable bonds (positive convexity cost)

Z-Spread (for reference)
------------------------
The Z-spread assumes a single (non-stochastic) rate path (flat curve).
It ignores the optionality entirely. For MBS:
    Z-Spread > OAS  (because Z-spread includes option cost)

Algorithm
---------
1. Simulate N rate paths {r(t)} using Hull-White model (risk-neutral measure)
2. For each path:
   a. Compute SMM[t] = f(loan_age, WAC, r_t)  [rate-dependent prepayments]
   b. Project cash flows CF[t]
   c. Discount: PV = Σ_t CF_t × exp(-Σ_{s≤t} (r_s + OAS) × dt)
3. Find OAS* such that mean(PV over all paths) = Market Price
   → Solved via bisection (efficient for monotone function)
"""

import numpy as np
from rate_model import HullWhiteModel
from cashflow_engine import MBSCashFlowEngine
from prepayment_model import PrepaymentModel


class OASCalculator:
    """
    Monte Carlo OAS Calculator for Agency MBS.
    """

    def __init__(self,
                 rate_model: HullWhiteModel,
                 prepayment_model: PrepaymentModel,
                 cf_engine: MBSCashFlowEngine,
                 n_paths: int = 5000):
        """
        Parameters
        ----------
        rate_model       : Calibrated Hull-White model instance
        prepayment_model : PSA prepayment model instance
        cf_engine        : MBS cash flow engine instance
        n_paths          : Number of Monte Carlo paths (5000 is sufficient for OAS)
        """
        self.rate_model = rate_model
        self.prepayment_model = prepayment_model
        self.cf_engine = cf_engine
        self.n_paths = n_paths
        self._cached_paths = None   # Cache paths to avoid re-simulation

    def _get_paths(self, n_months: int) -> np.ndarray:
        """Simulate paths (cached for reuse across bisection iterations)."""
        if self._cached_paths is None or self._cached_paths.shape[1] - 1 != n_months:
            self._cached_paths = self.rate_model.simulate_paths(
                self.n_paths, n_months
            )
        return self._cached_paths

    def _invalidate_cache(self):
        self._cached_paths = None

    def price_at_oas(self, oas_bps: float, n_months: int) -> float:
        """
        Compute average present value of MBS across simulated paths at a given OAS.

        This is the key Monte Carlo loop:
          For each path → compute prepayments → compute cash flows → discount

        Parameters
        ----------
        oas_bps  : OAS in basis points (e.g., 50 means add 50bps to each rate)
        n_months : Remaining term of the pool

        Returns
        -------
        Average PV in dollars
        """
        oas = oas_bps / 10_000.0
        dt = 1.0 / 12.0
        paths = self._get_paths(n_months)

        pvs = np.zeros(self.n_paths)
        loan_ages = np.arange(self.cf_engine.age,
                              self.cf_engine.age + n_months, dtype=float)

        for i in range(self.n_paths):
            rate_path = paths[i, :n_months]  # Short rates month 0..n_months-1

            # Rate-dependent prepayment SMM for this path
            smm = self.prepayment_model.get_smm(
                loan_ages, self.cf_engine.wac, rate_path
            )

            # Project cash flows
            _, _, _, total_cf, _ = self.cf_engine.project_cashflows(smm)

            n_cf = len(total_cf)
            if n_cf == 0:
                pvs[i] = 0.0
                continue

            # Discount at path rates + OAS spread
            disc_rates = rate_path[:n_cf] + oas
            cum_discount = np.exp(-np.cumsum(disc_rates * dt))

            pvs[i] = np.dot(total_cf, cum_discount)

        return float(np.mean(pvs))

    def calculate_oas(self,
                      market_price_pct: float,
                      n_months: int,
                      low_bps: float = -100.0,
                      high_bps: float = 600.0,
                      tol_price: float = 0.5,
                      max_iter: int = 60) -> dict:
        """
        Find OAS by bisection search.

        The PV function is monotonically decreasing in OAS (higher spread →
        more discounting → lower PV), so bisection converges reliably.

        Parameters
        ----------
        market_price_pct : Market price as % of par (e.g., 98.50)
        n_months         : Remaining pool term in months
        low_bps, high_bps: Search bounds in basis points
        tol_price        : Convergence tolerance ($)
        max_iter         : Maximum bisection iterations

        Returns
        -------
        dict with keys:
            oas_bps          : Option-Adjusted Spread (basis points)
            z_spread_bps     : Z-Spread (ignores optionality)
            option_cost_bps  : Option Cost = Z-Spread - OAS  (cost of prepay option)
            model_price_pct  : Model price at the solved OAS (should ≈ market_price_pct)
            n_iter           : Number of bisection iterations
        """
        target_pv = market_price_pct / 100.0 * self.cf_engine.balance

        # Pre-simulate and cache paths
        self._invalidate_cache()
        self._get_paths(n_months)

        # Bisection
        low, high = low_bps, high_bps
        mid = (low + high) / 2.0
        n_iter = 0

        for n_iter in range(1, max_iter + 1):
            mid = (low + high) / 2.0
            pv_mid = self.price_at_oas(mid, n_months)

            if abs(pv_mid - target_pv) < tol_price:
                break

            # Higher OAS → lower PV
            if pv_mid > target_pv:
                low = mid   # Need higher OAS to reduce PV
            else:
                high = mid  # Need lower OAS to increase PV

        # Z-Spread on flat risk-free curve (no Monte Carlo needed)
        z_spread = self._compute_z_spread(target_pv, n_months)

        model_price = self.price_at_oas(mid, n_months)
        model_price_pct = model_price / self.cf_engine.balance * 100.0

        return {
            'oas_bps': round(mid, 2),
            'z_spread_bps': round(z_spread, 2),
            'option_cost_bps': round(z_spread - mid, 2),
            'model_price_pct': round(model_price_pct, 4),
            'n_iter': n_iter
        }

    def _compute_z_spread(self, target_pv: float, n_months: int) -> float:
        """
        Z-Spread: spread over risk-free flat curve, NO Monte Carlo.

        Uses the risk-free rate r0 as a flat discount curve.
        Cash flows are projected at the mean CPR (flat rate assumption).

        Serves as upper bound for option cost: Option Cost = Z-Spread - OAS.
        """
        r0 = self.rate_model.r0
        dt = 1.0 / 12.0

        # Flat rate assumption → deterministic prepayments
        loan_ages = np.arange(self.cf_engine.age,
                              self.cf_engine.age + n_months, dtype=float)
        flat_rates = np.full(n_months, r0)
        smm = self.prepayment_model.get_smm(loan_ages, self.cf_engine.wac, flat_rates)
        _, _, _, total_cf, _ = self.cf_engine.project_cashflows(smm)

        t_arr = np.arange(1, len(total_cf) + 1) * dt

        def pv_at_spread(s_bps):
            s = s_bps / 10_000.0
            df = np.exp(-(r0 + s) * t_arr)
            return float(np.dot(total_cf, df))

        low, high = -50.0, 600.0
        for _ in range(60):
            mid = (low + high) / 2.0
            if pv_at_spread(mid) > target_pv:
                low = mid
            else:
                high = mid

        return mid
