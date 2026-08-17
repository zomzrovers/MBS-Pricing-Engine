"""
prepayment_model.py
====================
PSA-based prepayment model with refinancing incentive.

Background
----------
Mortgage borrowers prepay (pay off early) for two main reasons:
  1. Turnover: selling the house
  2. Refinancing: new mortgage at a lower rate

The PSA (Public Securities Association) benchmark models the turnover component:
CPR ramps linearly from 0% to 6% over the first 30 months (PSA 100%),
then stays flat. PSA 150% = 1.5x that ramp.

On top of PSA, we add a refinancing incentive multiplier: an S-curve
function of (WAC - market_rate). When the market rate falls well below
the pool coupon (WAC), borrowers have a strong incentive to refinance.

Relationship between CPR and SMM:
  SMM (Single Monthly Mortality) = 1 - (1 - CPR)^(1/12)
  SMM is the fraction of the remaining pool that prepays each month.
"""

import numpy as np


class PrepaymentModel:
    """
    Prepayment model for agency MBS.

    Combines:
    - PSA benchmark (turnover component)
    - Refinancing incentive S-curve (rate-driven component)
    """

    def __init__(self, psa_speed: float = 1.0):
        """
        Parameters
        ----------
        psa_speed : float
            Multiplier on the standard PSA benchmark.
            1.0 = PSA 100% (standard), 1.5 = PSA 150%, etc.
        """
        self.psa_speed = psa_speed

    def _psa_ramp(self, loan_age_months: np.ndarray) -> np.ndarray:
        """
        Standard PSA ramp.
        CPR(t) = min(6% x age/30, 6%) × psa_speed

        The ramp reflects the empirical observation that newly originated
        mortgages have low mobility; prepayments accelerate as borrowers
        become more established and gain equity.
        """
        return np.minimum(0.06 * loan_age_months / 30.0, 0.06) * self.psa_speed

    def _refinance_incentive(self, wac: float,
                             market_rate: np.ndarray) -> np.ndarray:
        """
        Refinancing incentive multiplier.

        Modeled as a logistic S-curve (common industry approach, similar to
        the Andrew Davidson prepayment model):
          - At WAC = market_rate (no incentive): multiplier ≈ 0.3
          - At WAC >> market_rate (strong incentive): multiplier ≈ 2.5
          - S-curve shape captures the option-exercise threshold

        Parameters
        ----------
        wac         : Weighted Average Coupon of the pool (annual)
        market_rate : Current market mortgage rate or short rate (annual)

        Returns
        -------
        Multiplier array, same shape as market_rate
        """
        spread = wac - market_rate  # Positive → borrowers benefit from refinancing
        incentive = 0.3 + 2.2 / (1.0 + np.exp(-8.0 * (spread - 0.01)))
        return incentive

    def get_cpr(self, loan_age_months: np.ndarray,
                wac: float,
                market_rate: np.ndarray) -> np.ndarray:
        """
        Compute Conditional Prepayment Rate (CPR) — annualized prepayment rate.

        CPR = PSA_ramp × refinance_incentive

        Parameters
        ----------
        loan_age_months : Array of loan ages (in months) over the projection horizon
        wac             : Pool's Weighted Average Coupon
        market_rate     : Array of market short rates corresponding to each month

        Returns
        -------
        CPR array (annualized), clipped to [0, 1]
        """
        cpr = self._psa_ramp(loan_age_months) * self._refinance_incentive(wac, market_rate)
        return np.clip(cpr, 0.0, 1.0)

    def get_smm(self, loan_age_months: np.ndarray,
                wac: float,
                market_rate: np.ndarray) -> np.ndarray:
        """
        Single Monthly Mortality (SMM) — monthly prepayment fraction.

        SMM = 1 - (1 - CPR)^(1/12)

        Parameters
        ----------
        loan_age_months : Array of loan ages (in months)
        wac             : Pool WAC
        market_rate     : Monthly short rate path

        Returns
        -------
        SMM array
        """
        cpr = self.get_cpr(loan_age_months, wac, market_rate)
        smm = 1.0 - (1.0 - cpr) ** (1.0 / 12.0)
        return smm
