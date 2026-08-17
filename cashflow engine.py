"""
cashflow_engine.py
==================
Monthly cash flow projection for an agency MBS pass-through.

Background
----------
In a pass-through MBS, all borrower payments flow directly to investors
after a small servicing fee. Each month, investors receive:
  1. Scheduled interest  : Pool balance × (WAC/12)
  2. Scheduled principal : From the level-pay amortization formula
  3. Prepayment principal: Borrowers who refinanced or sold their homes

The presence of prepayments makes MBS pricing non-trivial — the cash
flow timing is uncertain because it depends on the path of interest rates.

Level-Pay Amortization
-----------------------
Monthly payment P for a loan with balance B, monthly rate r, N remaining periods:
    P = B × r / (1 - (1+r)^(-N))
    Scheduled principal = P - Interest = P - B×r

After scheduled amortization, the remaining balance can prepay (SMM).
"""

import numpy as np
from typing import Tuple


class MBSCashFlowEngine:
    """
    Projects monthly cash flows for an agency MBS pass-through pool.

    Given a pool's characteristics (balance, WAC, WAM, age) and a path
    of monthly SMM values, computes all cash flow components month by month.
    """

    def __init__(self,
                 balance: float,
                 wac: float,
                 wam: int,
                 age: int = 0,
                 servicing_fee: float = 0.0025):
        """
        Parameters
        ----------
        balance       : Original pool balance ($)
        wac           : Weighted Average Coupon (annual, e.g. 0.065 = 6.5%)
        wam           : Weighted Average Maturity in months (e.g. 360 for 30-year)
        age           : Pool seasoning in months. Aged pool has less WAM remaining.
        servicing_fee : Annual servicing fee deducted from WAC before paying investor.
                        Net coupon = WAC - servicing_fee.
        """
        self.balance = balance
        self.wac = wac
        self.wam = wam
        self.age = age
        self.net_coupon = wac - servicing_fee
        self.monthly_rate = wac / 12.0        # Gross rate for amortization calc
        self.net_monthly_rate = self.net_coupon / 12.0  # Net rate paid to investor

    def project_cashflows(self,
                          smm_path: np.ndarray
                          ) -> Tuple[np.ndarray, np.ndarray, np.ndarray,
                                     np.ndarray, np.ndarray]:
        """
        Project all cash flow components given an SMM path.

        Algorithm (per month t):
        1. Interest = balance[t] × net_monthly_rate
        2. Level-pay scheduled principal from amortization formula
        3. Prepayment principal = (balance[t] - sched_principal) × SMM[t]
        4. balance[t+1] = balance[t] - sched_principal - prepay_principal

        Parameters
        ----------
        smm_path : 1D array of monthly SMM values (length ≥ remaining WAM)

        Returns
        -------
        Tuple of 1D arrays (all same length):
            interest          : Monthly interest payments (investor receives net coupon)
            sched_principal   : Scheduled principal from amortization
            prepay_principal  : Unscheduled principal from prepayments
            total_cashflow    : Sum of all three components above
            balances          : Pool balance at start of each month (length = n+1)
        """
        remaining_wam = self.wam - self.age
        n = min(len(smm_path), remaining_wam)

        balances = np.zeros(n + 1)
        interest = np.zeros(n)
        sched_principal = np.zeros(n)
        prepay_principal = np.zeros(n)

        balances[0] = self.balance

        for t in range(n):
            if balances[t] < 1.0:
                break

            # ── Step 1: Interest ─────────────────────────────────────
            interest[t] = balances[t] * self.net_monthly_rate

            # ── Step 2: Scheduled principal ──────────────────────────
            remaining_term = remaining_wam - t
            if remaining_term <= 1:
                # Final period: pay off remaining balance
                sched_principal[t] = balances[t]
            else:
                r = self.monthly_rate
                # Level-pay monthly payment for remaining balance
                monthly_payment = balances[t] * r / (1.0 - (1.0 + r) ** (-remaining_term))
                gross_interest = balances[t] * r
                sched_principal[t] = monthly_payment - gross_interest
                sched_principal[t] = max(sched_principal[t], 0.0)

            # ── Step 3: Prepayment ───────────────────────────────────
            # SMM is applied to the balance AFTER scheduled amortization
            remaining_after_sched = balances[t] - sched_principal[t]
            prepay_principal[t] = smm_path[t] * remaining_after_sched

            # ── Step 4: Update balance ───────────────────────────────
            balances[t + 1] = remaining_after_sched - prepay_principal[t]
            balances[t + 1] = max(balances[t + 1], 0.0)

        total_cashflow = interest + sched_principal + prepay_principal
        return interest, sched_principal, prepay_principal, total_cashflow, balances
