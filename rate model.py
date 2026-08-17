"""
rate_model.py
=============
Hull-White 1-Factor Short Rate Model.

Background
----------
The Hull-White model is the industry standard for interest rate simulation
in MBS pricing. It extends the Vasicek model by allowing time-dependent
drift, ensuring the model is calibrated to the current yield curve.

Stochastic Differential Equation:
    dr(t) = [θ(t) - a·r(t)] dt + σ·dW(t)

where:
    θ(t) : time-varying drift, calibrated to the initial forward rate curve
    a     : mean reversion speed (how fast rates revert to equilibrium)
    σ     : short rate volatility
    dW(t) : Brownian motion increment

In this implementation, for simplicity, we use constant θ = a × r_long_run,
which corresponds to a flat initial yield curve. In a production system,
θ(t) is bootstrapped from the SOFR OIS curve.

Discretization (Euler-Maruyama):
    r(t+dt) = r(t) + [θ - a·r(t)]·dt + σ·√dt·Z
where Z ~ N(0,1)

Key intuition:
    - Large 'a'  → fast mean reversion, tighter distribution of rates
    - Large 'σ'  → wide distribution, more rate path variability
    - Both affect prepayments and therefore MBS price/OAS
"""

import numpy as np


class HullWhiteModel:
    """
    Hull-White 1-Factor Short Rate Model.

    Simulates risk-neutral short rate paths for MBS Monte Carlo pricing.
    """

    def __init__(self,
                 a: float = 0.15,
                 sigma: float = 0.010,
                 r0: float = 0.05,
                 r_long_run: float = None):
        """
        Parameters
        ----------
        a          : Mean reversion speed. Typical range: 0.05 – 0.30.
                     Calibrated from swaption vols in practice.
        sigma      : Short rate vol (annualized). Typical: 0.005 – 0.015.
                     Calibrated from ATM swaption implied vols.
        r0         : Initial short rate (e.g., 0.05 for 5%).
                     Use current SOFR overnight rate.
        r_long_run : Long-run equilibrium rate.
                     If None, set to r0 (flat curve assumption).
        """
        self.a = a
        self.sigma = sigma
        self.r0 = r0
        self.r_long_run = r_long_run if r_long_run is not None else r0
        # θ = a × long-run rate  (from the HW closed form)
        self.theta = self.a * self.r_long_run

    def simulate_paths(self,
                       n_paths: int,
                       n_months: int,
                       dt: float = 1.0 / 12.0,
                       seed: int = 42,
                       antithetic: bool = True) -> np.ndarray:
        """
        Simulate short rate paths using Euler-Maruyama scheme.

        Antithetic variates: pairs each random draw Z with its mirror -Z.
        This cuts Monte Carlo variance in half with no extra model evaluations.

        Parameters
        ----------
        n_paths    : Number of Monte Carlo paths
        n_months   : Projection horizon in months
        dt         : Time step (default: monthly = 1/12)
        seed       : Random seed for reproducibility
        antithetic : Use antithetic variates (recommended)

        Returns
        -------
        paths : ndarray of shape (n_paths, n_months + 1)
                paths[:, 0] = r0 (initial rate)
                paths[:, t] = short rate at month t
        """
        np.random.seed(seed)
        sqrt_dt = np.sqrt(dt)

        if antithetic:
            half = n_paths // 2
            paths = np.zeros((n_paths, n_months + 1))
            paths[:, 0] = self.r0

            for t in range(n_months):
                Z = np.random.standard_normal(half)
                Z_full = np.concatenate([Z, -Z])  # Antithetic pairs
                drift = (self.theta - self.a * paths[:, t]) * dt
                diffusion = self.sigma * sqrt_dt * Z_full
                paths[:, t + 1] = paths[:, t] + drift + diffusion
                # Floor at -2% to prevent extreme negative rates
                paths[:, t + 1] = np.maximum(paths[:, t + 1], -0.02)
        else:
            paths = np.zeros((n_paths, n_months + 1))
            paths[:, 0] = self.r0
            for t in range(n_months):
                Z = np.random.standard_normal(n_paths)
                drift = (self.theta - self.a * paths[:, t]) * dt
                diffusion = self.sigma * sqrt_dt * Z
                paths[:, t + 1] = paths[:, t] + drift + diffusion
                paths[:, t + 1] = np.maximum(paths[:, t + 1], -0.02)

        return paths

    def discount_factor_path(self,
                             rate_path: np.ndarray,
                             dt: float = 1.0 / 12.0) -> np.ndarray:
        """
        Compute cumulative discount factors along a single rate path.

        D(0, t) ≈ exp(- Σ_{s=0}^{t-1} r_s · dt)

        Parameters
        ----------
        rate_path : 1D array of monthly short rates (length = n_months + 1)
        dt        : Time step

        Returns
        -------
        1D array of discount factors, length = n_months + 1
        D[0] = 1.0 (no discounting at t=0)
        D[t] = discount factor from 0 to month t
        """
        cum_integral = np.cumsum(rate_path[:-1] * dt)  # Use rates at start of each period
        discount = np.concatenate([[1.0], np.exp(-cum_integral)])
        return discount
