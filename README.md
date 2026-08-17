# Agency MBS Pass-Through Pricing Engine with OAS Calculation

A quantitative pricing model for agency mortgage-backed securities (MBS) that computes Option Adjusted Spread (OAS), effective duration, convexity, and prepayment sensitivity using Monte Carlo simulation.

-----

## Project Overview

Agency MBS are pools of home mortgages packaged into securities by GSEs like Fannie Mae and Freddie Mac. Unlike regular bonds, MBS cash flows are uncertain because borrowers can prepay their mortgages at any time. This prepayment optionality makes standard yield measures misleading.

This project builds a full pricing pipeline that:

- Models borrower prepayment behaviour using the PSA benchmark
- Simulates interest rate paths using the Hull-White 1-factor model
- Projects monthly cash flows on each rate path
- Computes OAS as the spread that equates model price to market price
- Derives effective duration, convexity, and prepayment VEGA

-----

## Key Concepts

**PSA Prepayment Model**
The Public Securities Association benchmark models the Conditional Prepayment Rate (CPR) ramping from 0% to 6% over 30 months then staying flat. A refinancing incentive S-curve multiplier adjusts CPR based on the difference between the pool coupon (WAC) and current market rates.

**Hull-White Interest Rate Model**
A one-factor mean-reverting short rate model calibrated to the current yield curve. Generates thousands of plausible rate paths under the risk-neutral measure for Monte Carlo pricing.

**Option Adjusted Spread**
OAS is the constant spread added to each simulated rate path such that the average discounted present value of cash flows equals the market price. It strips out the cost of the prepayment option from the nominal spread:

```
OAS = Z-Spread - Option Cost
```

**Negative Convexity**
When rates fall, prepayments accelerate and cap price upside. When rates rise, prepayments slow and extend duration. This asymmetric behaviour produces negative convexity unique to MBS.

-----

## Project Structure

```
mbs_pricing_engine/
│
├── prepayment_model.py   # PSA benchmark + refinancing incentive S-curve
├── rate_model.py         # Hull-White 1-factor short rate model
├── cashflow_engine.py    # Monthly cash flow projection for pass-through MBS
├── oas_calculator.py     # Monte Carlo OAS via bisection search
├── risk_metrics.py       # Effective duration, convexity, prepayment VEGA
├── main.py               # Full pipeline demonstration with output tables
└── requirements.txt
```

-----

## How to Run

```bash
pip install -r requirements.txt
python main.py
```

Expected runtime: 60 to 90 seconds (5,000 Monte Carlo paths)

-----

## Sample Output

```
AGENCY MBS PRICING ENGINE
Hull-White Monte Carlo | OAS | Duration | Convexity

Pool Characteristics
──────────────────────────────────────────────────────────────
Original Balance     :     $1,000,000
WAC                  :          6.500%  (Gross)
Net Coupon           :          6.250%  (After 25bps servicing)
WAM                  :            360  months (original)
Seasoning            :             24  months
Remaining WAM        :            336  months (28.0 years)
Market Price         :          98.25  (% of par)

OAS Decomposition
──────────────────────────────────────────────────────────────
Z-Spread             :          112.4  bps
OAS                  :           87.6  bps
Option Cost          :           24.8  bps
Model Price (check)  :          98.247 % par

Risk Sensitivities
──────────────────────────────────────────────────────────────
Effective Duration   :          4.823  years
Effective Convexity  :         -1.340  (NEGATIVE - typical for MBS)
Prepayment VEGA      :         -0.312  pts per 10% PSA shift
```

-----

## Parameters You Can Change

In `main.py`, modify the `POOL` and `HW_PARAMS` dictionaries:

|Parameter   |Description              |Default   |
|------------|-------------------------|----------|
|balance     |Pool original balance    |$1,000,000|
|wac         |Weighted Average Coupon  |6.5%      |
|wam         |Weighted Average Maturity|360 months|
|age         |Pool seasoning           |24 months |
|market_price|Price as % of par        |98.25     |
|r0          |Current short rate       |5.25%     |
|a           |Mean reversion speed     |0.15      |
|sigma       |Short rate volatility    |0.95%     |

-----

## Skills Demonstrated

- Fixed income cash flow modelling
- Stochastic interest rate simulation (Hull-White)
- Monte Carlo methods with antithetic variates
- Numerical root-finding via bisection
- MBS risk metrics: OAS, duration, convexity, VEGA
- Python: NumPy, object-oriented design