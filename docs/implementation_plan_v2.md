# Portfolio Optimizer Implementation Plan (Updated)

Based on your feedback and "Notes to AI," here is the revised implementation plan.

## 1. Revised Problem Formulation

### Objective Function
We assume a single-period optimization that is solved iteratively each day. We minimize the **Total Implementation Cost** (dollar terms) and **Risk Penalty** (dollar terms).

$$
\min_{x} \quad \underbrace{\text{DollarCost}(x)}_{\text{Market Impact}} + \lambda \cdot \underbrace{\text{Volatility}(S - x)}_{\text{Timing Risk}}
$$

Where:
- $x$: Vector of shares to trade **today**.
- $S$: Vector of current portfolio holdings (shares).
- $S - x$: Residual portfolio held overnight.

### Market Impact (Cost)
Calculated using the I-Star model parameters. We convert the basis point cost into dollars.

$$
\text{DollarCost}(x) = \sum_{i} \left( x_i \cdot P_i \cdot \text{ImpactBps}_i(x_i) \cdot 10^{-4} \right)
$$
(Note: $10^{-4}$ converts basis points to a decimal fraction).

### Timing Risk (Factor Model)
As noted, full covariance matrices are unstable for large portfolios. We will use a **Factor Risk Model**.
The variance of the residual portfolio $(S - x)$ is:

$$
\text{Variance} = w^T (B \Sigma_F B^T + D) w
$$

Where:
- $w$: Dollar value vector of the residual holdings ($w_i = (S_i - x_i) \cdot P_i$).
- $B$: Factor loading matrix ($N \times K$).
- $\Sigma_F$: Factor covariance matrix ($K \times K$).
- $D$: Specific (idiosyncratic) variance matrix ($N \times N$, diagonal).

The term in the objective is $\lambda \cdot \text{Volatility}$. Since $\lambda$ is a user-tunable parameter, this scales effectively with the cost term.
Typically, $\lambda \in [0.1, 5.0]$.

### Constraints
1.  **Trade Bounds**: $0 \le x_i \le S_i$.
2.  **Participation Rate (POV)**: $x_i \le 0.20 \cdot \text{ADV}_i$ (or user-defined limit).
3.  **Cash Balance (New)**: Ensure net cash flow respects current cash balance.
    $$ \sum (x_i^{sell} \cdot P_i) - \sum (x_i^{buy} \cdot P_i) + \text{Cash}_{current} \ge \text{MinCash} $$
    (Implemented as a linear constraint).

---

## 2. Architecture & Design

### component 1: Data Layer (`DataHandler`)
- **Inputs**:
    1.  `Portfolio CSV`: Ticker, Shares, Direction (Buy/Sell), Sector.
    2.  `Market Data CSV`: Ticker, Price, ADV, Volatility.
    3.  `Risk Model Data`:
        - `Factor Exposures CSV`: Ticker to Factor Loadings.
        - `Factor Covariance CSV`: Covariance matrix of factors.
        - `Idiosyncratic Risk`: Can be part of the market data or exposures file.
- **Preprocessing**:
    - Align all datasets by Ticker.
    - Fill missing ADV/Vol with **Sector Medians**.
    - Winsorize extreme outliers in Volatility/ADV.
    - Drop tickers with Critical Data missing (e.g. Price=0).

### component 2: Optimization Engine (`Optimizer`)
- **Class**: `PortfolioOptimizer`
- **Method**: `optimize_schedule(portfolio_state, risk_aversion_lambda)`
- **Logic**:
    1.  Construct Factor Risk Matrix components ($B, \Sigma_F, D$).
    2.  Define Objective Function: `Cost(x) + Lambda * Risk(S-x)`.
    3.  Define Constraints: Bounds, Max POV, Net Cash.
    4.  Run `scipy.optimize.minimize(method='SLSQP')`.
    5.  Return: Series of optimal trades $x^*$.
- **Heuristics**: If the solver fails or is too slow, we can implement a fallback heuristic (e.g. proportional scaling based on liquidity) as you suggested.

### component 3: Streamlit Interface (`app.py`)
- **Sidebar Configuration**:
    - File Uploads.
    - Risk Aversion Slider ($\lambda$).
    - Constraint Settings (Max POV %, Min Cash).
- **Dashboard**:
    - **Trade List**: Table of recommended trades for today.
    - **Cost/Risk Analysis**: Pie charts or Bar charts showing "Estimated Impact Cost" vs "Estimated Risk Penalty".
    - **Binding Constraints**: Highlight stocks where the optimal trade is hitting the Max POV limit.

---

## 3. Revised Action Plan

1.  **Generate Factor Data**: Update `generate_data.py` to ensure it generates Factor Loadings and Factor Covariance correctly for the Factor Model approach (Already partially done, will verify).
2.  **Implement `Optimizer`**: Build the class with the matrix algebra for $w^T (B \Sigma_F B^T + D) w$.
3.  **Implement `app.py`**: Build the UI.
4.  **Testing**: Verify "Cost USD" and "Risk USD" are on comparable magnitudes so $\lambda$ behaves intuitively.

I will now proceed to implement the backend optimization engine.


