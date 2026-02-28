# Portfolio Execution Optimizer

This project implements a single-period trade scheduling optimizer. It helps traders decide how much of a target order to execute today versus holding overnight, balancing **Market Impact Cost** against **Timing Risk**.

## Methodology

### 1. Market Impact Cost (I-Star Model)
We estimate the implementation shortfall using a variant of the I-Star model. The cost is calculated in **Dollars ($)**.

$$
Cost = \sum_{i} |x_i| \cdot P_i \cdot MI_{bps}(x_i) \cdot 10^{-4}
$$

Where $MI_{bps}$ is the instantaneous impact in basis points:
$$I^{*} = a_1 \cdot \left(\frac{|x_i|}{ADV_i}\right)^{a_2} \cdot \sigma_i^{a_3}$$
$$MI_{bps} = b_1 \cdot I^{*} \cdot \left(\frac{|x_i|}{ADV_i}\right)^{a_4} + (1 - b_1) \cdot I^{*}$$

- $x_i$: Shares to trade today.
- $ADV_i$: Average Daily Volume.
- $\sigma_i$: Annualized Volatility.

### 2. Timing Risk (Factor Model)
We minimize the risk of the **residual portfolio** (the portion of the order *not* executed today). To scale efficiently for large portfolios, we use a **Factor Risk Model**.

$$
Risk = \lambda \cdot \text{Volatility}(Order - Executed)
$$

$$
\text{Variance}(R) = w^T (B \Sigma_F B^T + D) w
\text{Volatility}(R) = \sqrt{\text{Variance}(R)}
$$

Where:
- $w$: Dollar value vector of remaining shares ($R \cdot P$).
- $B$: Factor Loadings ($N \times K$).
- $\Sigma_F$: Factor Covariance Matrix ($K \times K$).
- $D$: Specific Idiosyncratic Variance ($N \times N$ diagonal).
- $\lambda$: Risk Aversion Parameter (User input).

### 3. Optimization
We solve the following constrained optimization problem:

$$
\min_{x} \quad \text{Total Cost}(x) + \lambda \cdot \text{Residual Risk}(S - x)
$$

**Subject to:**
- $0 \le |x_i| \le |S_i|$ (Cannot over-trade).
- $|x_i| \le \text{MaxPOV} \times ADV_i$ (Liquidity constraint).
- **Net Cash Flow Constraint** (Optional): Ensuring trade proceeds meet a minimum requirement.

---

## Project Structure

- `app.py`: Streamlit Frontend Application
- `generate_data.py`: Script to generate synthetic test data
- `src/`: Backend logic modules
    - `data_handler.py`: Data loading and cleaning
    - `market_impact.py`: I-Star Impact Model implementation
    - `risk_model.py`: Factor Risk Model implementation
    - `optimizer.py`: Optimization Engine (Scipy)
- `docs/`: Documentation

## How to Run

### 1. Prerequisite
Ensure you have Python installed.

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate Synthetic Data
Run the generation script to create the necessary CSV files (`portfolio.csv`, `market_data.csv`, etc.).
```bash
python generate_data.py
```

### 4. Run the Application
Launch the Streamlit dashboard:
```bash
streamlit run app.py
```

## Usage
1.  **Sidebar**:
    -   **Data Inputs**: Upload your own CSVs or use the generated defaults.
    -   **Parameters**:
        -   **Risk Aversion ($\lambda$)**: Controls the trade-off. 
            -   Higher $\lambda$ $\to$ Penalizes Risk $\to$ Trades Faster (to reduce holding risk).
            -   Lower $\lambda$ $\to$ Penalizes Cost $\to$ Trades Slower (to reduce impact).
        -   **Max POV**: Limits the participation rate (e.g., 10% of ADV).
2.  **Run Optimization**: Click the button to calculate the optimal schedule.
3.  **Analyze**: View the trade list, estimated costs, and risk contribution.



