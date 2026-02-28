import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to path
sys.path.append(os.getcwd())

# Set plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# Import our custom modules
from src.data_handler import DataHandler
from src.market_impact import MarketImpactModel
from src.risk_model import FactorRiskModel
from src.optimizer import PortfolioOptimizer

# Initialize DataHandler
handler = DataHandler()

# Load data paths
data_dir = 'data'
files = {
    'portfolio': os.path.join(data_dir, 'portfolio.csv'),
    'market': os.path.join(data_dir, 'market_data.csv'),
    'exposure': os.path.join(data_dir, 'factor_exposures.csv'),
    'covariance': os.path.join(data_dir, 'factor_covariance.csv')
}

# Check if files exist
if all(os.path.exists(p) for p in files.values()):
    handler.load_data(files['portfolio'], files['market'], files['exposure'], files['covariance'])
    handler.process_data()
    print("Data loaded successfully.")
    print(f"Num Assets: {len(handler.merged_data)}")
else:
    print("Data files not found. Creating synthetic data for demonstration.")
    # Implement synthetic data creation if needed, but we assume files exist based on workspace info.

# Initialize Risk Model
# We need the data from the handler
B, Sigma_F, D = handler.get_factor_data()
prices = handler.merged_data['Price'].values
risk_model = FactorRiskModel(B, Sigma_F, D, prices)

# Let's consider the total risk of holding the FULL order
shares_to_hold = handler.merged_data['Shares'].values # Signed
variance = risk_model.calculate_variance(shares_to_hold)
volatility = risk_model.calculate_volatility(shares_to_hold)

print(f"Total Portfolio Variance (Risk): ${variance:,.0f}")
print(f"Total Portfolio Volatility (1-Day): ${volatility:,.0f}")

# Analyze Risk Cost for different Lambdas
print("\n--- Risk Cost Analysis ---")
lambda_values = [0.05, 0.1, 0.2, 0.5, 1.0]
for lam in lambda_values:
    risk_cost = lam * volatility
    print(f"Lambda: {lam:.1e} | Risk Cost (Lam * Vol): ${risk_cost:,.2f}")

# Select a stock
stock_data = handler.merged_data.iloc[0]
ticker = stock_data['Ticker']
adv = stock_data['ADV']
vol = stock_data['Volatility']
price = stock_data['Price']

print(f"Analyzing {ticker}: ADV={adv:,.0f}, Vol={vol:.2%}, Price={price}")

# Initialize Impact Model
impact_model = MarketImpactModel(adv, vol, price)

# Define range of Order Sizes (% of ADV)
pov_range = np.linspace(0.01, 0.50, 100) # 1% to 50%
shares_range = pov_range * adv

# Calculate Cost
costs_bps = impact_model.calculate_impact_bps(shares_range)
costs_usd = impact_model.calculate_impact_dollar(shares_range)

# Settings
lambda_param = 1.0  # Adjusted for Volatility (was 1e-6 for Variance)
stock_idx = 0
ticker = handler.merged_data.iloc[stock_idx]['Ticker']
adv = handler.merged_data.iloc[stock_idx]['ADV']
price = handler.merged_data.iloc[stock_idx]['Price']

# Define different order sizes relative to ADV
order_percentages = [0.10, 0.50, 1.00]  # 10%, 50%, 100% ADV
fractions = np.linspace(0, 1, 100)  # Fraction of order executed from 0 to 100%

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for i, pct in enumerate(order_percentages):
    total_shares = pct * adv

    # Calculate costs for each fraction
    # 1. Impact Cost (of executed shares)
    executed_shares = fractions * total_shares
    impact_costs = impact_model.calculate_impact_dollar(executed_shares)

    # 2. Risk Cost (of remaining shares)
    remaining_shares = (1 - fractions) * total_shares

    risk_costs = []
    # Create valid full-size vectors for the risk model call, but only populate single stock
    full_shares_template = np.zeros(len(handler.merged_data))

    for rem in remaining_shares:
        current_vec = full_shares_template.copy()
        current_vec[stock_idx] = rem
        # Volatility ($)
        vol = risk_model.calculate_volatility(current_vec)
        # Risk Cost = Lambda * Volatility
        risk_costs.append(lambda_param * vol)

    risk_costs = np.array(risk_costs)
    total_costs = impact_costs + risk_costs

# Re-initialize to reset any manual changes
optimizer = PortfolioOptimizer(handler)
# set cash balance to 0


print("Portfolio Assets:", optimizer.tickers)
print("Order Sizes (Shares):", optimizer.orders)

# Run Optimization with a "Balanced" Lambda
balanced_lambda = 1
res = optimizer.optimize(risk_aversion=balanced_lambda, min_cash_balance=-10000000)

print(f"Success: {res['success']}")
print(f"Total Cost: ${res['total_cost']:,.2f}")
print(f"Residual Risk: {res['residual_risk']:,.2f}")

# Visualize Allocation
df_alloc = pd.DataFrame({
    'Ticker': optimizer.tickers,
    'OrderSize': optimizer.orders,
    'TradeFraction': res['optimal_fractions'],
    'TradeShares': res['optimal_shares']
})

plt.figure(figsize=(10, 5))
sns.barplot(data=df_alloc, x='Ticker', y='TradeFraction')
plt.ylabel('Fraction to Trade Today')
plt.title(f'Optimal Schedule (Lambda={balanced_lambda:.2f})')
plt.ylim(0, 1.1)
plt.show()

# --- Detailed Analysis ---

# 0. Stock Information & Factor Exposures
# Get Factor Exposures
B, _, _ = handler.get_factor_data()
factor_names = handler.exposure_df.columns if hasattr(handler, 'exposure_df') else [f'Factor_{i}' for i in range(B.shape[1])]
factor_exposures_df = pd.DataFrame(B, columns=factor_names, index=optimizer.tickers)

# 1. Impact Cost and Risk Breakdown
# Impact Cost per stock
impact_costs = optimizer.impact_model.calculate_impact_dollar(np.abs(res['optimal_shares']))

# Risk Contribution (Marginal) - Approximate breakdown
# The risk is portfolio level, but we can look at the 'Risk Amount' (Volatility * Position) if held individually
remaining_shares = (1 - res['optimal_fractions']) * optimizer.orders
individual_risk_usd = remaining_shares * optimizer.prices * optimizer.vols

# Compile Detail DataFrame
details_df = pd.DataFrame({
    'Price': optimizer.prices,
    'ADV': optimizer.advs,
    'Volatility_Daily': optimizer.vols,
    'Full_Order_Shares': optimizer.orders,
    'Full_Order_Value': optimizer.orders * optimizer.prices,
    'Executed_Shares': res['optimal_shares'],
    'Executed_Value': res['optimal_shares'] * optimizer.prices,
    'Impact_Cost_USD': impact_costs,
    'Impact_Cost_bps': (impact_costs / (np.abs(res['optimal_shares'] * optimizer.prices) + 1e-9)) * 10000,
    'Individual_Residual_Risk_Proxy': individual_risk_usd
}, index=optimizer.tickers)

# Merge with Factor Exposures
full_details = pd.concat([details_df, factor_exposures_df], axis=1)

print("\n--- Detailed Stock Analysis ---")

full_details.to_clipboard()
# 2. Total Buy and Sell Amounts
total_buy_value = details_df[details_df['Executed_Value'] > 0]['Executed_Value'].sum()
total_sell_value = details_df[details_df['Executed_Value'] < 0]['Executed_Value'].sum() # Will be negative
net_flow = total_buy_value + total_sell_value

print("\n--- Execution Summary ---")
print(f"Total Buy Value:  ${total_buy_value:,.2f}")
print(f"Total Sell Value: ${total_sell_value:,.2f}")
print(f"Net Cash Flow:    ${net_flow:,.2f}")

