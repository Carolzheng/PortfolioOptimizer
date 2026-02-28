import streamlit as st
import pandas as pd
import numpy as np
import os

from src.data_handler import DataHandler
from src.optimizer import PortfolioOptimizer

st.set_page_config(page_title="Portfolio Execution Optimizer", layout="wide")

st.title("Portfolio Execution Optimizer")

# Sidebar Configuration
st.sidebar.header("Configuration")

# Define Data Paths
DATA_DIR = 'data'
DEFAULT_PORTFOLIO = os.path.join(DATA_DIR, 'portfolio.csv')
MARKET_DATA = os.path.join(DATA_DIR, 'market_data.csv')
FACTOR_EXP = os.path.join(DATA_DIR, 'factor_exposures.csv')
FACTOR_COV = os.path.join(DATA_DIR, 'factor_covariance.csv')

# Check if system data exists
system_data_exists = all(os.path.exists(f) for f in [MARKET_DATA, FACTOR_EXP, FACTOR_COV])

st.sidebar.subheader("Portfolio Input")

if not system_data_exists:
    st.sidebar.error("System data (Market/Risk) missing in data/ folder. Please run generate_data.py first.")
    st.stop()

# Input Mode Selection
input_mode = st.sidebar.radio("Select Mode", ["Upload Portfolio", "Use Demo Portfolio"])

portfolio_path = None

if input_mode == "Upload Portfolio":
    uploaded_port = st.sidebar.file_uploader("Upload Portfolio CSV", type='csv')
    if uploaded_port:
        # Save uploaded file to a temp location or use directly
        # For simplicity, we can save it to data/uploaded_portfolio.csv
        portfolio_path = os.path.join(DATA_DIR, 'uploaded_portfolio.csv')
        # Ensure data directory exists
        if not os.path.exists(DATA_DIR):
            os.makedirs(DATA_DIR)
        pd.read_csv(uploaded_port).to_csv(portfolio_path, index=False)
        st.sidebar.success("Portfolio Uploaded")
    else:
        st.sidebar.info("Awaiting portfolio upload...")

else: # Demo
    if os.path.exists(DEFAULT_PORTFOLIO):
        portfolio_path = DEFAULT_PORTFOLIO
        st.sidebar.success(f"Using default portfolio from {DEFAULT_PORTFOLIO}")
    else:
        st.sidebar.error("Default portfolio not found.")

# Data Ready Check
data_ready = portfolio_path is not None and os.path.exists(portfolio_path)

# 2. Optimization Parameters
st.sidebar.subheader("Parameters")
risk_aversion = st.sidebar.number_input("Risk Aversion (Lambda)", 
                                        min_value=0.0, max_value=10.0, 
                                        value=0.50, format="%.2f")
max_pov = st.sidebar.slider("Max POV (Participation Rate)", 0.01, 0.50, 0.10)
min_cash = st.sidebar.number_input("Min Cash Balance Impact ($)", value=0.0)

# Main Execution
if st.button("Run Optimization"):
    if not data_ready:
        st.error("Please provide a portfolio to proceed.")
    else:
        with st.spinner("Running Optimization..."):
            try:
                # Initialize Handler
                handler = DataHandler()
                
                # Load Data
                # Use the paths determined above
                handler.load_data(portfolio_path, MARKET_DATA, FACTOR_EXP, FACTOR_COV)

                # Process
                df = handler.process_data()
                if df is None:
                    st.error("Data processing failed.")
                else:
                    # Initialize Optimizer
                    opt = PortfolioOptimizer(handler)
                    
                    # Run
                    res = opt.optimize(risk_aversion=risk_aversion, 
                                     max_pov=max_pov, 
                                     min_cash_balance=min_cash)
                    
                    if res['success']:
                        st.success("Optimization Successful!")
                        
                        # Display Metrics
                        col1, col2, col3 = st.columns(3)
                        col1.metric("Total Execution Cost ($)", f"${res['total_cost']:,.2f}")
                        col2.metric("Residual Risk (Variance $^2)", f"${res['residual_risk']:,.0f}")
                        col3.metric("Effective Risk (Std Dev $)", f"${np.sqrt(res['residual_risk']):,.2f}")
                        
                        # Results Table
                        results_df = pd.DataFrame({
                            'Ticker': df['Ticker'],
                            'Order Size': df['Shares'],
                            'Trade Size': res['optimal_shares'],
                            'Fraction Executed': res['optimal_fractions'],
                            'Price': df['Price'],
                            'ADV': df['ADV']
                        })
                        
                        results_df['Trade % ADV'] = (np.abs(results_df['Trade Size']) / results_df['ADV']) * 100
                        results_df['Est Cost ($)'] = 0.0 # Placeholder
                        # We can calculate individual costs if we expose the method
                        # For now just show table
                        
                        st.subheader("Trade Schedule")
                        st.dataframe(results_df.style.format({
                            'Order Size': "{:,.0f}",
                            'Trade Size': "{:,.0f}",
                            'Fraction Executed': "{:.1%}",
                            'Price': "${:.2f}",
                            'Trade % ADV': "{:.2f}%"
                        }))
                        
                        # Charts
                        st.subheader("Analysis")
                        chart_data = results_df[['Ticker', 'Trade Size']].set_index('Ticker')
                        st.bar_chart(np.abs(chart_data))
                        
                    else:
                        st.error(f"Optimization Failed: {res['message']}")
                        
            except Exception as e:
                st.error(f"An error occurred: {str(e)}")
                st.write(e) # Debug info

# Instructions
st.markdown("""
---
**How to use:**
1. Ensure synthetic data is generated (run `python generate_data.py`).
2. Adjust Risk Aversion (Lambda). Higher Lambda = Slower trading (lower cost, higher risk penalty?). 
   - Wait, `Min(Cost + Lambda * Risk)`. 
   - Higher Lambda -> Higher penalty for Risk -> Minimize Risk -> Trade FASTER! (To reduce holding risk).
   - Lower Lambda -> Minimize Cost -> Trade SLOWER! (To reduce impact).
3. Set Max POV to constrain volume participation.
""")
