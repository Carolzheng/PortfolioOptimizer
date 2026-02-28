import pandas as pd
import numpy as np
import json
import os

def generate_synthetic_data(num_stocks=50, 
                          filename_portfolio='portfolio.csv', 
                          filename_market='market_data.csv',
                          filename_factor_exp='factor_exposures.csv',
                          filename_factor_cov='factor_covariance.csv'):
    
    np.random.seed(42)
    
    # 1. Generate Tickers
    tickers = [f"TICKER_{i:03d}" for i in range(num_stocks)]
    sectors = np.random.choice(['Tech', 'Finance', 'Energy', 'Healthcare', 'Consumer'], num_stocks)
    
    # 2. Generate Portfolio (Orders to Execute)
    # Direction: -1 (Sell), 1 (Buy)
    directions = np.random.choice([-1, 1], num_stocks)
    # Order Size: 1k to 50k
    shares_order = np.random.randint(1000, 50000, num_stocks) * directions
    
    portfolio_df = pd.DataFrame({
        'Ticker': tickers,
        'Shares': shares_order, # Positive = Buy, Negative = Sell
        'Sector': sectors
    })
    
    # 3. Generate Market Data
    price = np.round(np.random.uniform(10, 200, num_stocks), 2)

    # Assume ADV shares are log-normally distributed
    log_mean = np.log(1_000_000)  # median ~1M shares
    log_sigma = 0.9               # controls dispersion
    adv_shares = np.random.lognormal(mean=log_mean, sigma=log_sigma, size=num_stocks).astype(int)

    # Keep values in a practical range
    adv_shares = np.clip(adv_shares, 50_000, 20_000_000)

    # Optional: implied ADV in dollars from simulated shares
    adv_value = adv_shares * price
    # Volatility (Annualized): 10% - 60%
    volatility = np.round(np.random.uniform(0.1, 0.6, num_stocks), 4)
    
    market_df = pd.DataFrame({
        'Ticker': tickers,
        'Price': price,
        'ADV': adv_shares,
        'Volatility': volatility
    })
    
    # 4. Generate Factor Model Data
    factor_names = ['Market', 'Size', 'Value', 'Momentum']
    num_factors = len(factor_names)
    
    # Factor Exposures (Betas)
    exposures = np.random.normal(0, 0.5, (num_stocks, num_factors))
    exposures[:, 0] = np.random.normal(1.0, 0.2, num_stocks) # Market Beta ~ 1
    
    # Specific (Idiosyncratic) Risk
    specific_risk = np.random.uniform(0.05, 0.20, num_stocks)
    
    factor_exp_df = pd.DataFrame(exposures, columns=factor_names)
    factor_exp_df.insert(0, 'Ticker', tickers)
    factor_exp_df['SpecificRisk'] = specific_risk
    
    # Factor Covariance Matrix (Cov = A A^T)
    # Create simple correlation-like structure
    A = np.random.rand(num_factors, num_factors)
    cov_matrix = np.dot(A, A.T) * 0.005  # Scale down
    # Ensure reasonable diagonal (variance ~ 0.02 to 0.04)
    np.fill_diagonal(cov_matrix, np.abs(np.diag(cov_matrix)) + 0.01)

    factor_cov_df = pd.DataFrame(cov_matrix, index=factor_names, columns=factor_names)

    # 5. Save Data to data folder
    fpath = 'data/'
    if not os.path.exists(fpath):
        os.makedirs(fpath)
    # save to data/ folder with specified filenames
    print(f"Generating {filename_portfolio}...")
    portfolio_df.to_csv(fpath + filename_portfolio, index=False)
    
    print(f"Generating {filename_market}...")
    market_df.to_csv(fpath + filename_market, index=False)
    
    print(f"Generating {filename_factor_exp}...")
    factor_exp_df.to_csv(fpath + filename_factor_exp, index=False)
    
    print(f"Generating {filename_factor_cov}...")
    factor_cov_df.to_csv(fpath + filename_factor_cov)

    print("Done!")

if __name__ == "__main__":
    generate_synthetic_data()
