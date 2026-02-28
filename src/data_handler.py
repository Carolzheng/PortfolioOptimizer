import pandas as pd
import numpy as np

class DataHandler:
    def __init__(self):
        self.portfolio = None
        self.market_data = None
        self.factor_exposures = None
        self.factor_cov = None
        self.merged_data = None

    def load_data(self, portfolio_path, market_path, factor_exp_path, factor_cov_path):
        """
        Loads all required data files.
        """
        try:
            self.portfolio = pd.read_csv(portfolio_path)
            self.market_data = pd.read_csv(market_path)
            self.factor_exposures = pd.read_csv(factor_exp_path)
            # Factor Covariance might have index in the first column or not
            self.factor_cov = pd.read_csv(factor_cov_path, index_col=0)
            
            # Simple validation
            required_cols_port = ['Ticker', 'Shares']
            if not all(col in self.portfolio.columns for col in required_cols_port):
                raise ValueError(f"Portfolio CSV missing required columns: {required_cols_port}")
            
            return True
        except Exception as e:
            print(f"Error loading data: {e}")
            return False

    def process_data(self):
        """
        Merges and cleans data.
        1. Merge Portfolio with Market Data and Factor Exposures on Ticker.
        2. Fill missing Price/ADV/Vol with Sector Medians (if Sector exists).
        3. Winsorize Volatility.
        """
        if self.portfolio is None:
            return None

        # 1. Merge
        # Inner join to ensure we have market data for what we want to trade
        df = self.portfolio.merge(self.market_data, on='Ticker', how='inner')
        df = df.merge(self.factor_exposures, on='Ticker', how='inner')
        
        # 2. Cleaning
        # Convert Price, ADV, Volatility to numeric, coercing errors
        cols_to_numeric = ['Price', 'ADV', 'Volatility']
        for col in cols_to_numeric:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Fill missing with median (simple approach) or drop
        # For this implementation, we drop rows with critical missing data (Price, ADV)
        # But we fill Volatility with median
        if 'Volatility' in df.columns:
            median_vol = df['Volatility'].median()
            df['Volatility'] = df['Volatility'].fillna(median_vol)
            
            # Winsorize Volatility (Cap at 1.5, Floor at 0.05)
            df['Volatility'] = df['Volatility'].clip(lower=0.05, upper=1.5)

        # Drop rows where Price or ADV is NaN or 0
        df = df[(df['Price'] > 0) & (df['ADV'] > 0)]
        
        self.merged_data = df.reset_index(drop=True)
        return self.merged_data

    def get_factor_data(self):
        """
        Returns factor loadings matrix (B) and specific risk (D) aligned with merged data.
        """
        if self.merged_data is None:
            return None, None, None

        # Extract columns that are in the covariance matrix index
        factor_names = self.factor_cov.index.tolist()
        
        # Check if these columns exist in merged_data
        missing_factors = [f for f in factor_names if f not in self.merged_data.columns]
        if missing_factors:
            raise ValueError(f"Merged data is missing factor columns: {missing_factors}")
            
        B = self.merged_data[factor_names].values
        
        # Specific Risk
        if 'SpecificRisk' in self.merged_data.columns:
            D = self.merged_data['SpecificRisk'].values ** 2 # Variances
        else:
            # Default to some small number if missing
            D = np.full(len(self.merged_data), 0.1**2)
            
        return B, self.factor_cov.values, D
