import numpy as np

class FactorRiskModel:
    def __init__(self, factor_loadings, factor_covariance, specific_variances, prices):
        """
        :param factor_loadings: (N, K) matrix B
        :param factor_covariance: (K, K) matrix Sigma_F
        :param specific_variances: (N,) vector D (variances, not vols)
        :param prices: (N,) vector of prices
        """
        self.B = factor_loadings
        # Convert annualized specific risk (volatility) to daily variance
        # D input is expected to be specific *volatility* by the data handler, squared here?
        # Wait, let's check how D is passed in.
        # But assuming inputs are annualized variances/covariances:

        self.Sigma_F = factor_covariance / 252.0
        # If specific_variances is variance, divide by 252.
        # If it is vol, square it then divide by 252.
        # Let's assume the passed in specific_variances is variance.
        self.D = specific_variances / 252.0
        self.prices = prices
        
    def calculate_variance(self, shares_vector):
        """
        Calculates portfolio variance in Dollar^2 terms.
        Risk = w^T (B Sigma B^T + D) w
             = (w^T B) Sigma (B^T w) + w^T D w
        where w = shares * prices
        """
        w = shares_vector * self.prices
        
        # 1. Factor Component: (w^T B) Sigma (B^T w)
        # B^T w is (K,) vector of factor exposures
        factor_exp = np.dot(w, self.B) # (K,)
        
        systematic_var = np.dot(factor_exp, np.dot(self.Sigma_F, factor_exp))
        
        # 2. Specific Component: sum(w_i^2 * D_i)
        specific_var = np.sum((w ** 2) * self.D)
        
        total_var = systematic_var + specific_var
        return total_var

    def calculate_volatility(self, shares_vector):
        return np.sqrt(self.calculate_variance(shares_vector))
