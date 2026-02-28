import numpy as np
import scipy.optimize as sco
from src.market_impact import MarketImpactModel
from src.risk_model import FactorRiskModel

class PortfolioOptimizer:
    def __init__(self, data_handler):
        self.data_handler = data_handler
        # Extract data for convenience
        self.market_df = self.data_handler.merged_data
        
        if self.market_df is None:
            raise ValueError("DataHandler has no data. Call load_data() and process_data() first.")

        # Extract vectors
        self.tickers = self.market_df['Ticker'].values
        self.prices = self.market_df['Price'].values
        self.advs = self.market_df['ADV'].values
        self.vols = self.market_df['Volatility'].values
        self.orders = self.market_df['Shares'].values # This is total order size (S_total)
        
        # Determine Trade Direction (1 for Buy, -1 for Sell)
        self.directions = np.sign(self.orders)
        self.magnitudes = np.abs(self.orders)
        
        # Models
        self.impact_model = MarketImpactModel(self.advs, self.vols, self.prices)
        
        # Risk Model Setup
        B, Sigma_F, D = self.data_handler.get_factor_data()
        # D is standard deviation or variance? Usually variances in factor models.
        # But in data_handler.py line 78 I squared it: D = self.merged_data['SpecificRisk'].values ** 2
        
        # Also need initial holdings if we are minimizing total portfolio risk.
        # But typically implementation shortfall manages the risk of the RESIDUAL ORDER.
        # i.e. Risk(S - x). where S is total order, x is executed today.
        
        # We will use FactorRiskModel to calculate risk of (Order - Executed) i.e. Remaining.
        self.risk_model = FactorRiskModel(B, Sigma_F, D, self.prices)

    def objective_function(self, f, risk_aversion):
        """
        f: vector of fractions to execute today (0 <= f_i <= 1)
        """
        # 1. Executed Shares today
        executed_shares = f * self.magnitudes
        
        # Calculate Cost of Execution today
        # Note: Cost depends on Rate of Trading. 
        # We assume executed_shares happen over 1 day.
        # Cost is sum of individual stock costs.
        # Market Impact Model expects *unsigned* shares for impact magnitude
        # Since MarketImpactModel is vectorized, we pass the full array
        impact_cost_usd_array = self.impact_model.calculate_impact_dollar(executed_shares)
        impact_cost = np.sum(impact_cost_usd_array)
        
        # 2. Risk of Remaining Order
        # Remaining Shares = Total Order - Executed = (1 - f) * Order
        # The risk is the variance of holding these remaining shares overnight.
        remaining_shares_signed = (1 - f) * self.orders
        # Note: RiskModel expects SIGNED shares for portfolio variance (long/short offsets)       
        # Total Objective in Dollars
        # Risk Cost = Lambda * Volatility (Standard Deviation of Remaining Portfolio Value)
        # Note: Volatility = sqrt(Variance)
        risk_penalty = self.risk_model.calculate_volatility(remaining_shares_signed)
        
        return impact_cost + risk_aversion * risk_penalty

    def optimize(self, risk_aversion=0.2, max_pov=0.25, min_cash_balance=None):
        """
        Runs the optimization.
        :param risk_aversion: Lambda
        :param max_pov: Max percentage of ADV to trade
        :param min_cash_balance: (Optional) Constraint on net cash flow
        """
        n = len(self.magnitudes)
        # Initial guess: Trade all of order or Max POV
        x0 = np.minimum(0.5, max_pov * self.advs / (self.magnitudes + 1e-6))
        
        # Bounds: 0 <= f_i <= 1
        # Also constrained by Max POV: f_i * Order <= MaxPOV * ADV
        # f_i <= (MaxPOV * ADV) / Order
        upper_bounds = np.minimum(1.0, (max_pov * self.advs) / (self.magnitudes + 1e-6))
        bounds = [(0, ub) for ub in upper_bounds]
        
        constraints = []
        
        # Cash Constraint
        if min_cash_balance is not None:
            # Net Cash Flow = Sum(Executed * Price * Direction * -1) 
            # (Buying costs money (-), Selling gets money (+))
            # Direction: Buy=+1, Sell=-1. 
            # Flow = Executed * Price * (-Direction)
            # Flow + InitialCash >= MinCash
            # Simplified: Let's assume min_cash_balance refers to NET FLOW limit (e.g. max spend)
            # Let's implement: NetFlow >= min_cash_balance
            
            def cash_cons(f):
                executed = f * self.magnitudes # Unsigned amount
                # Real executed signed = executed * directions
                # Cash Flow = -1 * sum(Real executed * Price)
                cash_flow = -1 * np.sum(executed * self.directions * self.prices)
                return cash_flow - min_cash_balance
                
            constraints.append({'type': 'ineq', 'fun': cash_cons})

        # Optimization
        result = sco.minimize(
            self.objective_function,
            x0,
            args=(risk_aversion,),
            bounds=bounds,
            constraints=constraints,
        )
        
        # Parse Result
        optimal_f = result.x
        optimal_shares = optimal_f * self.magnitudes * self.directions
        
        # Metrics
        # Optimal Shares is SIGNED. We need magnitude for cost.
        cost_array = self.impact_model.calculate_impact_dollar(np.abs(self.orders * optimal_f))
        
        total_cost = np.sum(cost_array)
        
        # Risk of Remaining Order
        remaining_signed = (1 - optimal_f) * self.orders
        final_risk = self.risk_model.calculate_volatility(remaining_signed)
        
        return {
            'optimal_fractions': optimal_f,
            'optimal_shares': optimal_shares, # Signed
            'total_cost': total_cost,
            'residual_risk': final_risk,
            'success': result.success,
            'message': result.message
        }
