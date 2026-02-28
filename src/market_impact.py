import numpy as np
import pandas as pd
import json

class MarketImpactModel:
    def __init__(self, adv, volatility, price=1.0, parameters_file=None):
        self.adv = np.maximum(adv, 1e-6) # Avoid division by zero
        self.volatility = volatility
        self.price = price
        # Default Parameters (US Large Cap from I-Star typically)
        # If file provided, could load specific region params
        # Using hardcoded US_Large for simplicity
        self.params = {
            'a1': 1200, # Coefficient
            'a2': 0.75,    # Exponent for Size/ADV
            'a3': 0.7,    # Exponent for Volatility
            'b1': 0.86,    # Portion of temporary impact?
            'a4': 0.5     # Exponent for POV in MI specific term
        }
    
    def calculate_impact_bps(self, shares_to_trade):
        """
        Calculates Market Impact in Basis Points.
        I* = a1 * (S/ADV)^a2 * sigma^a3
        MI = b1 * I* * POV^a4 + (1-b1) * I*
        
        Where S = shares_to_trade (daily)
        POV = S / ADV
        """
        # Ensure non-negative for fractional powers
        s = np.abs(shares_to_trade)
        # Below we have an assumption that pov = adv, i.e. we trade the order as VWAP. Obviously 
        # we can trade quicker so that pov > adv. We cannot trade slower than adv as that means 
        # we cannot finish, contrary to the assumption that we will finish the order in a day.
        pov = s / self.adv
        # 1. Instantaneous Impact I*
        # Note: Volatility should be annualized. 
        # a2 is exponent for (S/ADV). Standard is 0.5 - 0.7.
        i_star = self.params['a1'] * (pov ** self.params['a2']) * (self.volatility ** self.params['a3'])
        
        # 2. Total Market Impact MI (bps)
        # b1 * I* * POV^a4 + (1-b1) * I*
        # If a4 is not 0, this adds convexity w.r.t POV
        mi_bps = self.params['b1'] * i_star * (pov ** self.params['a4']) + (1 - self.params['b1']) * i_star
        
        return mi_bps

    def calculate_impact_dollar(self, shares_to_trade):
        """
        Calculates Market Impact in Dollars.
        Cost = Shares * Price * MI_bps * 10^-4
        """
        bps = self.calculate_impact_bps(shares_to_trade)
        cost = np.abs(shares_to_trade) * self.price * bps * 1e-4
        return cost
