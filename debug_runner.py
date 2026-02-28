"""debug_runner.py
A small runnable script to load data from `data/`, run the DataHandler -> PortfolioOptimizer pipeline,
and print/save a summary. Useful for debugging without Streamlit.

Usage examples:
    python debug_runner.py                # use default data/portfolio.csv
    python debug_runner.py --regenerate   # regenerate synthetic data then run
    python debug_runner.py --portfolio data/uploaded_portfolio.csv --risk 1e-5 --max_pov 0.1

You can run under the debugger (pdb) with:
    python -m pdb debug_runner.py

"""
import os
import pprint

import pandas as pd
import numpy as np

from src.data_handler import DataHandler
from src.optimizer import PortfolioOptimizer

# Optional: call generate_data if needed
import generate_data


def ensure_data(data_dir='data', regenerate=False):
    required = [
        os.path.join(data_dir, 'portfolio.csv'),
        os.path.join(data_dir, 'market_data.csv'),
        os.path.join(data_dir, 'factor_exposures.csv'),
        os.path.join(data_dir, 'factor_covariance.csv'),
    ]
    missing = [p for p in required if not os.path.exists(p)]
    if regenerate or missing:
        print('Generating synthetic data (this will overwrite existing files in data/)')
        generate_data.generate_synthetic_data()
    else:
        print('All required data files found in', data_dir)


def run_once(portfolio_path=None, risk_aversion=1e-6, max_pov=0.1, min_cash=None, results_csv=None, limit=None, verbose=False, pdb_on_exc=False):
    DATA_DIR = 'data'
    MARKET_DATA = os.path.join(DATA_DIR, 'market_data.csv')
    FACTOR_EXP = os.path.join(DATA_DIR, 'factor_exposures.csv')
    FACTOR_COV = os.path.join(DATA_DIR, 'factor_covariance.csv')

    if portfolio_path is None:
        portfolio_path = os.path.join(DATA_DIR, 'portfolio.csv')

    # If limit specified, create a temporary small portfolio file
    temp_port = None
    if limit is not None:
        df_port = pd.read_csv(portfolio_path)
        df_small = df_port.head(limit)
        temp_port = os.path.join(DATA_DIR, 'temp_debug_portfolio.csv')
        df_small.to_csv(temp_port, index=False)
        portfolio_path = temp_port
        print(f'Using limited portfolio with {len(df_small)} rows: {temp_port}')

    print('Loading data...')
    handler = DataHandler()
    ok = handler.load_data(portfolio_path, MARKET_DATA, FACTOR_EXP, FACTOR_COV)
    if not ok:
        print('DataHandler failed to load data. Aborting.')
        return 1

    df = handler.process_data()
    if df is None:
        print('DataHandler failed to process data. Aborting.')
        return 2

    print('Processed portfolio rows:', len(df))

    # Pre-compute some debug diagnostics similar to optimizer
    mags = df['Shares'].abs().values
    advs = df['ADV'].values
    # initial guess x0 used in optimizer
    x0_debug = np.minimum(0.1, max_pov * advs / (mags + 1e-6))
    upper_bounds_debug = np.minimum(1.0, (max_pov * advs) / (mags + 1e-6))

    if verbose:
        print('\n--- Debug Diagnostics ---')
        print('First 10 magnitudes:', mags[:10])
        print('First 10 ADVs:', advs[:10])
        print('First 10 initial x0:', x0_debug[:10])
        print('First 10 upper bounds:', upper_bounds_debug[:10])
        print('Any NaNs in data?', df.isna().any().to_dict())
        print('--- End Diagnostics ---\n')

    print('Running optimizer with risk_aversion=', risk_aversion, ' max_pov=', max_pov)

    try:
        opt = PortfolioOptimizer(handler)
        res = opt.optimize(risk_aversion=risk_aversion, max_pov=max_pov, min_cash_balance=min_cash)

        print('\nOptimization result:')
        pprint.pprint({k: v for k, v in res.items() if k not in ['optimal_fractions', 'optimal_shares']})

        # Attach results to dataframe and save
        out_df = df.copy()
        out_df['OptimalFraction'] = res['optimal_fractions']
        out_df['OptimalShares'] = res['optimal_shares']

        if results_csv:
            out_df.to_csv(results_csv, index=False)
            print('Saved results to', results_csv)
        else:
            print('\nSample results:')
            print(out_df[['Ticker', 'Shares', 'OptimalShares', 'Price', 'ADV']].head())

        return 0

    except Exception as e:
        print('Exception occurred during optimization:')
        print(str(e))
        # Helpful diagnostics
        try:
            print('\nDiagnostic summary:')
            print('mags.shape', mags.shape)
            print('advs.shape', advs.shape)
            print('x0_debug (first 10)', x0_debug[:10])
            print('upper_bounds_debug (first 10)', upper_bounds_debug[:10])
        except Exception:
            pass
        if pdb_on_exc:
            import pdb
            pdb.set_trace()
        return 3


if __name__ == '__main__':
    # CONFIG: Edit these variables directly when running in PyCharm/IDE or in debugger
    # Set PORTFOLIO to a path (e.g. 'data/portfolio.csv') or None to use default.
    PORTFOLIO = None  # e.g. 'data/uploaded_portfolio.csv' or None
    RISK_AVERSION = 1e-6
    MAX_POV = 0.1
    MIN_CASH = None
    REGENERATE = False  # Set True to regenerate synthetic data before running
    OUT = None  # e.g. 'debug_results.csv'
    LIMIT = None  # e.g. 5 to run only first 5 rows
    VERBOSE = True
    PDB_ON_EXCEPTION = False

    # Run using the configured variables (no argparse parsing)
    ensure_data(regenerate=REGENERATE)
    code = run_once(portfolio_path=PORTFOLIO, risk_aversion=RISK_AVERSION, max_pov=MAX_POV, min_cash=MIN_CASH, results_csv=OUT, limit=LIMIT, verbose=VERBOSE, pdb_on_exc=PDB_ON_EXCEPTION)
    if code != 0:
        print('Finished with code', code)
        raise SystemExit(code)
    print('Done')

