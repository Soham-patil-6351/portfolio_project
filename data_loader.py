import pandas as pd
import numpy as np

def load_prices():
    stock_A = pd.read_csv("stock_A.csv")
    stock_B = pd.read_csv("stock_B.csv")
    stock_C = pd.read_csv("stock_C.csv")

    prices = np.column_stack((
        stock_A["Close"].values,
        stock_B["Close"].values,
        stock_C["Close"].values
    ))

    return prices



