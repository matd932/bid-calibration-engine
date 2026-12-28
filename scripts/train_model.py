"""Fit the engine on the history and save it with pickle.

    python scripts/train_model.py
"""
import pickle

import pandas as pd

from bidengine.estimation import estimate_response, fit_prior, keyword_counts, seasonal_index

products = pd.read_csv("data/products.csv")
keywords = pd.read_csv("data/keywords.csv")
history = pd.read_csv("data/history.csv.gz")

season = seasonal_index(history, keywords, products["product_id"].max() + 1)
response = estimate_response(history)      # theta (CPC to bid), epsilon (clicks to CPC), gamma (CVR to bid)
counts = keyword_counts(history, keywords, season, response.gamma)
prior = fit_prior(products, counts)        # ridge prior and its weight in clicks (k)

with open("model.bin", "wb") as f_out:
    pickle.dump((prior, response), f_out)

print(f"saved model.bin: k = {prior.n0:.0f} clicks, "
      f"theta = {response.theta:.2f}, epsilon = {response.epsilon:.2f}, "
      f"gamma = {response.gamma:.2f} (se {response.gamma_se:.2f})")
