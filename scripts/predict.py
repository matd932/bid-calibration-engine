"""Load the saved engine and propose bids for the next 28 days (read-only).

    python scripts/predict.py
"""
import pickle

import numpy as np
import pandas as pd

from bidengine.policy import propose_bids

HORIZON_DAYS = 28

with open("model.bin", "rb") as f_in:
    prior, response = pickle.load(f_in)


def predict(history, products, keywords):
    """Full engine: seasonality, prior, Beta-Binomial, value per click, bid."""
    first_day = history["day"].max() + 1
    horizon = np.arange(first_day, first_day + HORIZON_DAYS)
    return propose_bids(history, products, keywords, horizon, response, prior).table


def print_summary(table, products, keywords, rows=10):
    """Print the first proposals, with their names, and a count of what changes."""
    names = keywords.merge(products[["product_id", "portfolio", "campaign"]], on="product_id")
    table = table.merge(names, on="keyword_id")
    proposed = table[table["decision"] == "propose"]
    skipped = table[table["decision"] == "no_proposal"]
    change = proposed["proposed_bid"] / proposed["current_bid"] - 1

    view = pd.DataFrame({
        "Portfolio": proposed["portfolio"],
        "Campaign": proposed["campaign"],
        "Keyword": proposed["keyword"],
        "Bid today": proposed["current_bid"].map("{:.2f}".format),
        "Click is worth": proposed["expected_value_per_click"].map("{:.2f}".format),
        "New bid": proposed["proposed_bid"].map("{:.2f}".format),
        "Change": change.map("{:+.0%}".format),
    })

    print(f"\nBids for the next {HORIZON_DAYS} days (first {rows} of {len(proposed)})\n")
    print(view.head(rows).to_string(index=False))
    print(f"\nLower the bid:  {(change < 0).sum()} keywords")
    print(f"Raise the bid:  {(change > 0).sum()} keywords")
    print(f"No proposal:    {len(skipped)} keywords (too uncertain to decide)")


if __name__ == "__main__":
    products = pd.read_csv("data/products.csv")
    keywords = pd.read_csv("data/keywords.csv")
    history = pd.read_csv("data/history.csv.gz")

    table = predict(history, products, keywords)
    print_summary(table, products, keywords)
    table["computed_at"] = pd.Timestamp.now().isoformat(timespec="seconds")
    table["data_until_day"] = history["day"].max()
    table.to_csv("results/bids.csv", index=False)
