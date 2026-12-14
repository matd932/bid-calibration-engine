"""Estimation blocks: seasonality, ML prior, Bayesian conversion rate, bid response.

Only the public columns of a world (what an analyst could observe) are used.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import betaln, logit, expit
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import PoissonRegressor, RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .world import month_of_day


# --------------------------------------------------------------------------
# Seasonality
# --------------------------------------------------------------------------
def seasonal_index(history: pd.DataFrame, keywords: pd.DataFrame, n_products: int,
                   shrink_clicks: float = 300.0) -> np.ndarray:
    """Month-of-year conversion index per product, shape (n_products, 12).

    index = (orders/clicks in the month) / (orders/clicks over the whole
    history), shrunk towards 1 when the month has few clicks.
    """
    h = history.merge(keywords[["keyword_id", "product_id"]], on="keyword_id")
    h["month"] = month_of_day(h["day"])
    pm = h.groupby(["product_id", "month"])[["clicks", "orders"]].sum()
    p = h.groupby("product_id")[["clicks", "orders"]].sum()
    idx = np.ones((n_products, 12))
    for (pid, m), row in pm.iterrows():
        overall = p.loc[pid, "orders"] / max(p.loc[pid, "clicks"], 1)
        if overall <= 0 or row["clicks"] <= 0:
            continue
        raw = (row["orders"] / row["clicks"]) / overall
        w = row["clicks"] / (row["clicks"] + shrink_clicks)
        idx[pid, m] = 1.0 + w * (raw - 1.0)
    return np.clip(idx, 0.2, 5.0)


def keyword_counts(history: pd.DataFrame, keywords: pd.DataFrame,
                   season: np.ndarray) -> pd.DataFrame:
    """Per keyword: clicks, orders and season-adjusted orders (orders / index)."""
    h = history.merge(keywords[["keyword_id", "product_id"]], on="keyword_id")
    s = season[h["product_id"].to_numpy(), month_of_day(h["day"])]
    h["orders_adj"] = h["orders"] / s
    out = h.groupby("keyword_id").agg(
        product_id=("product_id", "first"),
        clicks=("clicks", "sum"),
        orders=("orders", "sum"),
        orders_adj=("orders_adj", "sum"),
    )
    out["orders_adj"] = np.minimum(out["orders_adj"], out["clicks"])
    return out.reset_index()


# --------------------------------------------------------------------------
# Prior from product attributes (ridge regression)
# --------------------------------------------------------------------------
@dataclass
class Prior:
    model: Pipeline
    n0: float
    cv_r2: float            # out-of-sample R2 on held-out whole products
    cv_pred: np.ndarray     # out-of-sample predictions (logit scale)
    cv_true: np.ndarray     # product-level observed logit conversion rate

    def mean_by_product(self, products: pd.DataFrame) -> pd.Series:
        m = expit(self.model.predict(products))
        return pd.Series(np.clip(m, 1e-3, 0.95), index=products["product_id"].to_numpy())


def _design() -> Pipeline:
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), ["log_price", "rating"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), ["category"]),
        ]
    )
    return Pipeline([("pre", pre), ("ridge", RidgeCV(alphas=np.logspace(-2, 3, 30)))])


def _with_features(products: pd.DataFrame) -> pd.DataFrame:
    p = products.copy()
    p["log_price"] = np.log(p["price"])
    return p


class _FeatureModel:
    """Wrap the pipeline so callers pass the raw products table."""

    def __init__(self, pipe: Pipeline):
        self.pipe = pipe

    def fit(self, products, y, sample_weight):
        self.pipe.fit(_with_features(products), y, ridge__sample_weight=sample_weight)
        return self

    def predict(self, products):
        return self.pipe.predict(_with_features(products))


def fit_prior(products: pd.DataFrame, kw_counts: pd.DataFrame, seed: int = 0) -> Prior:
    """Ridge regression of the product-level logit conversion rate on attributes.

    Each row is one product, so any K-fold split holds out whole products.
    The prior strength ``n0`` is set by maximising the Beta-Binomial marginal
    likelihood over keywords, given the prior mean of their product.
    """
    prod = kw_counts.groupby("product_id")[["clicks", "orders_adj"]].sum()
    prod = prod.reindex(products["product_id"]).fillna(0.0)
    y = logit((prod["orders_adj"].to_numpy() + 0.5) / (prod["clicks"].to_numpy() + 1.0))
    w = prod["clicks"].to_numpy() / (prod["clicks"].to_numpy() + 200.0) + 1e-6

    X = _with_features(products)
    pipe = _design()
    cv = KFold(n_splits=10, shuffle=True, random_state=seed)
    pred = cross_val_predict(pipe, X, y, cv=cv, params={"ridge__sample_weight": w})
    ss_res = np.sum(w * (y - pred) ** 2)
    ss_tot = np.sum(w * (y - np.average(y, weights=w)) ** 2)
    r2 = 1.0 - ss_res / ss_tot

    fm = _FeatureModel(_design()).fit(products, y, w)
    m_kw = expit(fm.predict(products))[
        kw_counts["product_id"].map(pd.Series(np.arange(len(products)), index=products["product_id"])).to_numpy()
    ]
    n0 = estimate_n0(m_kw, kw_counts["orders_adj"].to_numpy(), kw_counts["clicks"].to_numpy())
    return Prior(model=fm, n0=n0, cv_r2=float(r2), cv_pred=pred, cv_true=y)


def estimate_n0(m: np.ndarray, conv: np.ndarray, clicks: np.ndarray) -> float:
    """Prior strength by Beta-Binomial marginal likelihood (type-II ML)."""
    m = np.clip(m, 1e-3, 0.95)
    conv = np.minimum(conv, clicks)

    def nll(log_n0: float) -> float:
        n0 = np.exp(log_n0)
        a, b = m * n0, (1 - m) * n0
        return -np.sum(betaln(a + conv, b + clicks - conv) - betaln(a, b))

    res = minimize_scalar(nll, bounds=(np.log(2.0), np.log(5000.0)), method="bounded")
    return float(np.exp(res.x))


# --------------------------------------------------------------------------
# Beta-Binomial posterior of each keyword's (season-free) conversion rate
# --------------------------------------------------------------------------
def posterior_params(kw_counts: pd.DataFrame, prior_mean: np.ndarray | None,
                     n0: float | None) -> pd.DataFrame:
    """Beta(a, b) per keyword.

    With a prior mean and strength: a = m*n0 + orders, b = (1-m)*n0 + clicks - orders.
    With ``prior_mean=None``: flat Beta(1, 1) prior (ablation).
    Season-adjusted order counts can be fractional; this is an approximation.
    """
    k = kw_counts["clicks"].to_numpy()
    c = np.minimum(kw_counts["orders_adj"].to_numpy(), k)
    if prior_mean is None:
        a0, b0 = np.ones_like(k, float), np.ones_like(k, float)
    else:
        a0, b0 = prior_mean * n0, (1 - prior_mean) * n0
    out = kw_counts[["keyword_id", "product_id", "clicks"]].copy()
    out["a"], out["b"] = a0 + c, b0 + (k - c)
    return out


# --------------------------------------------------------------------------
# Bid response: theta (CPC to bid) and epsilon (clicks to CPC)
# --------------------------------------------------------------------------
@dataclass
class Response:
    theta: float
    epsilon: float
    gamma: float   # click elasticity to the bid = theta * epsilon


def estimate_response(history: pd.DataFrame) -> Response:
    """Within-keyword estimates from the weekly bid variation in the history.

    theta: weighted least squares of log(average CPC) on log(bid), keyword
           effects removed.
    gamma: Poisson regression of weekly clicks on log(bid) with keyword
           fixed effects; epsilon = gamma / theta.
    """
    h = history.copy()
    h["week"] = h["day"] // 7
    w = h.groupby(["keyword_id", "week"]).agg(
        bid=("bid", "mean"), clicks=("clicks", "sum"), spend=("spend", "sum")
    ).reset_index()
    w["log_bid"] = np.log(w["bid"])

    # theta
    pos = w[w["clicks"] > 0].copy()
    pos["log_cpc"] = np.log(pos["spend"] / pos["clicks"])
    wt = pos["clicks"].to_numpy()
    for col in ("log_cpc", "log_bid"):
        mu = pos.groupby("keyword_id").apply(
            lambda g, c=col: np.average(g[c], weights=g["clicks"]), include_groups=False
        )
        pos[col + "_d"] = pos[col] - pos["keyword_id"].map(mu)
    x, y = pos["log_bid_d"].to_numpy(), pos["log_cpc_d"].to_numpy()
    theta = float(np.sum(wt * x * y) / np.sum(wt * x * x))

    # gamma
    import scipy.sparse as sp

    kid = w["keyword_id"].to_numpy()
    n_k = kid.max() + 1
    fe = sp.csr_matrix((np.ones(len(w)), (np.arange(len(w)), kid)), shape=(len(w), n_k))
    X = sp.hstack([sp.csr_matrix(w[["log_bid"]].to_numpy()), fe]).tocsr()
    pr = PoissonRegressor(alpha=1e-8, fit_intercept=False, max_iter=2000, tol=1e-8)
    pr.fit(X, w["clicks"].to_numpy())
    gamma = float(pr.coef_[0])
    return Response(theta=theta, epsilon=gamma / theta, gamma=gamma)
