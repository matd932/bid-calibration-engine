"""Bid proposals and the benchmark policies.

The proposer is read-only: it returns a table of proposals and never changes
anything. It sees only what an analyst could observe (public columns and the
observed history), never the ground truth.

Decision rule. Let r = new bid / current bid, C the paid CPC and V the expected
value per click (conversion rate x contribution per order), both at the current
bid. Clicks move as r**(theta*eps), the paid CPC as r**theta and the conversion
rate as r**gamma, so expected profit is proportional to

    V * r**(theta*eps + gamma)  -  C * r**(theta*eps + theta)

and its maximum is at

    r* = [ (theta*eps + gamma) / (theta*eps + theta) * V / C ] ** (1 / (theta - gamma))

With gamma = 0 this is the textbook rule: pay x* = eps / (1 + eps) * V per click.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .estimation import (
    Prior,
    Response,
    keyword_counts,
    posterior_params,
    reference_bid,
    seasonal_index,
)
from .world import DAYS_PER_YEAR, World, month_of_day

MODES = ("engine", "flat_prior", "raw")


def optimal_cpc(value_per_click: np.ndarray, epsilon: float) -> np.ndarray:
    """CPC that maximises x**eps * (V - x)."""
    return epsilon / (1.0 + epsilon) * np.asarray(value_per_click, float)


def bid_for_cpc(target_cpc, cpc_now, bid_now, theta):
    return bid_now * (target_cpc / cpc_now) ** (1.0 / theta)


def optimal_bid_ratio(value, cpc, response: Response) -> np.ndarray:
    """New bid / current bid that maximises expected profit (see the module text)."""
    t, g = response.theta, response.gamma
    clicks = response.click_elasticity
    if clicks + g <= 0 or t <= g:
        raise ValueError("no interior optimum: needs theta*eps + gamma > 0 and theta > gamma")
    lead = (clicks + g) / (clicks + t)
    return (lead * np.asarray(value, float) / np.asarray(cpc, float)) ** (1.0 / (t - g))


def cpc_at_current_bid(history: pd.DataFrame, bid_now: np.ndarray, theta: float) -> np.ndarray:
    """Paid CPC at the current bid, pooling all weeks and rescaling each by the
    CPC response (click-weighted)."""
    h = history.loc[history["clicks"] > 0, ["keyword_id", "bid", "clicks", "spend"]].copy()
    b_now = pd.Series(bid_now)
    h["scaled"] = (h["spend"] / h["clicks"]) * (b_now.reindex(h["keyword_id"]).to_numpy() / h["bid"]) ** theta
    g = h.groupby("keyword_id").apply(
        lambda d: np.average(d["scaled"], weights=d["clicks"]), include_groups=False
    )
    return g.reindex(range(len(bid_now))).to_numpy()


@dataclass
class Proposals:
    table: pd.DataFrame     # keyword_id, current_bid, proposed_bid, decision, reason
    posterior: pd.DataFrame  # keyword_id, a, b, clicks (for diagnostics)

    def bids(self) -> np.ndarray:
        return self.table.sort_values("keyword_id")["proposed_bid"].to_numpy()


def propose_bids(
    history: pd.DataFrame,
    products: pd.DataFrame,
    keywords: pd.DataFrame,
    horizon_days: np.ndarray,
    response: Response,
    prior: Prior | None,
    mode: str = "engine",
    min_bid: float = 0.05,
    max_bid: float = 10.0,
    max_ratio: float = 3.0,
    undecidable_ratio: float = 6.0,
    n_draws: int = 2000,
    seed: int = 0,
) -> Proposals:
    """Propose a constant bid per keyword for the horizon.

    mode "engine"     Beta-Binomial with the ridge prior.
    mode "flat_prior" Beta-Binomial with a flat Beta(1,1) prior (ablation).
    mode "raw"        raw orders/clicks, no uncertainty (ablation).
    A keyword is left unchanged ("no_proposal") when the 5th-95th percentile
    ratio of its value per click exceeds ``undecidable_ratio``, or when it has
    no clicks. The ratio test is not applied in "raw" mode, which has no
    uncertainty to measure.
    """
    assert mode in MODES
    rng = np.random.default_rng(seed)
    n_products = int(products["product_id"].max()) + 1
    season = seasonal_index(history, keywords, n_products)
    kc = keyword_counts(history, keywords, season, response.gamma).sort_values("keyword_id").reset_index(drop=True)
    K = len(kc)

    bid_now = (
        history[history["day"] == history["day"].max()].sort_values("keyword_id")["bid"].to_numpy()
    )
    cpc_now = cpc_at_current_bid(history, bid_now, response.theta)
    # conversion rates are estimated at the reference bid; move them to the current bid
    to_current = (bid_now / reference_bid(history).sort_index().to_numpy()) ** response.gamma

    # contribution per order: empirical CDF of single-order rows, per product
    one = history.loc[history["orders"] == 1, ["keyword_id", "contribution"]].merge(
        keywords[["keyword_id", "product_id"]], on="keyword_id"
    )
    ecdf = {pid: np.sort(g["contribution"].to_numpy()) for pid, g in one.groupby("product_id")}
    unit_value = (products.set_index("product_id")["price"] * products.set_index("product_id")["margin"])
    contrib_pool = {
        pid: ecdf.get(pid, np.array([unit_value[pid]])) for pid in products["product_id"]
    }
    contrib_mean = np.array([contrib_pool[p].mean() for p in kc["product_id"]])

    # season factor over the horizon
    months = month_of_day(horizon_days)
    s_future = season[kc["product_id"].to_numpy()][:, months].mean(axis=1)

    pid_arr = kc["product_id"].to_numpy()
    if mode == "raw":
        clicks = kc["clicks"].to_numpy()
        cvr_mean = np.where(clicks > 0, kc["orders_adj"].to_numpy() / np.maximum(clicks, 1), np.nan)
        ratio = np.zeros(K)
        post = pd.DataFrame({"keyword_id": kc["keyword_id"], "a": np.nan, "b": np.nan, "clicks": clicks})
    else:
        if mode == "engine":
            m_prod = prior.mean_by_product(products)
            pm = m_prod.reindex(pid_arr).to_numpy()
            post = posterior_params(kc, pm, prior.n0)
        else:
            post = posterior_params(kc, None, None)
        a, b = post["a"].to_numpy(), post["b"].to_numpy()
        cvr_mean = a / (a + b)
        draws = rng.beta(a[:, None], b[:, None], size=(K, n_draws))
        # contribution draws from each product's empirical distribution
        cdraw = np.empty((K, n_draws))
        for i, p in enumerate(pid_arr):
            cdraw[i] = rng.choice(contrib_pool[p], size=n_draws)
        v = draws * cdraw * s_future[:, None]
        q05, q95 = np.quantile(v, [0.05, 0.95], axis=1)
        ratio = q95 / np.maximum(q05, 1e-12)

    value = cvr_mean * to_current * contrib_mean * s_future
    raw_bid = bid_now * optimal_bid_ratio(value, cpc_now, response)
    proposed = np.clip(raw_bid, bid_now / max_ratio, bid_now * max_ratio)
    proposed = np.clip(proposed, min_bid, max_bid)

    reason = np.full(K, "", dtype=object)
    no_prop = ~np.isfinite(proposed) | ~np.isfinite(cvr_mean)
    reason[no_prop] = "no clicks or no usable estimate"
    und = (~no_prop) & (ratio > undecidable_ratio)
    reason[und] = f"undecidable: value interval ratio > {undecidable_ratio:g}"
    keep = no_prop | und
    final = np.where(keep, bid_now, proposed)

    table = pd.DataFrame(
        {
            "keyword_id": kc["keyword_id"],
            "current_bid": bid_now,
            "proposed_bid": final,
            "decision": np.where(keep, "no_proposal", "propose"),
            "reason": reason,
            "expected_value_per_click": value,
        }
    )
    return Proposals(table=table, posterior=post)


def oracle_bids(world: World, max_ratio: float | None = None) -> np.ndarray:
    """True optimum under the known ground truth, same bid bounds.

    With ``max_ratio`` the oracle is held to the same per-decision step cap as
    the proposer (bid within [current / max_ratio, current * max_ratio]).
    """
    k, cfg = world.keywords, world.cfg
    d = world.season_demand(world.horizon)
    s = world.season_cvr(world.horizon)
    A = (d * s).sum(axis=0) * k["true_cvr"].to_numpy() * world.mean_contribution()
    C = k["c0"].to_numpy() * d.sum(axis=0)
    truth = Response(theta=cfg.theta, epsilon=cfg.epsilon, gamma=cfg.gamma)
    bid = k["b0"].to_numpy() * optimal_bid_ratio(A, C, truth)
    if max_ratio is not None:
        now = world.last_bids()
        bid = np.clip(bid, now / max_ratio, now * max_ratio)
    return np.clip(bid, cfg.min_bid, cfg.max_bid)
