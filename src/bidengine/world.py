"""Synthetic Amazon Sponsored Products world with a known ground truth.

Everything here is invented. No real product, keyword, price or parameter
from any company is used. The generator exists so that a bid-optimisation
method can be tested against a truth that we know.

Ground truth, per keyword k of product p, on day t:

    cvr_true(b,t) = expit(logit_p + keyword_offset_k) * season_cvr_p(t) * (bid / b0_k) ** gamma
    CPC(bid)      = c0_k * (bid / b0_k) ** theta          (pass-through)
    clicks(bid,t) ~ Poisson(k0_k * season_demand_p(t) * (bid / b0_k) ** (epsilon * theta))
    orders        ~ Binomial(clicks, cvr_true(bid,t))
    contribution  = units * price_p * margin_p, units = 1 + Poisson(0.15)

so clicks respond to the paid CPC with elasticity ``epsilon``, the paid CPC
responds to the bid with elasticity ``theta``, and the conversion rate responds
to the bid with elasticity ``gamma``. A negative ``gamma`` means that the extra
clicks bought by a higher bid convert less often. Its value is invented.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import expit

from .names import keyword_names, portfolio_names, product_names

DAYS_PER_YEAR = 365
EXTRA_UNIT_RATE = 0.15  # mean extra units per order beyond the first


def month_of_day(day) -> np.ndarray:
    """Calendar month index 0..11 of a day counter (365-day years)."""
    return ((np.asarray(day) % DAYS_PER_YEAR) * 12 // DAYS_PER_YEAR).astype(int)


@dataclass(frozen=True)
class SimConfig:
    seed: int = 0
    n_products: int = 60
    kw_min: int = 5
    kw_max: int = 12
    history_days: int = 730
    horizon_days: int = 28
    theta: float = 0.85          # CPC elasticity to the bid
    epsilon: float = 3.0         # click elasticity to the paid CPC
    gamma: float = -0.30         # conversion-rate elasticity to the bid (invented)
    base_logit: float = -2.2     # about a 10% conversion rate at the reference
    price_coef: float = -0.6     # price is the strongest driver
    rating_coef: float = 0.5
    category_effects: tuple = (0.3, 0.0, -0.3)
    product_noise_sd: float = 0.25
    keyword_noise_sd: float = 0.35
    clicks_median_per_day: float = 0.5
    clicks_sigma: float = 1.1
    explore_sd: float = 0.35     # log-sd of the weekly bid exploration in history
    cpc_noise_sd: float = 0.10
    min_bid: float = 0.05
    max_bid: float = 10.0

    def replace(self, **kw) -> "SimConfig":
        d = {**self.__dict__, **kw}
        return SimConfig(**d)


@dataclass
class World:
    cfg: SimConfig
    products: pd.DataFrame      # truth + public columns
    keywords: pd.DataFrame      # truth + public columns
    history: pd.DataFrame       # observed daily data
    horizon: np.ndarray         # day counters of the evaluation window

    PUBLIC_PRODUCT_COLS = ("product_id", "portfolio", "campaign", "category", "price", "rating", "margin")
    PUBLIC_KEYWORD_COLS = ("keyword_id", "keyword", "product_id")

    def public_products(self) -> pd.DataFrame:
        return self.products[list(self.PUBLIC_PRODUCT_COLS)].copy()

    def public_keywords(self) -> pd.DataFrame:
        return self.keywords[list(self.PUBLIC_KEYWORD_COLS)].copy()

    # ---- truth helpers (used only for evaluation) -------------------------
    def _season(self, amp_col: str, days: np.ndarray) -> np.ndarray:
        p = self.products.set_index("product_id")
        pid = self.keywords["product_id"].to_numpy()
        amp = p.loc[pid, amp_col].to_numpy()
        phase = p.loc[pid, "season_phase"].to_numpy()
        return 1.0 + amp[None, :] * np.sin(
            2 * np.pi * (days[:, None] - phase[None, :]) / DAYS_PER_YEAR
        )

    def season_cvr(self, days) -> np.ndarray:
        return self._season("season_amp_cvr", np.asarray(days, float))

    def season_demand(self, days) -> np.ndarray:
        return self._season("season_amp_demand", np.asarray(days, float))

    def mean_contribution(self) -> np.ndarray:
        p = self.products.set_index("product_id")
        pid = self.keywords["product_id"].to_numpy()
        return (p.loc[pid, "price"] * p.loc[pid, "margin"]).to_numpy() * (1 + EXTRA_UNIT_RATE)

    def expected_profit(self, bids: np.ndarray, days=None) -> np.ndarray:
        """Expected net profit (euro) per keyword over ``days`` at constant bids."""
        days = self.horizon if days is None else np.asarray(days)
        k = self.keywords
        r = np.asarray(bids, float) / k["b0"].to_numpy()
        cfg = self.cfg
        clicks = (
            k["k0"].to_numpy()[None, :]
            * self.season_demand(days)
            * r[None, :] ** (cfg.epsilon * cfg.theta)
        )
        cpc = k["c0"].to_numpy() * r ** cfg.theta
        value = (
            k["true_cvr"].to_numpy()[None, :]
            * self.season_cvr(days)
            * r[None, :] ** cfg.gamma
            * self.mean_contribution()[None, :]
        )
        return (clicks * (value - cpc[None, :])).sum(axis=0)

    def last_bids(self) -> np.ndarray:
        """Bid in force on the last history day, per keyword (keyword_id order)."""
        h = self.history
        last = h[h["day"] == h["day"].max()].sort_values("keyword_id")
        return last["bid"].to_numpy()


def simulate(cfg: SimConfig | None = None) -> World:
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(cfg.seed)

    # ---- products ----------------------------------------------------------
    n = cfg.n_products
    price = np.clip(np.exp(rng.normal(np.log(30), 0.5, n)), 8, 200)
    rating = np.clip(rng.normal(4.2, 0.3, n), 3.3, 5.0)
    category = rng.integers(0, 3, n)
    margin = rng.uniform(0.20, 0.45, n)
    cat_eff = np.asarray(cfg.category_effects)[category]
    logit_p = (
        cfg.base_logit
        + cfg.price_coef * np.log(price / 30)
        + cfg.rating_coef * (rating - 4.2)
        + cat_eff
        + rng.normal(0, cfg.product_noise_sd, n)
    )
    amp_demand = rng.uniform(0.0, 0.5, n)
    names = product_names(category)
    products = pd.DataFrame(
        {
            "product_id": np.arange(n),
            "portfolio": portfolio_names(category),
            "campaign": [name.capitalize() for name in names],
            "category": category,
            "price": price.round(2),
            "rating": rating.round(2),
            "margin": margin.round(3),
            "season_amp_demand": amp_demand,
            "season_amp_cvr": 0.5 * amp_demand,
            "season_phase": rng.uniform(0, DAYS_PER_YEAR, n),
            "true_logit": logit_p,
        }
    )

    # ---- keywords ----------------------------------------------------------
    counts = rng.integers(cfg.kw_min, cfg.kw_max + 1, n)
    pid = np.repeat(np.arange(n), counts)
    K = len(pid)
    kw_logit = logit_p[pid] + rng.normal(0, cfg.keyword_noise_sd, K)
    c0 = np.exp(rng.normal(np.log(0.55), 0.5, K))
    keywords = pd.DataFrame(
        {
            "keyword_id": np.arange(K),
            "keyword": keyword_names(pid, names),
            "product_id": pid,
            "true_cvr": expit(kw_logit),
            "c0": c0,
            "b0": c0 * 1.15,
            "k0": np.exp(rng.normal(np.log(cfg.clicks_median_per_day), cfg.clicks_sigma, K)),
        }
    )

    world = World(
        cfg=cfg,
        products=products,
        keywords=keywords,
        history=pd.DataFrame(),
        horizon=np.arange(cfg.history_days, cfg.history_days + cfg.horizon_days),
    )

    # ---- history: weekly random bid exploration ------------------------------
    T = cfg.history_days
    days = np.arange(T)
    n_weeks = int(np.ceil(T / 7))
    mult = np.exp(rng.normal(0, cfg.explore_sd, (n_weeks, K)))
    bid = np.clip(keywords["b0"].to_numpy()[None, :] * mult[days // 7], cfg.min_bid, cfg.max_bid)
    r = bid / keywords["b0"].to_numpy()[None, :]

    lam = (
        keywords["k0"].to_numpy()[None, :]
        * world.season_demand(days)
        * r ** (cfg.epsilon * cfg.theta)
    )
    clicks = rng.poisson(lam)
    cpc = keywords["c0"].to_numpy()[None, :] * r ** cfg.theta
    spend = clicks * cpc * np.exp(rng.normal(0, cfg.cpc_noise_sd, clicks.shape))
    cvr_t = keywords["true_cvr"].to_numpy()[None, :] * world.season_cvr(days) * r ** cfg.gamma
    orders = rng.binomial(clicks, np.clip(cvr_t, 0, 1))
    units = orders + rng.poisson(EXTRA_UNIT_RATE * orders)
    unit_value = (products["price"] * products["margin"]).to_numpy()[pid]
    contribution = units * unit_value[None, :]

    world.history = pd.DataFrame(
        {
            "day": np.repeat(days, K),
            "keyword_id": np.tile(np.arange(K), T),
            "bid": bid.ravel().round(4),
            "clicks": clicks.ravel(),
            "spend": spend.ravel().round(4),
            "orders": orders.ravel(),
            "contribution": contribution.ravel().round(4),
        }
    )
    return world
