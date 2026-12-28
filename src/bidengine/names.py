"""Invented names for portfolios, campaigns and keywords.

One portfolio per product category, one campaign per product, and the search
terms inside each campaign. The names are labels for reading the output: the
engine never uses them, and no random number is drawn here.
"""
from __future__ import annotations

import numpy as np

PORTFOLIOS = ("Garden", "Pets", "Sport")
PRODUCTS = (
    ("watering can", "garden hose", "plant pot", "pruning shears", "bird feeder",
     "garden gloves", "compost bin", "hand trowel", "plant stand", "lawn rake",
     "seed tray", "garden kneeler", "hanging basket", "hose reel", "weed puller",
     "garden cart", "plant support", "leaf blower bag", "raised bed", "rain gauge"),
    ("dog bed", "cat tree", "dog leash", "cat litter box", "pet carrier",
     "dog bowl", "scratching post", "dog harness", "cat tunnel", "pet brush",
     "dog raincoat", "cat fountain", "dog toy rope", "pet gate", "rabbit hutch",
     "cat hammock", "dog ramp", "pet blanket", "bird cage", "aquarium net"),
    ("yoga mat", "jump rope", "foam roller", "resistance band", "kettlebell",
     "water bottle", "gym bag", "running belt", "pull up bar", "ankle weights",
     "tennis balls", "swim goggles", "cycling gloves", "balance board", "push up bars",
     "badminton set", "climbing chalk", "boxing gloves", "hiking poles", "knee support"),
)
SEARCH_TERMS = ("{}", "best {}", "{} large", "{} small", "{} cheap", "{} black", "{} set",
                "{} for beginners", "{} lightweight", "{} gift", "{} foldable", "{} premium")


def product_names(category) -> list[str]:
    """A distinct product name per product, in product order."""
    seen = [0] * len(PRODUCTS)
    names = []
    for c in np.asarray(category):
        i, pool = seen[c], PRODUCTS[c]
        series = i // len(pool)
        names.append(pool[i % len(pool)] + (f" {series + 1}" if series else ""))
        seen[c] += 1
    return names


def portfolio_names(category) -> list[str]:
    return [PORTFOLIOS[c] for c in np.asarray(category)]


def keyword_names(product_id, products: list[str]) -> list[str]:
    """Search terms inside each campaign, in keyword order."""
    seen: dict[int, int] = {}
    names = []
    for p in np.asarray(product_id):
        i = seen.get(p, 0)
        series = i // len(SEARCH_TERMS)
        term = SEARCH_TERMS[i % len(SEARCH_TERMS)].format(products[p])
        names.append(term + (f" {series + 1}" if series else ""))
        seen[p] = i + 1
    return names
