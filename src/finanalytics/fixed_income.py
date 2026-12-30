"""Bond pricing, yield, duration, curve bootstrapping and Mexican Cetes."""

import numpy as np
from scipy.optimize import brentq


def cash_flows(coupon, years, frequency=2, face=100.0):
    n = round(years * frequency)
    if n < 1 or not np.isclose(n, years * frequency):
        raise ValueError("years must be a positive multiple of the coupon period")
    times = np.arange(1, n + 1) / frequency
    flows = np.full(n, face * coupon / frequency)
    flows[-1] += face
    return times, flows


def price(coupon, years, yield_, frequency=2, face=100.0):
    """Price on a coupon date (clean equals dirty)."""
    t, cf = cash_flows(coupon, years, frequency, face)
    return float(np.sum(cf / (1 + yield_ / frequency) ** (t * frequency)))


def yield_to_maturity(market_price, coupon, years, frequency=2, face=100.0):
    if market_price <= 0:
        raise ValueError("price must be positive")
    return float(brentq(lambda y: price(coupon, years, y, frequency, face) - market_price,
                        -0.5, 5.0))


def risk_measures(coupon, years, yield_, frequency=2, face=100.0):
    """Macaulay and modified duration, convexity and DV01."""
    t, cf = cash_flows(coupon, years, frequency, face)
    per = 1 + yield_ / frequency
    pv = cf / per ** (t * frequency)
    value = pv.sum()
    macaulay = float((t * pv).sum() / value)
    modified = macaulay / per
    convexity = float((pv * t * (t + 1 / frequency)).sum() / (value * per**2))
    return {"price": float(value), "macaulay": macaulay, "modified": modified,
            "convexity": convexity, "dv01": float(modified * value * 1e-4)}


def bootstrap_zero(par_rates, frequency=2):
    """Discount factors and zero rates from consecutive par coupon rates."""
    rates = np.asarray(par_rates, dtype=float)
    if rates.ndim != 1 or rates.size == 0:
        raise ValueError("par_rates must be a non-empty 1-D sequence")
    discounts = []
    for c in rates / frequency:
        d = (1 - c * sum(discounts)) / (1 + c)
        if d <= 0:
            raise ValueError("par curve implies a non-positive discount factor")
        discounts.append(d)
    d = np.array(discounts)
    t = np.arange(1, d.size + 1) / frequency
    zeros = frequency * (d ** (-1 / (t * frequency)) - 1)
    return d, zeros


def cetes_price(rate, days, face=10.0):
    """Cetes are discount bills quoted on a simple actual/360 yield."""
    if days <= 0 or rate <= -1:
        raise ValueError("invalid rate or term")
    return face / (1 + rate * days / 360)


def cetes_yield(market_price, days, face=10.0):
    if market_price <= 0 or days <= 0:
        raise ValueError("price and days must be positive")
    return (face / market_price - 1) * 360 / days
