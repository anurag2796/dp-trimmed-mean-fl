"""Gaussian privacy accounting for the paper's recorded noise multipliers."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.signal import fftconvolve
from scipy.special import log_ndtr, ndtr


def gaussian_delta(epsilon: float, mu: float) -> float:
    """Hockey-stick divergence at epsilon for a Gaussian shift of size mu."""
    a = mu / 2 - epsilon / mu
    b = -mu / 2 - epsilon / mu
    return float(math.exp(log_ndtr(a)) * -math.expm1(epsilon + log_ndtr(b) - log_ndtr(a)))


def gaussian_epsilon(z: float, rounds: int, delta: float) -> float:
    """Exact Gaussian privacy-profile conversion after composing rounds."""
    mu = math.sqrt(rounds) / z
    if gaussian_delta(0, mu) <= delta:
        return 0.0
    return brentq(lambda epsilon: gaussian_delta(epsilon, mu) - delta, 0, max(1, mu * mu / 2 + 12 * mu))


def classic_rdp_epsilon(z: float, rounds: int, delta: float) -> float:
    """Continuous-order minimum of the classic Gaussian RDP conversion."""
    rho = rounds / (2 * z * z)
    return rho + 2 * math.sqrt(rho * math.log(1 / delta))


def improved_rdp_epsilon(z: float, rounds: int, delta: float, orders) -> float:
    """Minimum over the supplied orders of the improved RDP conversion."""
    return min(rounds * a / (2 * z * z) + (
        math.log(1 / delta) + (a - 1) * math.log1p(-1 / a) - math.log(a)
    ) / (a - 1) for a in orders)


def _loss(x, z: float, q: float):
    return np.logaddexp(math.log1p(-q), math.log(q) + (x - 0.5) / z**2)


def _inverse_loss(loss, z: float, q: float):
    lower = math.log1p(-q)
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = loss + np.log(-np.expm1(np.minimum(0, lower - loss))) - math.log(q)
    return 0.5 + z**2 * scaled


def _bin_masses(edges, z: float, q: float):
    p_cdf, p_sf = ndtr(edges / z), ndtr(-edges / z)
    p_masses = np.where(edges[:-1] <= 0, np.diff(p_cdf), -np.diff(p_sf))
    shifted = edges - 1
    shifted_cdf, shifted_sf = ndtr(shifted / z), ndtr(-shifted / z)
    shifted_masses = np.where(shifted[:-1] <= 0, np.diff(shifted_cdf), -np.diff(shifted_sf))
    return p_masses, (1 - q) * p_masses + q * shifted_masses


def _composed_pmf(pmf, rounds: int):
    composed = np.array([1.0])
    for _ in range(rounds):
        composed = fftconvolve(composed, pmf)
        composed = np.maximum(composed, 0)
    return composed


def poisson_epsilon(z: float, rounds: int, delta: float, q: float, *, step: float = 1e-4) -> float:
    """Pessimistic PLD conversion for Poisson-sampled Gaussian releases.

    Let P=N(0,z²) and Q=(1-q)P+qN(1,z²). In each direction bin log(Q/P),
    round the relevant privacy loss up to the next lattice point and compose
    by convolution. Charge truncated tail mass to infinite loss. This gives a
    numerical upper bound (up to floating point error), rather than an exact
    decimal. The lattice contributes at most T * step to epsilon at the same
    retained mass. Both add/remove directions are evaluated.
    """
    if q == 1:
        return gaussian_epsilon(z, rounds, delta)
    if q == 0:
        return 0.0
    low = math.floor(float(_loss(-9 * z, z, q)) / step)
    high = math.ceil(float(_loss(1 + 9 * z, z, q)) / step)
    bounds = np.arange(low, high + 1) * step
    edges = _inverse_loss(bounds, z, q)
    p, mixture = _bin_masses(edges, z, q)
    directions = [(mixture, low + 1), (p[::-1], -(high - 1))]
    epsilons = []
    for pmf, first_bin in directions:
        mass = math.fsum(pmf)
        # Union bound for truncation, including a conservative numerical margin.
        lost = rounds * max(0.0, 1.0 - mass) + 1e-12
        if lost >= delta:
            raise ValueError("lattice tail bound exceeds delta")
        composed = _composed_pmf(pmf, rounds)
        losses = (rounds * first_bin + np.arange(len(composed))) * step

        def profile(epsilon: float) -> float:
            index = np.searchsorted(losses, epsilon, side="right")
            return lost + float(np.sum(composed[index:] * -np.expm1(epsilon - losses[index:])))

        epsilons.append(0.0 if profile(0) <= delta else brentq(
            lambda epsilon: profile(epsilon) - delta, 0, max(1.0, losses[-1])
        ))
    return max(epsilons)


def read_record_calibration(path: Path) -> tuple[float, int, float, float, float]:
    """Return (z, T, delta, q, target epsilon) for a matched calibrated record."""
    data = json.loads(path.read_text())
    meta = data["meta"]
    zs = {r["noise_multiplier"] for r in data["records"] if r.get("noise_applied", False)}
    if len(zs) != 1:
        raise ValueError(f"{path}: expected one recorded noise multiplier, got {sorted(zs)}")
    return (zs.pop(), meta["rounds"], meta["delta"], meta["sampling_rate_q"], meta["target_epsilon"])
