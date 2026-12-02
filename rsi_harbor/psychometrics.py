"""Psychometrics (2PL-IRT, Fisher Information) and statistical testing for ICML analysis.

Pure NumPy implementation requiring zero extra dependencies beyond `numpy`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))


@dataclass
class IRT2PLResult:
    """Joint 2PL-IRT calibration result across models and items.

    Probability model:
        P(Y_{m,i} = 1 | theta_m, a_i, b_i) = sigmoid(a_i * (theta_m - b_i))
    with identifiability normalization mean(theta) = 0, std(theta) = 1, a_i > 0.
    """

    model_ids: list[str]
    item_ids: list[str]
    theta: dict[str, float]
    discrimination_a: dict[str, float]
    difficulty_b: dict[str, float]
    log_likelihood: float

    def item_information(self, item_id: str, theta_grid: np.ndarray) -> np.ndarray:
        a = self.discrimination_a[item_id]
        b = self.difficulty_b[item_id]
        p = _sigmoid(a * (theta_grid - b))
        return (a ** 2) * p * (1.0 - p)

    def test_information_curve(
        self,
        item_subset: list[str] | None = None,
        theta_min: float = -3.0,
        theta_max: float = 3.0,
        num_points: int = 61,
    ) -> dict[str, list[float]]:
        """Compute total Fisher Test Information I(theta) = sum_i a_i^2 P_i(theta)(1 - P_i(theta))."""
        items = item_subset if item_subset is not None else self.item_ids
        grid = np.linspace(theta_min, theta_max, num_points)
        info = np.zeros_like(grid)
        for item_id in items:
            if item_id in self.discrimination_a:
                info += self.item_information(item_id, grid)
        return {
            "theta": [round(float(t), 4) for t in grid],
            "information": [round(float(v), 6) for v in info],
            "high_ability_area": round(
                float(np.trapezoid(info[grid >= 1.0], grid[grid >= 1.0]))
                if hasattr(np, "trapezoid")
                else float(np.trapz(info[grid >= 1.0], grid[grid >= 1.0])),
                6,
            ),
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fit_irt_2pl(
    response_matrix: np.ndarray,
    model_ids: list[str],
    item_ids: list[str],
    max_iter: int = 400,
    lr: float = 0.05,
    l2_reg: float = 0.05,
) -> IRT2PLResult:
    """Fit regularized joint 2PL-IRT via alternating projected gradient ascent.

    Supports missing entries encoded as `np.nan` (essential for cross-generation
    anchor linking where some models or items only appear in a subset of suites).
    """
    Y = np.asarray(response_matrix, dtype=float)
    if Y.ndim != 2 or Y.shape != (len(model_ids), len(item_ids)):
        raise ValueError(f"Expected response matrix shape {(len(model_ids), len(item_ids))}, got {Y.shape}")
    mask = ~np.isnan(Y)
    if not np.any(mask):
        raise ValueError("Response matrix has no observed entries")

    M, N = Y.shape
    Y_obs = np.where(mask, Y, 0.0)

    # Initialize abilities from observed pass rates (standardized).
    obs_counts_m = np.maximum(mask.sum(axis=1), 1)
    p_m = np.clip((Y_obs.sum(axis=1) + 0.5) / (obs_counts_m + 1.0), 0.05, 0.95)
    theta = np.log(p_m / (1.0 - p_m))
    theta = (theta - theta.mean()) / (theta.std() + 1e-8)

    obs_counts_i = np.maximum(mask.sum(axis=0), 1)
    p_i = np.clip((Y_obs.sum(axis=0) + 0.5) / (obs_counts_i + 1.0), 0.05, 0.95)
    b = -np.log(p_i / (1.0 - p_i))
    log_a = np.zeros(N, dtype=float)  # a = exp(log_a) > 0

    for _ in range(max_iter):
        a = np.exp(np.clip(log_a, -2.0, 2.0))
        logits = a[None, :] * (theta[:, None] - b[None, :])
        P = _sigmoid(logits)
        err = np.where(mask, Y_obs - P, 0.0)

        # Gradients of regularized log-likelihood
        grad_theta = (err * a[None, :]).sum(axis=1) - l2_reg * theta
        grad_b = -(err * a[None, :]).sum(axis=0) - l2_reg * b
        grad_log_a = (err * (theta[:, None] - b[None, :]) * a[None, :]).sum(axis=0) - l2_reg * log_a

        theta = theta + lr * grad_theta / max(1, N / 4)
        b = b + lr * grad_b / max(1, M / 4)
        log_a = np.clip(log_a + lr * grad_log_a / max(1, M / 4), -1.6, 1.6)

        # Identifiability normalization: mean(theta)=0, std(theta)=1 (preserve a*(theta-b))
        mu = float(theta.mean())
        sigma = float(theta.std())
        if sigma > 1e-6:
            theta = (theta - mu) / sigma
            b = (b - mu) / sigma
            log_a = np.clip(log_a + math.log(sigma), -1.6, 1.6)

    a = np.exp(np.clip(log_a, -1.6, 1.6))
    P = _sigmoid(a[None, :] * (theta[:, None] - b[None, :]))
    eps = 1e-12
    ll = float(np.where(mask, Y_obs * np.log(P + eps) + (1.0 - Y_obs) * np.log(1.0 - P + eps), 0.0).sum())

    return IRT2PLResult(
        model_ids=list(model_ids),
        item_ids=list(item_ids),
        theta={m: round(float(val), 4) for m, val in zip(model_ids, theta)},
        discrimination_a={i: round(float(val), 4) for i, val in zip(item_ids, a)},
        difficulty_b={i: round(float(val), 4) for i, val in zip(item_ids, b)},
        log_likelihood=round(ll, 4),
    )


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    ranks = np.empty_like(values, dtype=float)
    n = len(values)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(x: list[float], y: list[float]) -> float:
    """Compute Spearman rank correlation coefficient with tie handling."""
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("x and y must have identical length >= 2")
    rx = _average_ranks(np.asarray(x, dtype=float))
    ry = _average_ranks(np.asarray(y, dtype=float))
    rx_c = rx - rx.mean()
    ry_c = ry - ry.mean()
    denom = float(np.sqrt((rx_c ** 2).sum() * (ry_c ** 2).sum()))
    return round(float((rx_c * ry_c).sum() / denom), 4) if denom > 0 else 0.0


def kendall_tau(x: list[float], y: list[float]) -> float:
    """Compute Kendall's tau-b rank correlation coefficient."""
    n = len(x)
    if n != len(y) or n < 2:
        raise ValueError("x and y must have identical length >= 2")
    concordant = discordant = ties_x = ties_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            elif dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif dx * dy > 0:
                concordant += 1
            else:
                discordant += 1
    denom = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    return round((concordant - discordant) / denom, 4) if denom > 0 else 0.0


def paired_bootstrap_ci(
    arm_a: list[float],
    arm_b: list[float],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap confidence interval and two-sided p-value for mean(A - B)."""
    a = np.asarray(arm_a, dtype=float)
    b = np.asarray(arm_b, dtype=float)
    if a.shape != b.shape or len(a) == 0:
        raise ValueError("arm_a and arm_b must be non-empty arrays of identical length")
    diff = a - b
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_resamples, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    # Two-sided sign-flip bootstrap p-value under H0: E[A - B] = 0
    p_pos = float(np.mean(boot_means <= 0.0))
    p_neg = float(np.mean(boot_means >= 0.0))
    p_val = min(1.0, 2.0 * min(p_pos, p_neg))
    return {
        "mean_diff": round(obs, 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "p_value": round(p_val, 4),
        "n": int(len(diff)),
    }
