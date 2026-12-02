"""Psychometrics (2PL-IRT, Fisher Information) and exact statistical testing for ICML analysis.

Pure NumPy implementation requiring zero extra dependencies beyond `numpy`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import itertools
import math
from typing import Any

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))


def _count_bipartite_components(mask: np.ndarray) -> int:
    """Count connected components in the observed (model, item) bipartite graph."""
    M, N = mask.shape
    visited_m = [False] * M
    visited_i = [False] * N
    components = 0
    for start_m in range(M):
        if visited_m[start_m]:
            continue
        components += 1
        q: deque[tuple[str, int]] = deque([("m", start_m)])
        visited_m[start_m] = True
        while q:
            kind, idx = q.popleft()
            if kind == "m":
                for j in np.flatnonzero(mask[idx]):
                    j_int = int(j)
                    if not visited_i[j_int]:
                        visited_i[j_int] = True
                        q.append(("i", j_int))
            else:
                for m in np.flatnonzero(mask[:, idx]):
                    m_int = int(m)
                    if not visited_m[m_int]:
                        visited_m[m_int] = True
                        q.append(("m", m_int))
    return components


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
    converged: bool
    max_grad: float
    connected: bool
    n_components: int

    def item_information(self, item_id: str, theta_grid: np.ndarray) -> np.ndarray:
        if item_id not in self.discrimination_a:
            raise KeyError(f"Unknown item_id: {item_id!r}")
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
    ) -> dict[str, Any]:
        """Compute total Fisher Test Information I(theta) = sum_i a_i^2 P_i(theta)(1 - P_i(theta))."""
        items = item_subset if item_subset is not None else self.item_ids
        unknown = [i for i in items if i not in self.discrimination_a]
        if unknown:
            raise KeyError(f"Unknown item_ids in subset: {unknown}")
        grid = np.linspace(theta_min, theta_max, num_points)
        info = np.zeros_like(grid)
        for item_id in items:
            info += self.item_information(item_id, grid)
        trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        return {
            "theta": [round(float(t), 4) for t in grid],
            "information": [round(float(v), 6) for v in info],
            "high_ability_area": round(float(trapz_fn(info[grid >= 1.0], grid[grid >= 1.0])), 6),
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fit_irt_2pl(
    response_matrix: np.ndarray,
    model_ids: list[str],
    item_ids: list[str],
    max_iter: int = 600,
    lr: float = 0.05,
    l2_reg: float = 0.1,
    tol: float = 1e-3,
    require_connected: bool = True,
) -> IRT2PLResult:
    """Fit L2-regularized joint 2PL-IRT with strict validation and anchor-connectivity checks.

    Missing entries are encoded as `np.nan`. Rejects all-missing models/items,
    duplicate IDs, non-binary entries, and (by default) disconnected response blocks.
    """
    if len(set(model_ids)) != len(model_ids):
        raise ValueError("model_ids contains duplicates")
    if len(set(item_ids)) != len(item_ids):
        raise ValueError("item_ids contains duplicates")

    Y = np.asarray(response_matrix, dtype=float)
    if Y.ndim != 2 or Y.shape != (len(model_ids), len(item_ids)):
        raise ValueError(f"Expected response matrix shape {(len(model_ids), len(item_ids))}, got {Y.shape}")
    if Y.shape[0] < 2 or Y.shape[1] < 2:
        raise ValueError("IRT calibration requires at least 2 models and 2 items")

    mask = ~np.isnan(Y)
    if np.any(np.isinf(Y[mask])):
        raise ValueError("Response matrix contains infinite values")
    obs_vals = Y[mask]
    if not np.all((obs_vals == 0.0) | (obs_vals == 1.0)):
        raise ValueError("Observed IRT response entries must be binary (0 or 1)")

    if np.any(mask.sum(axis=1) == 0):
        missing_m = [model_ids[i] for i in np.flatnonzero(mask.sum(axis=1) == 0)]
        raise ValueError(f"All-missing model rows cannot be calibrated: {missing_m}")
    if np.any(mask.sum(axis=0) == 0):
        missing_i = [item_ids[j] for j in np.flatnonzero(mask.sum(axis=0) == 0)]
        raise ValueError(f"All-missing item columns cannot be calibrated: {missing_i}")

    n_components = _count_bipartite_components(mask)
    connected = n_components == 1
    if require_connected and not connected:
        raise ValueError(
            f"Disconnected response matrix ({n_components} components): "
            "anchor items linking all generations/models are required for common-scale IRT."
        )

    M, N = Y.shape
    Y_obs = np.where(mask, Y, 0.0)

    p_m = np.clip((Y_obs.sum(axis=1) + 0.5) / (mask.sum(axis=1) + 1.0), 0.05, 0.95)
    theta = np.log(p_m / (1.0 - p_m))
    if theta.std() > 1e-8:
        theta = (theta - theta.mean()) / theta.std()

    p_i = np.clip((Y_obs.sum(axis=0) + 0.5) / (mask.sum(axis=0) + 1.0), 0.05, 0.95)
    b = -np.log(p_i / (1.0 - p_i))
    log_a = np.zeros(N, dtype=float)

    converged = False
    max_grad = float("inf")
    for _ in range(max_iter):
        a = np.exp(np.clip(log_a, -1.6, 1.6))
        P = _sigmoid(a[None, :] * (theta[:, None] - b[None, :]))
        err = np.where(mask, Y_obs - P, 0.0)

        grad_theta = (err * a[None, :]).sum(axis=1) - l2_reg * theta
        grad_b = -(err * a[None, :]).sum(axis=0) - l2_reg * b
        grad_log_a = (err * (theta[:, None] - b[None, :]) * a[None, :]).sum(axis=0) - l2_reg * log_a

        max_grad = float(
            max(
                np.max(np.abs(grad_theta)) / max(1, N),
                np.max(np.abs(grad_b)) / max(1, M),
                np.max(np.abs(grad_log_a)) / max(1, M),
            )
        )

        theta = theta + lr * grad_theta / max(1.0, N / 4.0)
        b = b + lr * grad_b / max(1.0, M / 4.0)
        log_a = np.clip(log_a + lr * grad_log_a / max(1.0, M / 4.0), -1.6, 1.6)

        # Identifiability normalization: center theta; rescale only when log_a stays in interior
        mu = float(theta.mean())
        theta = theta - mu
        b = b - mu
        sigma = float(theta.std())
        if sigma > 1e-6:
            proposed_log_a = log_a + math.log(sigma)
            if np.all(np.abs(proposed_log_a) <= 1.6):
                theta = theta / sigma
                b = b / sigma
                log_a = proposed_log_a

        if max_grad < tol:
            converged = True
            break

    # Final standardization of reported ability scale
    sigma = float(theta.std())
    if sigma > 1e-6:
        theta = (theta - float(theta.mean())) / sigma
        b = (b - float(theta.mean())) / sigma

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
        converged=converged,
        max_grad=round(max_grad, 6),
        connected=connected,
        n_components=n_components,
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


def spearman_rho(x: list[float], y: list[float]) -> float | None:
    """Compute Spearman rank correlation coefficient (returns None if either vector is constant)."""
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("x and y must have identical length >= 2")
    rx = _average_ranks(np.asarray(x, dtype=float))
    ry = _average_ranks(np.asarray(y, dtype=float))
    rx_c = rx - rx.mean()
    ry_c = ry - ry.mean()
    denom = float(np.sqrt((rx_c ** 2).sum() * (ry_c ** 2).sum()))
    if denom == 0.0:
        return None
    return round(float((rx_c * ry_c).sum() / denom), 4)


def kendall_tau(x: list[float], y: list[float]) -> float | None:
    """Compute Kendall's tau-b rank correlation (returns None if undefined/constant)."""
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
    if denom == 0.0:
        return None
    return round((concordant - discordant) / denom, 4)


def paired_bootstrap_ci(
    arm_a: list[float],
    arm_b: list[float],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired percentile bootstrap CI + exact/Monte-Carlo two-sided sign-flip randomization p-value."""
    a = np.asarray(arm_a, dtype=float)
    b = np.asarray(arm_b, dtype=float)
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape or len(a) == 0:
        raise ValueError("arm_a and arm_b must be non-empty 1-D arrays of identical length")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("arm_a and arm_b must contain only finite numbers")

    diff = a - b
    n = len(diff)
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)

    # Percentile bootstrap confidence interval for mean(A - B)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diff[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))

    # True paired sign-flip randomization test under H0: symmetric diff around 0
    abs_obs = abs(obs)
    if n <= 14:
        # Exact enumeration over all 2^n sign assignments (minimum p = 1 / 2^(n-1) > 0!)
        extreme = 0
        total = 1 << n
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            perm_mean = float(np.dot(diff, signs) / n)
            if abs(perm_mean) >= abs_obs - 1e-12:
                extreme += 1
        p_val = extreme / total
        test_method = "exact_sign_flip"
    else:
        signs = rng.choice((-1.0, 1.0), size=(n_resamples, n))
        perm_means = (signs * diff[None, :]).mean(axis=1)
        p_val = float((np.sum(np.abs(perm_means) >= abs_obs - 1e-12) + 1) / (n_resamples + 1))
        test_method = "mc_sign_flip"

    return {
        "mean_diff": round(obs, 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "p_value": round(float(p_val), 4),
        "p_value_method": test_method,
        "n": int(n),
    }
