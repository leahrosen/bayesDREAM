"""
Summary export for bayesDREAM results.

Exports model results as R-friendly CSV files with:
- Median and 95% credible intervals for all parameters
- Cell-wise and feature-wise summaries
- Observed log2FC, predicted log2FC, inflection points for trans fits
- Derivative roots and function classification

Supports two function types:
- additive_hill: Two Hill components with independent weights
- single_hill: Single Hill function with optional weight
"""

import os
import time
import numpy as np
import pandas as pd
import torch
from typing import Optional, Dict, Any, Tuple, List
from scipy.optimize import brentq
from tqdm import tqdm

from ..utils import is_lean_posterior


def _multinomial_phantom_mask(n_cats_per_feature, n_features, K):
    """[T, K] bool, True for padded (phantom) categories, or None if unknown.

    After Modality.__init__ reordering a feature with K_actual real categories has
    its explicit categories at 0 .. K_actual-2, phantoms at K_actual-1 .. K-2, and
    its residual category at K-1.
    """
    if n_cats_per_feature is None:
        return None
    nc = np.asarray(n_cats_per_feature).reshape(-1)
    if nc.shape[0] != n_features:
        return None
    k = np.arange(K)
    return (k[None, :] >= (nc[:, None] - 1)) & (k[None, :] < K - 1)


def _multinomial_A_probs(A_logit, n_cats_per_feature=None):
    """Baseline category probabilities from the multinomial A site.

    The multinomial baseline has a LogisticNormal prior: the posterior site 'A'
    holds logits [..., T, K] and the model uses softmax(A) (fitting/trans.py), with
    phantom categories masked out. Returns that softmax, phantom categories = 0.
    """
    a = np.asarray(A_logit, dtype=float)
    mask = _multinomial_phantom_mask(n_cats_per_feature, a.shape[-2], a.shape[-1])
    if mask is not None:
        a = np.where(mask, -np.inf, a)
    a = a - a.max(axis=-1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=-1, keepdims=True)


def _multinomial_cat_samples(posterior, name, n_features):
    """Per-category posterior samples [S, T, K'] for a multinomial site, or None."""
    if name not in posterior:
        return None
    p = posterior[name]
    if isinstance(p, torch.Tensor):
        p = p.detach().cpu().numpy()
    p = np.asarray(p)
    if p.ndim == 4 and p.shape[1] == 1:
        p = p.squeeze(1)
    if p.ndim == 3 and p.shape[1] == n_features:
        return p
    return None


def _multinomial_p_any_active(posterior, coef_key, vmax_key, n_features,
                              n_cats_per_feature, epsilon):
    """P(coef_k * Vmax_k / softmax(A)_k > epsilon for any real explicit category k),
    per feature [T]; None if the per-category samples are not available."""
    coef = _multinomial_cat_samples(posterior, coef_key, n_features)
    vmax = _multinomial_cat_samples(posterior, vmax_key, n_features)
    A_logit = _multinomial_cat_samples(posterior, 'A', n_features)
    if coef is None or vmax is None or A_logit is None:
        return None
    Kc = coef.shape[2]
    probs = _multinomial_A_probs(A_logit, n_cats_per_feature)[:, :, :Kc]
    active = coef * vmax / np.maximum(probs, 1e-12) > epsilon          # [S, T, Kc]
    mask = _multinomial_phantom_mask(n_cats_per_feature, n_features, A_logit.shape[2])
    if mask is not None:
        active &= ~mask[None, :, :Kc]
    return active.any(axis=2).mean(axis=0)


def _export_multinomial_A(data, A_logit, n_cats_per_feature=None):
    """A_cat{k}_* (k = 0..K-2) and A_K_* (residual, column K-1) as baseline
    probabilities softmax(A), phantom categories 0; the raw logits as A_logit_*."""
    probs = _multinomial_A_probs(A_logit, n_cats_per_feature)
    K = A_logit.shape[2]
    for arr, pre in [(probs, 'A'), (np.asarray(A_logit, dtype=float), 'A_logit')]:
        for k in range(K):
            name = f'{pre}_K' if k == K - 1 else f'{pre}_cat{k}'
            ck = arr[:, :, k]
            data[f'{name}_median'] = np.median(ck, axis=0)
            data[f'{name}_lower'] = np.quantile(ck, 0.025, axis=0)
            data[f'{name}_upper'] = np.quantile(ck, 0.975, axis=0)


def _activity_scale(posterior, distribution, A_samples, n_cats_per_feature=None):
    """
    Denominator of the FDR activity test  P(alpha * Vmax / scale > epsilon).

    - negbinom / binomial: the baseline A (relative change).
    - multinomial: the baseline category probabilities softmax(A) (A holds logits),
      so A_samples must keep its category axis [S, T, K]. Per-category callers
      should use _multinomial_p_any_active / _compute_bayesian_fdr instead.
    - normal / studentt: the residual noise SD ``sigma_y`` (per posterior sample).
      A is a location on (-inf, inf) there, so a ratio to it is meaningless and
      depends on where the data are centred; sigma_y makes the test "effect larger
      than epsilon x the noise SD", which is location-invariant.
    """
    if distribution in ('normal', 'studentt'):
        if 'sigma_y' not in posterior:
            raise ValueError(
                f"FDR activity test for '{distribution}' needs 'sigma_y' in the trans "
                f"posterior (it is sampled by fit_trans for normal/studentt)."
            )
        sig = posterior['sigma_y']
        if isinstance(sig, torch.Tensor):
            sig = sig.detach().cpu().numpy()
        sig = np.asarray(sig, dtype=float)
        if sig.ndim >= 3 and sig.shape[1] == 1:
            sig = sig.squeeze(1)
        return np.maximum(sig, 1e-12)
    if distribution == 'multinomial':
        A_samples = np.asarray(A_samples)
        if A_samples.ndim < 3:
            raise ValueError(
                "FDR activity test for 'multinomial' needs per-category A logits "
                "[S, T, K]; A averaged over categories is a mean logit, not a baseline.")
        return np.maximum(_multinomial_A_probs(A_samples, n_cats_per_feature), 1e-12)
    return np.maximum(A_samples, 1e-12)


class ModelSummarizer:
    """
    Export bayesDREAM results as CSV files for plotting.

    Creates summary tables with:
    - Mean and 95% credible intervals for parameters
    - Cell-wise and feature-wise data
    - Compatible with R for downstream plotting
    """

    def __init__(self, model):
        """
        Initialize summarizer with bayesDREAM model.

        Parameters
        ----------
        model : bayesDREAM
            Fitted bayesDREAM model instance
        """
        self.model = model

    # ========================================================================
    # Grid and Range Building Helpers
    # ========================================================================

    def _build_x_range_from_x_true(self, x_true: np.ndarray, n_grid: int = 2000, eps: float = 1e-6) -> Tuple[np.ndarray, float, float]:
        """
        Build a dense x grid spanning observed x_true range, spaced evenly in log2(x).
        Returns x_range and (x_obs_min, x_obs_max).
        """
        x_true = np.asarray(x_true, dtype=float)
        x_obs_min = max(np.nanmin(x_true), eps)
        x_obs_max = np.nanmax(x_true)
        if not np.isfinite(x_obs_min) or not np.isfinite(x_obs_max) or x_obs_max <= x_obs_min:
            # fallback to a sane range if degenerate
            x_obs_min = eps
            x_obs_max = 1.0
    
        # Create evenly spaced points in log2 space for derivative root finding
        log2_min = np.log2(x_obs_min)
        log2_max = np.log2(x_obs_max)
        
        # widen slightly so bracketing doesn’t fail right at the edges
        pad = 0.25  # in log2 units (~19% each side); tweak if you want
        x_range = 2.0 ** np.linspace(log2_min - pad, log2_max + pad, 6000)
        return x_range, x_obs_min, x_obs_max

    def _single_hill_derivative_roots(
        self,
        alpha: float,
        Vmax: float,
        K: float,
        n: float,
        x_range: np.ndarray,
        compute_third: bool = True
    ) -> Tuple[List[float], List[float], List[float]]:
        """
        Find derivative roots for single Hill function: y(x) = A + alpha * Vmax * x^n / (K^n + x^n)

        Since dy/dx = alpha * dHill/dx, roots of dy/dx are roots of dHill/dx (when alpha != 0).

        Parameters
        ----------
        alpha : float
            Weight/scale factor
        Vmax : float
            Hill amplitude
        K : float
            Half-max concentration
        n : float
            Hill coefficient
        x_range : np.ndarray
            Grid of x values to search for roots
        compute_third : bool
            Whether to compute third derivative roots

        Returns
        -------
        roots_d1 : List[float]
            First derivative roots (where dy/dx = 0)
        roots_d2 : List[float]
            Second derivative roots (where d²y/dx² = 0, inflection points)
        roots_d3 : List[float]
            Third derivative roots (where d³y/dx³ = 0)
        """
        # if alpha is (numerically) zero, y is flat -> all derivatives are ~0; roots are ill-defined.
        if not np.isfinite(alpha) or abs(alpha) < 1e-12:
            return [], [], []
    
        def d1(x):
            return alpha * self._hill_first_derivative(x, Vmax, K, n)
    
        def d2(x):
            return alpha * self._hill_second_derivative(x, Vmax, K, n)
    
        roots1 = self._find_roots_empirical(d1, x_range)
        roots2 = self._find_roots_empirical(d2, x_range)
    
        roots3 = []
        if compute_third:
            def d3(x):
                return alpha * self._hill_third_derivative(x, Vmax, K, n)
            roots3 = self._find_roots_empirical(d3, x_range)
    
        return roots1, roots2, roots3

    def _n_effective_from_ci(self, n_mean, n_lo, n_hi):
        """
        Feature-wise rule: if 0 is inside the 95% CI, treat n as exactly 0
        for *all* downstream calculations.
        """
        n_mean = np.asarray(n_mean, dtype=float)
        n_lo = np.asarray(n_lo, dtype=float)
        n_hi = np.asarray(n_hi, dtype=float)
        zero_in_ci = (n_lo <= 0.0) & (0.0 <= n_hi)
        n_eff = n_mean.copy()
        n_eff[zero_in_ci] = 0.0
        return n_eff, zero_in_ci
    
    def _maybe_zero_scalar(self, x, do_zero: bool):
        """Convenience for per-sample scalars."""
        return 0.0 if do_zero else float(x)

    def _full_log2fc_from_extrema_and_boundaries(
        self,
        A, alpha, Vmax_a, K_a, n_a,
        beta, Vmax_b, K_b, n_b,
        x_range,
        eps=1e-10
    ):
        """
        full_log2fc = log2(y_max / y_min) over x in [0, inf] using:
          - boundary limits at x->0 and x->inf
          - interior extrema from y'(x)=0
    
        Fixes:
          - uses *per-feature widened* x grid that covers observed range AND EC50s
          - uses permissive root finder for y'
          - DOES NOT clamp negative y to eps (invalid for log2); ignores nonpositive candidates
        """
        # --- Hill boundary limits (handle n==0 -> constant 0.5*V) ---
        def hill_limit_at_0(V, n):
            if abs(n) < 1e-15:
                return 0.5 * V
            return V if n < 0 else 0.0
    
        def hill_limit_at_inf(V, n):
            if abs(n) < 1e-15:
                return 0.5 * V
            return 0.0 if n < 0 else V
    
        y0 = A + alpha * hill_limit_at_0(Vmax_a, n_a) + beta * hill_limit_at_0(Vmax_b, n_b)
        yinf = A + alpha * hill_limit_at_inf(Vmax_a, n_a) + beta * hill_limit_at_inf(Vmax_b, n_b)
    
        # --- Build a widened x grid for finding y' roots ---
        xr = np.asarray(x_range, dtype=float)
        xr = xr[np.isfinite(xr) & (xr > 0)]
        if xr.size < 2:
            # fallback wide grid
            xr = np.logspace(-8, 8, 6000)
    
        log2_min = np.log2(np.min(xr))
        log2_max = np.log2(np.max(xr))
    
        # include EC50s in the span
        if np.isfinite(K_a) and K_a > 0:
            log2_min = min(log2_min, np.log2(K_a))
            log2_max = max(log2_max, np.log2(K_a))
        if np.isfinite(K_b) and K_b > 0:
            log2_min = min(log2_min, np.log2(K_b))
            log2_max = max(log2_max, np.log2(K_b))
    
        # extra padding for safety (2^2 = 4x each side)
        pad = 2.0
        xgrid = 2.0 ** np.linspace(log2_min - pad, log2_max + pad, max(6000, xr.size))
    
        # --- y'(x) and roots ---
        def yprime(x):
            return self._additive_hill_first_derivative(
                x, alpha, Vmax_a, K_a, n_a,
                beta, Vmax_b, K_b, n_b
            )
    
        # IMPORTANT: use the permissive root finder
        roots = self._find_roots_empirical_loose(yprime, xgrid)
    
        # --- evaluate candidates ---
        ys = [y0, yinf]
    
        # always include EC50s as candidates (cheap + helps if root finding misses one)
        for xx in (K_a, K_b):
            if np.isfinite(xx) and (xx is not None) and (xx > 0):
                Ha = self._hill_value(xx, Vmax_a, K_a, n_a)
                Hb = self._hill_value(xx, Vmax_b, K_b, n_b)
                ys.append(A + alpha * Ha + beta * Hb)
    
        # extrema candidates
        for r in (roots or []):
            if not (np.isfinite(r) and r > 0):
                continue
            Ha = self._hill_value(r, Vmax_a, K_a, n_a)
            Hb = self._hill_value(r, Vmax_b, K_b, n_b)
            ys.append(A + alpha * Ha + beta * Hb)
    
        ys = np.asarray(ys, dtype=float)
    
        # DO NOT clamp negative/zero values for log2; those are invalid for log2(y)
        ys = ys[np.isfinite(ys) & (ys > eps)]
        if ys.size < 2:
            return np.nan
    
        return float(np.log2(np.max(ys) / np.min(ys)))

    def _full_delta_p_from_extrema_and_boundaries(
        self,
        A, alpha, Vmax_a, K_a, n_a,
        beta, Vmax_b, K_b, n_b,
        x_range,
        eps=1e-10
    ):
        """
        full_delta_p = y_max - y_min over x in [0, inf] using:
          - boundary limits at x->0 and x->inf
          - interior extrema from y'(x)=0

        For binomial distributions where delta_p = p - p_ntc.
        """
        # --- Hill boundary limits (handle n==0 -> constant 0.5*V) ---
        def hill_limit_at_0(V, n):
            if abs(n) < 1e-15:
                return 0.5 * V
            return V if n < 0 else 0.0

        def hill_limit_at_inf(V, n):
            if abs(n) < 1e-15:
                return 0.5 * V
            return 0.0 if n < 0 else V

        y0 = A + alpha * hill_limit_at_0(Vmax_a, n_a) + beta * hill_limit_at_0(Vmax_b, n_b)
        yinf = A + alpha * hill_limit_at_inf(Vmax_a, n_a) + beta * hill_limit_at_inf(Vmax_b, n_b)

        # --- Build a widened x grid for finding y' roots ---
        xr = np.asarray(x_range, dtype=float)
        xr = xr[np.isfinite(xr) & (xr > 0)]
        if xr.size < 2:
            # fallback wide grid
            xr = np.logspace(-8, 8, 6000)

        log2_min = np.log2(np.min(xr))
        log2_max = np.log2(np.max(xr))

        # include EC50s in the span
        if np.isfinite(K_a) and K_a > 0:
            log2_min = min(log2_min, np.log2(K_a))
            log2_max = max(log2_max, np.log2(K_a))
        if np.isfinite(K_b) and K_b > 0:
            log2_min = min(log2_min, np.log2(K_b))
            log2_max = max(log2_max, np.log2(K_b))

        # extra padding for safety (2^2 = 4x each side)
        pad = 2.0
        xgrid = 2.0 ** np.linspace(log2_min - pad, log2_max + pad, max(6000, xr.size))

        # --- y'(x) and roots ---
        def yprime(x):
            return self._additive_hill_first_derivative(
                x, alpha, Vmax_a, K_a, n_a,
                beta, Vmax_b, K_b, n_b
            )

        # IMPORTANT: use the permissive root finder
        roots = self._find_roots_empirical_loose(yprime, xgrid)

        # --- evaluate candidates ---
        ys = [y0, yinf]

        # always include EC50s as candidates (cheap + helps if root finding misses one)
        for xx in (K_a, K_b):
            if np.isfinite(xx) and (xx is not None) and (xx > 0):
                Ha = self._hill_value(xx, Vmax_a, K_a, n_a)
                Hb = self._hill_value(xx, Vmax_b, K_b, n_b)
                ys.append(A + alpha * Ha + beta * Hb)

        # extrema candidates
        for r in (roots or []):
            if not (np.isfinite(r) and r > 0):
                continue
            Ha = self._hill_value(r, Vmax_a, K_a, n_a)
            Hb = self._hill_value(r, Vmax_b, K_b, n_b)
            ys.append(A + alpha * Ha + beta * Hb)

        ys = np.asarray(ys, dtype=float)

        # For delta_p, we don't require positive values (probabilities can be any value)
        ys = ys[np.isfinite(ys)]
        if ys.size < 2:
            return np.nan

        return float(np.max(ys) - np.min(ys))

    def _full_log2fc_candidates_no_roots(
        self,
        A, alpha, Vmax_a, K_a, n_a,
        beta, Vmax_b, K_b, n_b,
        x_candidates,
        eps=1e-10
    ):
        """
        full_log2fc using only boundary limits + supplied interior candidate points.
        Fixes:
          - includes EC50s as candidates
          - ignores nonpositive y instead of clamping to eps
        """
        def hill_limit_at_0(V, n):
            if abs(n) < 1e-15:
                return 0.5 * V
            return V if n < 0 else 0.0
    
        def hill_limit_at_inf(V, n):
            if abs(n) < 1e-15:
                return 0.5 * V
            return 0.0 if n < 0 else V
    
        y0 = A + alpha * hill_limit_at_0(Vmax_a, n_a) + beta * hill_limit_at_0(Vmax_b, n_b)
        yinf = A + alpha * hill_limit_at_inf(Vmax_a, n_a) + beta * hill_limit_at_inf(Vmax_b, n_b)
    
        xs = []
        if x_candidates is not None:
            for x in x_candidates:
                if x is None:
                    continue
                x = float(x)
                if np.isfinite(x) and (x > 0):
                    xs.append(x)
    
        # add EC50s as cheap robust candidates
        for xx in (K_a, K_b):
            if np.isfinite(xx) and (xx is not None) and (xx > 0):
                xs.append(float(xx))
    
        ys = [y0, yinf]
        for x in xs:
            Ha = self._hill_value(x, Vmax_a, K_a, n_a)
            Hb = self._hill_value(x, Vmax_b, K_b, n_b)
            ys.append(A + alpha * Ha + beta * Hb)
    
        ys = np.asarray(ys, dtype=float)
        ys = ys[np.isfinite(ys) & (ys > eps)]
        if ys.size < 2:
            return np.nan
    
        return float(np.log2(np.max(ys) / np.min(ys)))

    def _observed_log2fc_candidates_no_roots(
        self,
        A, alpha, Vmax_a, K_a, n_a,
        beta, Vmax_b, K_b, n_b,
        x_obs_min, x_obs_max,
        x_candidates=None,
        eps=1e-10
    ):
        """
        observed_log2fc over [x_obs_min, x_obs_max] using endpoints + interior candidates.
        Fix: ignores nonpositive y instead of clamping.
        """
        x0 = float(max(x_obs_min, eps))
        x1 = float(max(x_obs_max, eps))
    
        def y_at(x):
            Ha = self._hill_value(x, Vmax_a, K_a, n_a)
            Hb = self._hill_value(x, Vmax_b, K_b, n_b)
            return A + alpha * Ha + beta * Hb
    
        xs = [x0, x1]
    
        if x_candidates is not None:
            for x in x_candidates:
                if x is None:
                    continue
                x = float(x)
                if np.isfinite(x) and (x0 <= x <= x1) and (x > 0):
                    xs.append(x)
    
        # also include EC50s if they fall in-window
        for xx in (K_a, K_b):
            if np.isfinite(xx) and (xx is not None) and (x0 <= xx <= x1):
                xs.append(float(xx))
    
        ys = np.asarray([y_at(x) for x in xs], dtype=float)
        ys = ys[np.isfinite(ys) & (ys > eps)]
        if ys.size < 2:
            return np.nan
    
        return float(np.log2(np.max(ys) / np.min(ys)))

    def _full_delta_p_candidates_no_roots(
        self,
        A, alpha, Vmax_a, K_a, n_a,
        beta, Vmax_b, K_b, n_b,
        x_candidates,
        eps=1e-10
    ):
        """
        full_delta_p using only boundary limits + supplied interior candidate points.
        Returns y_max - y_min (for binomial distributions).
        """
        def hill_limit_at_0(V, n):
            if abs(n) < 1e-15:
                return 0.5 * V
            return V if n < 0 else 0.0

        def hill_limit_at_inf(V, n):
            if abs(n) < 1e-15:
                return 0.5 * V
            return 0.0 if n < 0 else V

        y0 = A + alpha * hill_limit_at_0(Vmax_a, n_a) + beta * hill_limit_at_0(Vmax_b, n_b)
        yinf = A + alpha * hill_limit_at_inf(Vmax_a, n_a) + beta * hill_limit_at_inf(Vmax_b, n_b)

        xs = []
        if x_candidates is not None:
            for x in x_candidates:
                if x is None:
                    continue
                x = float(x)
                if np.isfinite(x) and (x > 0):
                    xs.append(x)

        # add EC50s as cheap robust candidates
        for xx in (K_a, K_b):
            if np.isfinite(xx) and (xx is not None) and (xx > 0):
                xs.append(float(xx))

        ys = [y0, yinf]
        for x in xs:
            Ha = self._hill_value(x, Vmax_a, K_a, n_a)
            Hb = self._hill_value(x, Vmax_b, K_b, n_b)
            ys.append(A + alpha * Ha + beta * Hb)

        ys = np.asarray(ys, dtype=float)
        ys = ys[np.isfinite(ys)]
        if ys.size < 2:
            return np.nan

        return float(np.max(ys) - np.min(ys))

    def _observed_delta_p_candidates_no_roots(
        self,
        A, alpha, Vmax_a, K_a, n_a,
        beta, Vmax_b, K_b, n_b,
        x_obs_min, x_obs_max,
        x_candidates=None,
        eps=1e-10
    ):
        """
        observed_delta_p over [x_obs_min, x_obs_max] using endpoints + interior candidates.
        Returns y_max - y_min (for binomial distributions).
        """
        x0 = float(max(x_obs_min, eps))
        x1 = float(max(x_obs_max, eps))

        def y_at(x):
            Ha = self._hill_value(x, Vmax_a, K_a, n_a)
            Hb = self._hill_value(x, Vmax_b, K_b, n_b)
            return A + alpha * Ha + beta * Hb

        xs = [x0, x1]

        if x_candidates is not None:
            for x in x_candidates:
                if x is None:
                    continue
                x = float(x)
                if np.isfinite(x) and (x0 <= x <= x1) and (x > 0):
                    xs.append(x)

        # also include EC50s if they fall in-window
        for xx in (K_a, K_b):
            if np.isfinite(xx) and (xx is not None) and (x0 <= xx <= x1):
                xs.append(float(xx))

        ys = np.asarray([y_at(x) for x in xs], dtype=float)
        ys = ys[np.isfinite(ys)]
        if ys.size < 2:
            return np.nan

        return float(np.max(ys) - np.min(ys))

    def _is_flat_feature(self,
                         alpha_lower, alpha_upper,
                         beta_lower, beta_upper,
                         n_a_lower, n_a_upper,
                         n_b_lower, n_b_upper):
        """
        A feature is flat if neither Hill component is active.
        """
        dep_a = not (alpha_lower <= 0 <= alpha_upper) and not (n_a_lower <= 0 <= n_a_upper)
        dep_b = not (beta_lower  <= 0 <= beta_upper) and not (n_b_lower <= 0 <= n_b_upper)
        return not (dep_a or dep_b)

    def _build_u_range_from_observed_x(
        self,
        x_obs_min: float,
        x_obs_max: float,
        x_ntc: float,
        n_grid: int = 2000,
        pad_u: float = 0.25,     # same idea as your pad in log2 units
        eps: float = 1e-10
    ) -> np.ndarray:
        x0 = max(float(x_obs_min), eps)
        x1 = max(float(x_obs_max), eps)
        xntc = max(float(x_ntc), eps)
    
        u_min = np.log2(x0) - np.log2(xntc)
        u_max = np.log2(x1) - np.log2(xntc)
    
        # widen slightly
        u = np.linspace(u_min - pad_u, u_max + pad_u, int(n_grid))
        return u
    
    def _g_derivs_at_u(
        self,
        u: np.ndarray,
        A, alpha, Vmax_a, K_a, n_a,
        beta, Vmax_b, K_b, n_b,
        x_ntc: float,
        eps: float = 1e-10
    ):
        """
        Vectorized g'(u), g''(u), g'''(u) for:
          g(u) = log2(y(x)) - log2(y_ntc),  x = x_ntc * 2^u
          y(x) = A + alpha*Ha(x) + beta*Hb(x)
        Uses S=y, S',S'',S''' w.r.t x and chain-rule to u.
    
        Returns: g1, g2, g3 arrays (same shape as u).
        """
        u = np.asarray(u, dtype=float)
        x = max(float(x_ntc), eps) * (2.0 ** u)
        ln2 = np.log(2.0)
    
        # S(x)
        # (use your stable hill_value; vectorize via np.vectorize or do explicit log-space like you did elsewhere)
        # We'll do explicit log-space for speed/consistency:
        x_safe = np.maximum(x, eps)
    
        def hill_vec(Vmax, K, n):
            K_safe = max(float(K), eps)
            n = float(n)
            if abs(n) < 1e-15:
                return np.full_like(x_safe, 0.5 * float(Vmax), dtype=float)
            x_n = self._exp_clip(n * np.log(x_safe))
            K_n = self._exp_clip(n * np.log(K_safe))
            return float(Vmax) * x_n / (K_n + x_n)
    
        Ha = hill_vec(Vmax_a, K_a, n_a)
        Hb = hill_vec(Vmax_b, K_b, n_b)
        S = float(A) + float(alpha) * Ha + float(beta) * Hb
        S = np.where(np.isfinite(S), S, np.nan)
    
        # S', S'', S''' (w.r.t x)
        Sp  = self._additive_hill_first_derivative(x_safe,  alpha, Vmax_a, K_a, n_a, beta, Vmax_b, K_b, n_b)
        Spp = self._additive_hill_second_derivative(x_safe, alpha, Vmax_a, K_a, n_a, beta, Vmax_b, K_b, n_b)
        Sppp= self._additive_hill_third_derivative(x_safe,  alpha, Vmax_a, K_a, n_a, beta, Vmax_b, K_b, n_b)
    
        # Guard bad S
        bad = ~np.isfinite(S) | (S <= eps)
        if np.all(bad):
            nan = np.full_like(u, np.nan, dtype=float)
            return nan, nan, nan
    
        # ratios
        r1 = Sp / S
        r2 = Spp / S
        r3 = Sppp / S
    
        # g'(u) = x * S'/S
        g1 = x_safe * r1
    
        # g''(u) = ln2 * [ x*S'/S + x^2*S''/S - x^2*(S'/S)^2 ]
        x2 = x_safe * x_safe
        g2 = ln2 * (x_safe * r1 + x2 * r2 - x2 * (r1 ** 2))
    
        # g'''(u) = (ln2)^2 * [ x*r1 + 3x^2*r2 - 3x^2*r1^2 + x^3*r3 - 3x^3*r1*r2 + 2x^3*r1^3 ]
        x3 = x2 * x_safe
        ln2_sq = ln2 * ln2
        g3 = ln2_sq * (x_safe * r1 + 3.0 * x2 * r2 - 3.0 * x2 * (r1 ** 2)
                       + x3 * r3 - 3.0 * x3 * r1 * r2 + 2.0 * x3 * (r1 ** 3))
    
        # Apply bad-mask
        g1 = np.where(bad, np.nan, g1)
        g2 = np.where(bad, np.nan, g2)
        g3 = np.where(bad, np.nan, g3)
        return g1, g2, g3

    def _S_derivs_at_u(
        self,
        u: np.ndarray,
        A, alpha, Vmax_a, K_a, n_a,
        beta, Vmax_b, K_b, n_b,
        x_ntc: float,
        eps: float = 1e-12
    ):
        u = np.asarray(u, dtype=float)
        x = max(float(x_ntc), eps) * (2.0 ** u)
        x = np.maximum(x, eps)
    
        # S(x)
        Ha = np.vectorize(self._hill_value)(x, Vmax_a, K_a, n_a)
        Hb = np.vectorize(self._hill_value)(x, Vmax_b, K_b, n_b)
        S  = float(A) + float(alpha) * Ha + float(beta) * Hb
    
        # derivatives wrt x
        Sp   = self._additive_hill_first_derivative (x, alpha, Vmax_a, K_a, n_a, beta, Vmax_b, K_b, n_b, epsilon=1e-12)
        Spp  = self._additive_hill_second_derivative(x, alpha, Vmax_a, K_a, n_a, beta, Vmax_b, K_b, n_b, epsilon=1e-12)
        Sppp = self._additive_hill_third_derivative (x, alpha, Vmax_a, K_a, n_a, beta, Vmax_b, K_b, n_b, epsilon=1e-12)
    
        # log2FC is undefined if S<=0; mask these out so they don't create bracketing artifacts
        bad = ~np.isfinite(S) | (S <= eps)
        S    = np.where(bad, np.nan, S)
        Sp   = np.where(bad, np.nan, Sp)
        Spp  = np.where(bad, np.nan, Spp)
        Sppp = np.where(bad, np.nan, Sppp)
    
        return x, S, Sp, Spp, Sppp
    
    def _find_roots_on_grid(
        self,
        func_u,
        u_grid,
        *,
        tol_u_dedup=1e-3,
        flat_atol=1e-10,
        flat_q=0.95,
        include_tangent=True,
        tangent_atol=None,
        tangent_neighbor_mult=25.0,
        maxiter=200,
    ):
        """
        Robust 1D root finder on a fixed grid:
          - sign-change bracketing on adjacent grid points
          - optional tangent roots (touching 0)
          - flat-curve bailout to avoid spurious/infinite roots
    
        Parameters
        ----------
        func_u : callable
            Vectorized: takes u array -> y array (same length).
        u_grid : array-like
            Monotone grid in u.
        tol_u_dedup : float
            Deduplicate roots closer than this in u.
        flat_atol : float
            If the function is essentially zero everywhere (robustly), return [].
        flat_q : float
            Quantile of |y| used to estimate amplitude for flatness.
        include_tangent : bool
            Also detect "touching" roots without sign change.
        tangent_atol : float or None
            Absolute tolerance for tangent detection. If None, set from robust amplitude.
        tangent_neighbor_mult : float
            Neighbors must be this many times larger than tangent_atol to accept tangent.
        """
        u = np.asarray(u_grid, dtype=float).ravel()
        if u.size < 3:
            return []
    
        y = np.asarray(func_u(u), dtype=float).ravel()
        if y.size != u.size:
            raise ValueError(f"func_u(u_grid) returned shape {y.shape}, expected {(u.size,)}")
    
        finite = np.isfinite(u) & np.isfinite(y)
        if finite.sum() < 3:
            return []
    
        # ---- flat-curve bailout (prevents "infinite roots" in near-zero curves)
        amp = np.nanquantile(np.abs(y[finite]), flat_q)
        if (not np.isfinite(amp)) or (amp < flat_atol):
            return []
    
        # choose tangent threshold
        if tangent_atol is None:
            tangent_atol = max(1e-12, 1e-6 * amp)
    
        def f_scalar(z):
            return float(np.asarray(func_u(np.array([z], dtype=float))).ravel()[0])
    
        roots = []
    
        # ---- sign-change bracketing on ADJACENT points (no deadband / no snapping)
        for i in range(u.size - 1):
            if not (np.isfinite(y[i]) and np.isfinite(y[i + 1])):
                continue
    
            ui, uj = u[i], u[i + 1]
            yi, yj = y[i], y[i + 1]
    
            # exact zeros on grid
            if yi == 0.0:
                roots.append(ui)
                continue
            if yj == 0.0:
                roots.append(uj)
                continue
    
            # strict sign change
            if yi * yj < 0.0:
                try:
                    r = brentq(f_scalar, ui, uj, maxiter=maxiter)
                    if np.isfinite(r):
                        roots.append(r)
                except Exception:
                    pass
    
        # ---- tangent roots (touching 0 without sign change)
        if include_tangent:
            ay = np.abs(y)
            for i in range(1, u.size - 1):
                if not (np.isfinite(y[i - 1]) and np.isfinite(y[i]) and np.isfinite(y[i + 1])):
                    continue
    
                if ay[i] > tangent_atol:
                    continue
    
                # local minimum of |y|
                if not (ay[i] <= ay[i - 1] and ay[i] <= ay[i + 1]):
                    continue
    
                # neighbors must be clearly away from zero
                if (ay[i - 1] < tangent_neighbor_mult * tangent_atol) or (ay[i + 1] < tangent_neighbor_mult * tangent_atol):
                    continue
    
                # same sign on both sides = touching
                if np.sign(y[i - 1]) == np.sign(y[i + 1]):
                    roots.append(u[i])
    
        # ---- dedup & sort
        roots = sorted([float(r) for r in roots if np.isfinite(r)])
        if not roots:
            return []
    
        deduped = [roots[0]]
        for r in roots[1:]:
            if abs(r - deduped[-1]) > tol_u_dedup:
                deduped.append(r)
    
        return deduped

    def _find_roots_empirical_ugrid(
        self,
        func_u,
        u_range: np.ndarray,
        tol_u_dedup: float = 1e-3,
        zero_atol: float = 1e-12,
        zero_rtol: float = 1e-9,
        noise_mult: float = 8.0,
        hysteresis: float = 3.0,
        include_near_zero_minima: bool = True,
        brentq_maxiter: int = 100,
    ) -> List[float]:
        """
        Robust root finder on a u-grid that:
          - returns [] for truly flat curves (prevents 'infinite roots')
          - avoids spurious roots in long near-zero plateaus / jittery regions
          - still finds real roots (including sign-change roots) reliably
    
        Strategy:
          1) Compute a deadband threshold thr using scale + noise floor (MAD of diffs).
          2) Snap |y|<=thr to 0 for sign bookkeeping.
          3) Bracket roots only between successive NONZERO sign points (skips plateaus).
          4) Optionally add tangent roots via isolated minima of |y| near 0.
        """
        u = np.asarray(u_range, dtype=float)
        if u.size < 2:
            return []
    
        y = np.asarray(func_u(u), dtype=float)
    
        finite = np.isfinite(u) & np.isfinite(y)
        if finite.sum() < 3:
            return []
    
        uu = u[finite]
        yy = y[finite]
    
        # scale
        scale = np.nanmax(np.abs(yy))
        if not np.isfinite(scale) or scale == 0.0:
            return []
    
        # noise floor from finite first differences
        dy = np.diff(yy)
        dy = dy[np.isfinite(dy)]
        if dy.size > 0:
            mad = np.median(np.abs(dy - np.median(dy)))
            noise = 1.4826 * mad
        else:
            noise = 0.0
    
        thr = max(zero_atol, zero_rtol * scale, noise_mult * noise)
        thr_hi = hysteresis * thr
    
        # --- flat curve guard: if everything is inside deadband, treat as "no roots"
        if np.all(np.abs(yy) <= thr):
            return []
    
        # snap for sign bookkeeping
        y_snap = yy.copy()
        y_snap[np.abs(y_snap) <= thr] = 0.0
        s = np.sign(y_snap)
    
        roots: List[float] = []
    
        # --- 1) sign-change roots, bracketing ONLY between nonzero sign points
        nz = np.where(s != 0)[0]
        if nz.size >= 2:
            for a, b in zip(nz[:-1], nz[1:]):
                if s[a] == s[b]:
                    continue
    
                uL, uR = float(uu[a]), float(uu[b])
    
                # hysteresis: at least one endpoint must be meaningfully away from 0
                if (abs(yy[a]) < thr_hi) and (abs(yy[b]) < thr_hi):
                    continue
    
                try:
                    root = brentq(
                        lambda z: float(np.asarray(func_u(np.array([z]))).ravel()[0]),
                        uL, uR,
                        maxiter=brentq_maxiter
                    )
                except Exception:
                    # fallback: linear interpolation in u
                    yL = float(yy[a]); yR = float(yy[b])
                    t = abs(yL) / (abs(yL) + abs(yR))
                    root = uL + t * (uR - uL)
    
                if np.isfinite(root):
                    roots.append(float(root))
    
        # --- 2) tangent roots: isolated minima of |y| near 0
        if include_near_zero_minima and yy.size >= 3:
            ay = np.abs(yy)
            mins = np.where((ay[1:-1] <= ay[:-2]) & (ay[1:-1] <= ay[2:]))[0] + 1
            for i in mins:
                if ay[i] > thr:
                    continue
    
                # "isolated": neighbors should be clearly away from zero
                if (ay[i - 1] < thr_hi) and (ay[i + 1] < thr_hi):
                    continue
    
                # and it's a touch (no sign change across neighbors)
                if np.sign(yy[i - 1]) == 0 or np.sign(yy[i + 1]) == 0:
                    continue
                if np.sign(yy[i - 1]) != np.sign(yy[i + 1]):
                    continue
    
                roots.append(float(uu[i]))
    
        if not roots:
            return []
    
        # de-duplicate in u
        roots = np.array([r for r in roots if np.isfinite(r)], dtype=float)
        if roots.size == 0:
            return []
    
        roots.sort()
        out = [float(roots[0])]
        last = float(roots[0])
        for r in roots[1:]:
            r = float(r)
            if abs(r - last) > tol_u_dedup:
                out.append(r)
                last = r
    
        return out

    def _roots_x_to_u_str(self, roots_x: List[float], x_ntc: float, eps: float = 1e-10) -> str:
        if (roots_x is None) or (len(roots_x) == 0) or (x_ntc is None) or (not np.isfinite(x_ntc)) or (x_ntc <= 0):
            return np.nan
        log2_xntc = np.log2(max(float(x_ntc), eps))
        u = []
        for r in roots_x:
            if r is None:
                continue
            r = float(r)
            if np.isfinite(r) and (r > 0):
                u.append(np.log2(max(r, eps)) - log2_xntc)
        if len(u) == 0:
            return np.nan
        return ";".join([f"{val:.4f}" for val in u])


    # ========================================================================
    # Technical Fit Summary
    # ========================================================================

    def save_ntc_summary(
        self,
        output_dir: Optional[str] = None,
        modality_name: Optional[str] = None
    ):
        """
        Save NTC fit parameters as feature-wise CSV.

        Creates: ntc_feature_summary_{modality}.csv

        Columns:
        - feature: Feature name
        - modality: Modality name
        - distribution: Distribution type
        - group_{i}_alpha_y_median: Median alpha_y for group i (point estimate from fit_ntc)
        - group_{i}_alpha_y_lower: 2.5% quantile for group i
        - group_{i}_alpha_y_upper: 97.5% quantile for group i

        Parameters
        ----------
        output_dir : str, optional
            Output directory (default: model.output_dir/model.label)
        modality_name : str, optional
            Modality to export (default: primary modality)
        """
        if output_dir is None:
            output_dir = os.path.join(self.model.output_dir, self.model.label)

        if modality_name is None:
            modality_name = self.model.primary_modality

        # Get modality
        modality = self.model.get_modality(modality_name)

        # Check if technical fit has been run for this modality
        if not hasattr(modality, 'alpha_y_prefit') or modality.alpha_y_prefit is None:
            raise ValueError(f"NTC fit not found for modality '{modality_name}'. Run fit_ntc() first.")

        # Get alpha_y for this modality (prefer distribution-specific versions)
        if hasattr(modality, 'alpha_y_prefit_mult') and modality.alpha_y_prefit_mult is not None:
            alpha_y = modality.alpha_y_prefit_mult  # [C, T] point estimate
        elif hasattr(modality, 'alpha_y_prefit_add') and modality.alpha_y_prefit_add is not None:
            alpha_y = modality.alpha_y_prefit_add  # [C, T] point estimate
        else:
            alpha_y = modality.alpha_y_prefit  # [C, T] point estimate

        # Convert to numpy if tensor
        if isinstance(alpha_y, torch.Tensor):
            alpha_y = alpha_y.cpu().numpy()

        # For multinomial, alpha_y is [C, T, K]; for all others, [C, T].
        # If an old-format tensor with a leading samples dim (S) was stored, collapse it.
        if modality.distribution == 'multinomial':
            if alpha_y.ndim == 4:  # [S, C, T, K] — collapse S
                alpha_y = alpha_y.mean(axis=0)
            # alpha_y is now [C, T, K]
        else:
            if alpha_y.ndim == 3:  # [S, C, T] — collapse S
                alpha_y = alpha_y.mean(axis=0)
            # alpha_y is now [C, T]

        # Get feature names - prefer modality.feature_ids (what users see)
        if modality.feature_ids is not None:
            feature_names = modality.feature_ids
        else:
            feature_names = modality.feature_meta.index.tolist()

        _fn_series = pd.Series(feature_names, dtype=str)
        if not _fn_series.is_unique:
            _dupes = _fn_series[_fn_series.duplicated()].unique().tolist()
            raise ValueError(
                f"Resolved feature names for modality '{modality_name}' are not unique "
                f"({len(_dupes)} duplicated value(s), e.g. {_dupes[:5]}). "
                "feature_meta.index must be unique per feature, or set "
                "modality.feature_ids explicitly."
            )

        n_features = len(feature_names)
        n_groups = alpha_y.shape[0]  # [C, T] → C groups

        alpha_median = alpha_y  # [C, T] — point estimate stored as median at fit time
        alpha_lower = alpha_y  # no uncertainty (point estimate)
        alpha_upper = alpha_y

        # Extract mu_ntc and o_y medians from posterior_samples_ntc ([S, T] → [T])
        def _extract_scalar_posterior(ps, key):
            v = ps.get(key)
            if v is None:
                return None
            if isinstance(v, torch.Tensor):
                v = v.cpu().numpy()
            if v.ndim == 1:
                return v
            return np.median(v, axis=0).flatten()  # collapse samples + any extra dims → [T]

        ps = getattr(modality, 'posterior_samples_ntc', None) or {}
        mu_ntc_vals = _extract_scalar_posterior(ps, 'mu_ntc')
        o_y_vals    = _extract_scalar_posterior(ps, 'o_y')

        # Build DataFrame
        cis_gene = getattr(self.model, 'cis_gene', None)
        is_primary = modality_name == self.model.primary_modality
        data = {'feature': feature_names}
        if is_primary and cis_gene is not None:
            data['is_cis_gene'] = [f == cis_gene for f in feature_names]
        data['modality'] = modality_name
        data['distribution'] = modality.distribution

        # Add columns for each group.
        # For multinomial alpha_y is [C, T, K]: export one column per (group, category).
        # For all others alpha_y is [C, T]: one column per group.
        if modality.distribution == 'multinomial':
            K_alpha = alpha_median.shape[2]
            for g in range(n_groups):
                for k in range(K_alpha):
                    data[f'group_{g}_alpha_y_cat{k}_median'] = alpha_median[g, :, k]
                    data[f'group_{g}_alpha_y_cat{k}_lower'] = alpha_lower[g, :, k]
                    data[f'group_{g}_alpha_y_cat{k}_upper'] = alpha_upper[g, :, k]
        else:
            for g in range(n_groups):
                data[f'group_{g}_alpha_y_median'] = alpha_median[g, :]
                data[f'group_{g}_alpha_y_lower'] = alpha_lower[g, :]
                data[f'group_{g}_alpha_y_upper'] = alpha_upper[g, :]

        if mu_ntc_vals is not None:
            data['mu_ntc'] = mu_ntc_vals
        if o_y_vals is not None:
            data['o_y'] = o_y_vals

        df = pd.DataFrame(data)

        # Append cis gene row if this is the primary modality and alpha_x_prefit is available
        alpha_x = getattr(self.model, 'alpha_x_prefit', None)
        cis_appended = False
        if is_primary and cis_gene is not None and alpha_x is not None:
            alpha_x_np = alpha_x.cpu().numpy() if isinstance(alpha_x, torch.Tensor) else np.asarray(alpha_x)
            cis_ps = getattr(self.model.get_modality('cis'), 'posterior_samples_ntc', None) or {}
            cis_mu = _extract_scalar_posterior(cis_ps, 'mu_ntc')
            cis_oy = _extract_scalar_posterior(cis_ps, 'o_x')  # stored as o_x in cis modality
            cis_row = {
                'feature': cis_gene,
                'is_cis_gene': True,
                'modality': modality_name,
                'distribution': modality.distribution,
            }
            for g in range(n_groups):
                val = float(alpha_x_np[g]) if g < len(alpha_x_np) else float('nan')
                cis_row[f'group_{g}_alpha_y_median'] = val
                cis_row[f'group_{g}_alpha_y_lower'] = val
                cis_row[f'group_{g}_alpha_y_upper'] = val
            if mu_ntc_vals is not None:
                cis_row['mu_ntc'] = float(cis_mu[0]) if cis_mu is not None else float('nan')
            if o_y_vals is not None:
                cis_row['o_y'] = float(cis_oy[0]) if cis_oy is not None else float('nan')
            df = pd.concat([df, pd.DataFrame([cis_row])], ignore_index=True)
            cis_appended = True

        # Save
        os.makedirs(output_dir, exist_ok=True)
        output_file = os.path.join(output_dir, f'ntc_feature_summary_{modality_name}.csv')
        df.to_csv(output_file, index=False)

        print(f"[SAVE] Technical summary saved to {output_file}")
        print(f"       {len(df)} features × {n_groups} groups ({n_features} trans + cis gene)"
              if cis_appended
              else f"       {n_features} features × {n_groups} groups")

        return df

    # ========================================================================
    # Cis Fit Summary
    # ========================================================================

    def save_cis_summary(
        self,
        output_dir: Optional[str] = None,
        include_cell_level: bool = True,
        x_ntc: Optional[float] = None
    ):
        """
        Save cis fit parameters as guide-wise and cell-wise CSVs.

        Creates:
        - cis_guide_summary.csv: Guide-level summary
        - cis_cell_summary.csv: Cell-level data (if include_cell_level=True)

        log2FC reference -- x_ntc vs. x_ntc_matched (IMPORTANT):
        Two different "NTC baseline" quantities are reported. `x_ntc` comes from
        fit_ntc()'s mu_ntc -- the direct mean parameter of a single-layer
        NegBinomial (mu_final = mu_ntc*alpha*sum_factor *is* the NB mean), i.e. an
        arithmetic mean. `x_true`/`x_eff_g` (everything else in these CSVs) come
        from fit_cis(), which has an EXTRA layer on top: log2(x_true) ~
        Normal(log2(x_eff_g), sigma_eff), so x_true is log-normally distributed
        around x_eff_g at the cell level, and x_eff_g is the MEDIAN of that
        log-normal, not its mean (mean = median * 2**(0.5*ln(2)*sigma_eff**2)).
        log2FC-ing x_eff_g/x_true against x_ntc therefore mixes a median-type and
        a mean-type quantity, baking a systematic offset (~0.5*ln(2)*sigma_eff**2
        in log2 units) into every guide's log2FC -- confirmed empirically
        (2026-09-21, IKZF1/Panten): with independent_mu_sigma, the model's own
        fitted NTC-group mu_target came out ~0.08 log2 units below x_ntc, matching
        that formula for sigma_eff~0.5, while a normal-normal shrinkage estimate
        showed the prior was far too weak to produce a shift that size on its own.
        `x_ntc_matched` (median of self.model.x_true restricted to NTC cells) is
        the correct CELL-level reference and is what cell_df's log2fc_x_true_*
        uses. `x_ntc` is still reported for reference/backward compatibility,
        but comparisons between guides are the only thing unaffected by using it
        (they share the same offset); the absolute "0 = no change from NTC"
        calibration is not. This same mismatch does NOT apply to
        save_trans_summary()'s y_ntc -- the trans (Hill) model has no analogous
        extra latent layer (mu_y feeds directly into the NB mean, see
        bayesDREAM.fitting.distributions.sample_negbinom_trans), so y_ntc and
        trans-fitted quantities are already the same (arithmetic-mean) kind of
        quantity.

        A SECOND, separate aggregation-level mismatch applies within guide_df:
        x_true_median/x_eff_g_median there are GUIDE-level (one value per
        guide_used/guide row, unweighted by how many cells that guide has), so
        log2FC-ing them against `x_ntc_matched` (a CELL-level median, weighted
        toward whichever NTC guide happens to have more cells) is *itself* a
        mismatch, of the same flavor as x_ntc vs x_true above -- confirmed
        empirically (2026-09-21, IKZF1/Panten): the unweighted median of NTC
        guides' own x_eff_g_median values differed from the cell-weighted
        x_ntc_matched by ~0.03 log2 units, matching the residual offset seen
        after the x_ntc fix above. guide_df therefore computes its own
        guide-level references -- `x_true_ntc_matched` (median of x_true_median
        among NTC guide_used rows) and `x_eff_g_ntc_matched` (median of
        x_eff_g_median among NTC rows) -- and log2fc_x_true_*/log2fc_x_eff_g_*
        use THOSE, not `x_ntc_matched`. cell_df has no such issue: its
        x_true_median is already cell-level, matching `x_ntc_matched` exactly.

        Guide-level columns (single-guide mode):
        - guide_used: Guide + guide_covariates identity (e.g. CRISPRi/CRISPRa arm) --
          the row grain here, 1:1 with the model's own guide_code
        - guide: Bare guide identifier (may repeat across rows if reused across arms)
        - <guide_covariates/guide_covariates_ntc column(s)>: e.g. the arm/cell_line
          column guide_used was split by, surfaced directly (one value per row)
        - target: Target gene
        - n_cells: Number of cells
        - x_true_median: Median (across posterior draws) of the per-draw cross-cell
          MEDIAN x_true within guide_used (not a mean -- a cross-cell mean would
          be inflated relative to x_eff_g by a Jensen's-gap factor, the same
          mean-vs-median issue x_ntc_matched addresses elsewhere in this
          docstring) -- matches self.model.x_true's own median-as-point-estimate
          convention, and is directly comparable to x_eff_g_median for the same guide
        - x_true_lower: 2.5% quantile
        - x_true_upper: 97.5% quantile
        - raw_counts_median: Median raw counts across the guide_used's cells
        - x_eff_g_median/lower/upper: Per-guide_code effective expression latent (if available)
        - sigma_eff_median: Per-guide_code effect uncertainty latent (if available)
        - x_ntc: fit_ntc()'s NTC baseline (reference only -- see note above, NOT a log2FC denominator)
        - x_ntc_matched: cell-level NTC reference (reference only here -- NOT what
          log2fc_x_true_*/log2fc_x_eff_g_* below use; see the aggregation-level note above)
        - x_true_ntc_matched, log2fc_x_true_median/lower/upper: x_true_ntc_matched is the
          median of x_true_median among NTC guide_used rows; log2fc_* = log2(value) -
          log2(x_true_ntc_matched) (omitted if it can't be resolved)
        - x_eff_g_ntc_matched, log2fc_x_eff_g_median/lower/upper: x_eff_g_ntc_matched is the
          median of x_eff_g_median among NTC guide_used rows; log2fc_* = log2(value) -
          log2(x_eff_g_ntc_matched) (omitted if it can't be resolved)

        Guide-level columns (high MOI mode):
        - guide: Guide name
        - targets: Comma-separated target gene(s)
        - n_cells: Number of cells carrying this guide
        - x_eff_g_median: Median per-guide effective expression
        - x_eff_g_lower: 2.5% quantile
        - x_eff_g_upper: 97.5% quantile
        - sigma_eff_median: Median per-guide effect uncertainty
        - raw_counts_median: Median raw counts for cells carrying this guide
        - x_ntc, x_ntc_matched: reference only (see note above); NOT the log2FC denominator
        - x_eff_g_ntc_matched, log2fc_x_eff_g_median/lower/upper: as x_eff_g_ntc_matched
          above (median of x_eff_g_median among NTC guides)

        Cell-level columns:
        - cell: Cell barcode
        - guide, guide_used: Guide identity (single-guide mode only; see guide_df above)
        - <guide_covariates/guide_covariates_ntc column(s)>: as in guide_df (single-guide mode only)
        - target: Target classification (cis gene or 'ntc')
        - technical_group_code: Technical group (if available)
        - x_true_median: Cell-level x_true, median across posterior draws -- identical
          to self.model.x_true for this cell
        - x_true_lower: 2.5% quantile
        - x_true_upper: 97.5% quantile
        - raw_counts: Raw counts for this cell
        - x_ntc, x_ntc_matched, log2fc_x_true_median/lower/upper: as above

        Parameters
        ----------
        output_dir : str, optional
            Output directory (default: model.output_dir/model.label)
        include_cell_level : bool
            Whether to save cell-level summary (default: True)
        x_ntc : float, optional
            Manual override for the reported (reference-only, NOT the log2FC
            denominator -- see note above) fit_ntc()-derived NTC baseline. If not
            given, resolved from the cis modality's own NTC fit (mean of
            posterior_samples_ntc['mu_ntc']) -- the same source/convention
            save_trans_summary() uses.
        """
        if output_dir is None:
            output_dir = os.path.join(self.model.output_dir, self.model.label)

        # Check if cis fit has been run
        if not hasattr(self.model, 'x_true') or self.model.x_true is None:
            raise ValueError("Cis fit not found. Run fit_cis() first.")

        is_high_moi = getattr(self.model, 'is_high_moi', False)

        cis_ps_all = getattr(self.model, 'posterior_samples_cis', None) or {}
        is_lean_cis = is_lean_posterior(cis_ps_all)

        def _lean_ci(key):
            """Fetch precomputed (lower, upper) sibling arrays for `key` when lean-loaded."""
            lo = cis_ps_all.get(f'{key}_lower')
            hi = cis_ps_all.get(f'{key}_upper')
            if lo is None or hi is None:
                return None
            if isinstance(lo, torch.Tensor):
                lo = lo.cpu().numpy()
            if isinstance(hi, torch.Tensor):
                hi = hi.cpu().numpy()
            return lo, hi

        # Get x_true samples — shape is [n_samples, n_cells] (cell-level).
        # When lean-loaded, this is the [1, n_cells] median singleton (see
        # bayesDREAM.io.load._reduce_posterior_samples) — real CI width comes
        # from the 'x_true_lower'/'x_true_upper' sibling keys via _lean_ci().
        if hasattr(self.model, 'posterior_samples_cis') and 'x_true' in self.model.posterior_samples_cis:
            x_true_cell_samples = self.model.posterior_samples_cis['x_true']
            if isinstance(x_true_cell_samples, torch.Tensor):
                x_true_cell_samples = x_true_cell_samples.cpu().numpy()
        else:
            # Use point estimate
            x_true_pt = self.model.x_true
            if isinstance(x_true_pt, torch.Tensor):
                x_true_pt = x_true_pt.cpu().numpy()
            x_true_cell_samples = x_true_pt[np.newaxis, :]  # [1, n_cells]

        # Get raw counts from cis modality
        cis_mod = self.model.get_modality('cis')
        cis_counts = cis_mod.counts[0, :]  # [n_cells]
        if hasattr(cis_counts, 'toarray'):
            # cis_mod.counts is sparse: counts[0, :] is a (1, n_cells) sparse row
            # matrix, not a dense 1D array. Downstream fancy/boolean indexing
            # (cis_counts[guide_cell_indices], cis_counts[cell_mask]) would then
            # index scipy's first axis (length 1) instead of the cell axis.
            cis_counts = cis_counts.toarray().ravel()

        # Resolve x_ntc (cis gene's own NTC-baseline expression, linear scale) --
        # same convention/source as save_trans_summary(): mean of the cis modality's
        # own mu_ntc posterior draws (fit_ntc(), a single-layer NegBinomial where
        # mu_ntc directly *is* the NB mean -- an arithmetic-mean-type quantity).
        # Kept and reported (as the 'x_ntc' column) for reference/backward
        # compatibility, but NOT used as the log2FC denominator below -- see
        # x_ntc_matched.
        _x_ntc = float(x_ntc) if x_ntc is not None else None
        if _x_ntc is None:
            try:
                if hasattr(cis_mod, 'posterior_samples_ntc') and cis_mod.posterior_samples_ntc is not None:
                    if 'mu_ntc' in cis_mod.posterior_samples_ntc:
                        mu_ntc_cis = cis_mod.posterior_samples_ntc['mu_ntc']
                        if isinstance(mu_ntc_cis, torch.Tensor):
                            mu_ntc_cis = mu_ntc_cis.cpu().numpy()
                        _x_ntc = float(np.asarray(mu_ntc_cis).mean())
            except Exception:
                pass

        # Resolve x_ntc_matched: the median of the model's own x_true, restricted
        # to NTC cells -- the actual log2FC denominator used below.
        #
        # Why not x_ntc: fit_ntc()'s mu_ntc is the direct mean parameter of a
        # single-layer NegBinomial (mu_final = mu_ntc * alpha * sum_factor is
        # literally the NB's mean) -- an arithmetic mean, with no per-cell latent
        # layer underneath it. fit_cis()'s x_true has an EXTRA layer on top of
        # x_eff_g: log2(x_true) ~ Normal(log2(x_eff_g), sigma_eff), i.e. x_true is
        # log-normally distributed around x_eff_g at the cell level, and x_eff_g
        # (hence every x_eff_g_median/x_true_median value in this file) is the
        # MEDIAN of that log-normal, not its mean. For a log-normal,
        # mean = median * 2**(0.5*ln(2)*sigma_eff**2), so log2(x_ntc) sits above
        # log2(x_ntc_matched) by roughly that same gap whenever sigma_eff > 0 --
        # confirmed empirically (2026-09-21, IKZF1/Panten, independent_mu_sigma):
        # the model's own fitted mu_target for the 'ntc' target group came out
        # ~0.08 log2 units below x_ntc, matching 0.5*ln(2)*sigma_eff**2 for
        # sigma_eff~0.5 almost exactly, while a normal-normal shrinkage estimate
        # showed the prior was far too weak (n=30 NTC guides) to produce that
        # shift on its own. Comparing x_eff_g/x_true (median-of-lognormal) against
        # x_ntc (arithmetic mean) therefore bakes a systematic, roughly-constant
        # log2FC offset into EVERY guide (not just NTC) -- comparisons BETWEEN
        # guides are unaffected (they share the same offset), but the absolute
        # "0 = no change from NTC" calibration is off. x_ntc_matched sidesteps
        # this entirely by comparing x_true against x_true (same model, same
        # median-of-lognormal scale, restricted to NTC cells) instead of against
        # a differently-defined quantity from a structurally different model.
        # This also means x_ntc_matched works identically whether or not
        # independent_mu_sigma was used -- x_eff_g/x_true are always computed
        # per guide/cell regardless (see fit_cis's guides_plate), unlike a
        # per-target mu_target, which independent_mu_sigma=False doesn't produce.
        #
        # NOTE: this same mismatch does NOT apply to save_trans_summary()'s
        # y_ntc -- the trans (Hill) model has no analogous extra latent layer:
        # mu_y (the Hill dose-response output) feeds directly into the NB mean
        # (mu_final = mu_y * alpha_y * sum_factor, see
        # bayesDREAM.fitting.distributions.sample_negbinom_trans), exactly like
        # fit_ntc's mu_ntc. y_ntc and trans-fitted quantities are already the
        # same (arithmetic-mean) kind of quantity, so no y_ntc_matched is needed.
        _x_ntc_matched = None
        ntc_cell_mask = (self.model.meta['target'].values == 'ntc')
        if ntc_cell_mask.any():
            _x_true_full = self.model.x_true
            if isinstance(_x_true_full, torch.Tensor):
                _x_true_full = _x_true_full.cpu().numpy()
            _x_ntc_matched = float(np.median(np.asarray(_x_true_full)[ntc_cell_mask]))
        else:
            print("[WARNING] save_cis_summary: no cells with target=='ntc' found -- "
                  "x_ntc_matched (and log2fc_* columns) will be omitted.")

        if _x_ntc is None and _x_ntc_matched is None:
            print("[WARNING] save_cis_summary: neither x_ntc nor x_ntc_matched could be "
                  "resolved -- log2fc_* columns will be omitted.")

        def _log2fc_ref(arr, ref):
            """log2(arr) - log2(ref), or None if either side is unavailable."""
            if arr is None or ref is None:
                return None
            return np.log2(np.maximum(np.asarray(arr, dtype=float), 1e-10)) - np.log2(max(ref, 1e-10))

        def _log2fc(arr):
            """log2(arr) - log2(x_ntc_matched) -- the CELL-level reference. Only
            correct for cell-level quantities (cell_df's own x_true_median);
            guide-level quantities (guide_df's x_true_median/x_eff_g_median) need
            their own guide-level reference instead -- see _guide_level_ntc_ref()
            and each guide_df branch below for why: pooling x_true at the cell
            level weights the reference toward whichever NTC guide has more
            cells, which is a different (and, empirically, ~0.03 log2 units off)
            quantity from the unweighted median across NTC guides' own
            x_eff_g_median/x_true_median values that log2fc_x_eff_g/log2fc_x_true
            in guide_df are actually computed relative to.
            """
            return _log2fc_ref(arr, _x_ntc_matched)

        def _guide_level_ntc_ref(values, ntc_row_mask):
            """Median of `values` restricted to NTC rows (guide_used/guide rows
            where target is NTC) -- the correct, aggregation-matched log2FC
            reference for a GUIDE-level quantity (x_true_median/x_eff_g_median
            in guide_df), as opposed to _x_ntc_matched (a CELL-level median of
            model.x_true, appropriate only for cell_df's cell-level
            x_true_median). See _log2fc()'s docstring for why these differ.
            """
            if values is None or ntc_row_mask is None or not np.any(ntc_row_mask):
                return None
            ref = float(np.median(np.asarray(values, dtype=float)[ntc_row_mask]))
            return ref if np.isfinite(ref) and ref > 0 else None

        os.makedirs(output_dir, exist_ok=True)

        # ── Guide-level summary ───────────────────────────────────────────────
        if is_high_moi:
            # In high MOI mode, guide-level parameters are x_eff_g and sigma_eff [G]
            cis_ps = self.model.posterior_samples_cis

            x_eff_g_samples = cis_ps['x_eff_g']  # [n_samples, G]
            if isinstance(x_eff_g_samples, torch.Tensor):
                x_eff_g_samples = x_eff_g_samples.cpu().numpy()

            sigma_eff_samples = cis_ps['sigma_eff']  # [n_samples, G]
            if isinstance(sigma_eff_samples, torch.Tensor):
                sigma_eff_samples = sigma_eff_samples.cpu().numpy()

            guides = self.model.guide_meta['guide'].tolist()
            G = len(guides)

            # Cells per guide from guide_assignment (N x G binary matrix)
            guide_assignment = self.model.guide_assignment  # numpy [N, G]
            n_cells_per_guide = guide_assignment.sum(axis=0).astype(int)  # [G]

            # Median raw counts for cells carrying each guide
            raw_counts_median = []
            for gi in range(G):
                cell_mask = guide_assignment[:, gi].astype(bool)
                if cell_mask.any():
                    raw_counts_median.append(float(np.median(cis_counts[cell_mask])))
                else:
                    raw_counts_median.append(float('nan'))

            # Targets: comma-separated list from guide_targets_dict
            gtd = getattr(self.model, 'guide_targets_dict', {})
            targets_col = [
                ','.join(gtd.get(g, ['unknown']))
                for g in guides
            ]

            # Guide-level NTC mask, for _guide_level_ntc_ref() below -- same
            # NTC-variant set used elsewhere for high-MOI NTC identification
            # (see fit_cis's _ntc_guide_mask / adjust_ntc_sum_factor).
            _ntc_variants = {'ntc', 'NTC', 'non-targeting', 'non-targeting-control', 'Non-Targeting'}
            if 'target' in self.model.guide_meta.columns:
                is_ntc_guide = self.model.guide_meta['target'].isin(_ntc_variants).values
            else:
                is_ntc_guide = np.array([
                    any(t in _ntc_variants for t in gtd.get(g, [])) for g in guides
                ])

            # x_eff_g/sigma_eff are already guide-level (no cross-cell aggregation
            # needed), so in lean mode the precomputed sibling keys give an exact
            # (not approximated) CI — unlike the single-guide x_true case below.
            _x_eff_ci = _lean_ci('x_eff_g') if is_lean_cis else None
            if _x_eff_ci is not None:
                x_eff_g_lower, x_eff_g_upper = _x_eff_ci
            else:
                x_eff_g_lower = np.quantile(x_eff_g_samples, 0.025, axis=0)
                x_eff_g_upper = np.quantile(x_eff_g_samples, 0.975, axis=0)

            x_eff_g_median = np.median(x_eff_g_samples, axis=0)

            guide_df = pd.DataFrame({
                'guide': guides,
                'targets': targets_col,
                'n_cells': n_cells_per_guide,
                'x_eff_g_median': x_eff_g_median,
                'x_eff_g_lower': x_eff_g_lower,
                'x_eff_g_upper': x_eff_g_upper,
                'sigma_eff_median': np.median(sigma_eff_samples, axis=0),
                'raw_counts_median': raw_counts_median,
            })
            if _x_ntc is not None:
                guide_df['x_ntc'] = _x_ntc
            if _x_ntc_matched is not None:
                guide_df['x_ntc_matched'] = _x_ntc_matched
            # Guide-level reference (median x_eff_g_median among NTC guides) --
            # NOT _x_ntc_matched (cell-level): pooling at the cell level would
            # weight the reference toward whichever NTC guide has more cells,
            # a different quantity from the unweighted median across NTC
            # guides' own x_eff_g_median values that log2fc_x_eff_g is actually
            # computed relative to (see _guide_level_ntc_ref()'s docstring).
            x_eff_g_ntc_ref = _guide_level_ntc_ref(x_eff_g_median, is_ntc_guide)
            if x_eff_g_ntc_ref is not None:
                guide_df['x_eff_g_ntc_matched'] = x_eff_g_ntc_ref
                guide_df['log2fc_x_eff_g_median'] = _log2fc_ref(x_eff_g_median, x_eff_g_ntc_ref)
                guide_df['log2fc_x_eff_g_lower'] = _log2fc_ref(x_eff_g_lower, x_eff_g_ntc_ref)
                guide_df['log2fc_x_eff_g_upper'] = _log2fc_ref(x_eff_g_upper, x_eff_g_ntc_ref)

            guide_file = os.path.join(output_dir, 'cis_guide_summary.csv')
            guide_df.to_csv(guide_file, index=False)
            print(f"[SAVE] Cis guide summary saved to {guide_file}")
            print(f"       {G} guides (high MOI)")

        else:
            # Get guide-level metadata, keyed by 'guide_used' (guide + guide_covariates
            # -- e.g. CRISPRi/CRISPRa arm) rather than the bare 'guide' identifier.
            # guide_code (and therefore the model's own per-guide x_eff_g/sigma_eff
            # latents) is 1:1 with guide_used, NOT with 'guide' alone: the same guide
            # sequence can be reused across arms/covariates, so grouping by 'guide'
            # would silently average CRISPRi and CRISPRa cells/effects together.
            # guide_covariates/guide_covariates_ntc are the meta column(s) guide_used
            # was built from (e.g. the CRISPRi/CRISPRa arm column) -- surface them as
            # their own columns too. NTC rows are split only by guide_covariates_ntc and
            # non-NTC rows only by guide_covariates (never combined), so 'first' is exact
            # for a row's own covariate columns; a column belonging only to the *other*
            # list could in principle vary within a guide_used group -- 'first' then just
            # reports one representative value.
            guide_covariate_cols = [
                c for c in dict.fromkeys(
                    list(getattr(self.model, 'guide_covariates', []) or [])
                    + list(getattr(self.model, 'guide_covariates_ntc', []) or [])
                )
                if c in self.model.meta.columns
            ]

            guide_meta = self.model.meta.groupby('guide_used').agg({
                'guide': 'first',
                'target': 'first',
                'guide_code': 'first',
                'cell': 'count',
                **{c: 'first' for c in guide_covariate_cols},
            }).rename(columns={'cell': 'n_cells'})

            guides = guide_meta.index.tolist()  # each entry is a guide_used value
            guide_codes = guide_meta['guide_code'].values  # 1:1 with `guides`

            # x_eff_g/sigma_eff are guide_code-indexed model latents, sampled over
            # guides_plate in _model_x() regardless of MOI mode, so Predictive()
            # already returns them here -- they were just never read out in this
            # (single-guide) branch before.
            x_eff_g_samples = cis_ps_all.get('x_eff_g')
            sigma_eff_samples = cis_ps_all.get('sigma_eff')
            if isinstance(x_eff_g_samples, torch.Tensor):
                x_eff_g_samples = x_eff_g_samples.cpu().numpy()
            if isinstance(sigma_eff_samples, torch.Tensor):
                sigma_eff_samples = sigma_eff_samples.cpu().numpy()

            _x_eff_g_ci = _lean_ci('x_eff_g') if is_lean_cis else None

            if x_eff_g_samples is not None:
                x_eff_g_median = np.median(x_eff_g_samples[:, guide_codes], axis=0)
                if _x_eff_g_ci is not None:
                    code_lower, code_upper = _x_eff_g_ci
                    x_eff_g_lower = code_lower[guide_codes]
                    x_eff_g_upper = code_upper[guide_codes]
                else:
                    x_eff_g_lower = np.quantile(x_eff_g_samples[:, guide_codes], 0.025, axis=0)
                    x_eff_g_upper = np.quantile(x_eff_g_samples[:, guide_codes], 0.975, axis=0)
            else:
                x_eff_g_median = x_eff_g_lower = x_eff_g_upper = None

            sigma_eff_median = np.median(sigma_eff_samples[:, guide_codes], axis=0) if sigma_eff_samples is not None else None

            # Aggregate x_true from cell-level to guide_used-level (MEDIAN over cells
            # per guide_used, not mean -- see below for why).
            # Use positional indices (iloc) because meta.index may be cell-name strings
            guide_to_cell_indices = {
                g: np.where(self.model.meta['guide_used'].values == g)[0].tolist()
                for g in guides
            }

            # Build [n_samples, n_guides] by taking the MEDIAN across a guide_used's
            # cells, per posterior draw -- NOT the mean. x_true|guide is log-normally
            # distributed around x_eff_g (log2(x_true) ~ Normal(log2(x_eff_g),
            # sigma_eff)), so the arithmetic MEAN across a guide's cells is inflated
            # relative to x_eff_g by the same Jensen's-gap factor documented for
            # x_ntc vs x_true elsewhere in this file (2**(0.5*ln(2)*sigma_eff**2)) --
            # confirmed empirically (2026-09-21, IKZF1/Panten): log2fc_x_true_median
            # sat systematically ABOVE log2fc_x_eff_g_median by a near-constant
            # amount across the whole guide range when this used .mean(axis=1). The
            # per-draw cross-cell MEDIAN is a consistent estimator of that draw's
            # true x_eff_g (no Jensen's gap), making x_true_median directly
            # comparable to x_eff_g_median for the same guide.
            n_samples = x_true_cell_samples.shape[0]
            n_guides = len(guides)
            x_true_guide_samples = np.zeros((n_samples, n_guides))
            for gi, g in enumerate(guides):
                cell_idx = guide_to_cell_indices[g]
                x_true_guide_samples[:, gi] = np.median(x_true_cell_samples[:, cell_idx], axis=1)

            # Point estimate = median across posterior draws of the per-draw cross-cell
            # median, matching the median-as-point-estimate convention used everywhere
            # else in the pipeline (self.model.x_true itself is posterior_samples_x['x_true']
            # .median(dim=0), alpha_x_prefit/alpha_y_prefit likewise). Under lean loading,
            # x_true_cell_samples holds each cell's posterior MEDIAN as a single "sample"
            # (see bayesDREAM.io.load._reduce_posterior_samples), so the median here is
            # trivially that same value (only one sample along axis 0).
            x_true_median = np.median(x_true_guide_samples, axis=0)
            _x_true_cell_ci = _lean_ci('x_true') if is_lean_cis else None
            if _x_true_cell_ci is not None:
                # Quantile does NOT commute with cell-aggregation: the true
                # guide-level CI needs the per-draw cross-cell median, which
                # lean mode discarded. Approximate with the MEDIAN of the per-cell
                # lower/upper bounds within each guide instead (matching the
                # median-not-mean cross-cell aggregation above). This is not
                # exact (ignores cross-cell posterior correlation), but is a
                # standard interval-aggregation approximation.
                cell_lower, cell_upper = _x_true_cell_ci
                x_true_lower = np.array([np.median(cell_lower[guide_to_cell_indices[g]]) for g in guides])
                x_true_upper = np.array([np.median(cell_upper[guide_to_cell_indices[g]]) for g in guides])
                print("[SAVE] cis_guide_summary: x_true CI is lean-mode approximated "
                      "(median of per-cell 2.5%/97.5% bounds within each guide, not the "
                      "true joint per-draw guide-level quantile). Reload with lean=False "
                      "for an exact CI.")
            else:
                x_true_lower = np.quantile(x_true_guide_samples, 0.025, axis=0)
                x_true_upper = np.quantile(x_true_guide_samples, 0.975, axis=0)

            # Compute median raw counts per guide_used
            guide_to_cells = self.model.meta.groupby('guide_used')['cell'].apply(list).to_dict()
            raw_counts_median = []
            for guide in guides:
                guide_cells = guide_to_cells.get(guide, [])
                guide_cell_indices = [i for i, cell in enumerate(self.model.meta['cell']) if cell in guide_cells]
                if len(guide_cell_indices) > 0:
                    raw_counts_median.append(np.median(cis_counts[guide_cell_indices]))
                else:
                    raw_counts_median.append(np.nan)

            guide_df = pd.DataFrame({
                'guide_used': guides,
                'guide': guide_meta['guide'].values,
                'target': guide_meta['target'].values,
                'n_cells': guide_meta['n_cells'].values,
                'x_true_median': x_true_median,
                'x_true_lower': x_true_lower,
                'x_true_upper': x_true_upper,
                'raw_counts_median': raw_counts_median
            })
            for c in guide_covariate_cols:
                guide_df[c] = guide_meta[c].values
            if x_eff_g_median is not None:
                guide_df['x_eff_g_median'] = x_eff_g_median
                guide_df['x_eff_g_lower'] = x_eff_g_lower
                guide_df['x_eff_g_upper'] = x_eff_g_upper
            if sigma_eff_median is not None:
                guide_df['sigma_eff_median'] = sigma_eff_median
            if _x_ntc is not None:
                guide_df['x_ntc'] = _x_ntc
            if _x_ntc_matched is not None:
                guide_df['x_ntc_matched'] = _x_ntc_matched

            # Guide-level NTC mask (guide_used rows, not cells) for the
            # guide-level references below.
            ntc_row_mask = (guide_meta['target'].values == 'ntc')

            # x_true_median's own guide-level reference: median of x_true_median
            # among NTC guide_used rows -- NOT _x_ntc_matched (cell-level): the
            # cell-level median weights the reference toward whichever NTC guide
            # has more cells, a different quantity from this unweighted,
            # per-guide_used median (see _guide_level_ntc_ref()'s docstring).
            x_true_ntc_ref = _guide_level_ntc_ref(x_true_median, ntc_row_mask)
            if x_true_ntc_ref is not None:
                guide_df['x_true_ntc_matched'] = x_true_ntc_ref
                guide_df['log2fc_x_true_median'] = _log2fc_ref(x_true_median, x_true_ntc_ref)
                guide_df['log2fc_x_true_lower'] = _log2fc_ref(x_true_lower, x_true_ntc_ref)
                guide_df['log2fc_x_true_upper'] = _log2fc_ref(x_true_upper, x_true_ntc_ref)

            if x_eff_g_median is not None:
                x_eff_g_ntc_ref = _guide_level_ntc_ref(x_eff_g_median, ntc_row_mask)
                if x_eff_g_ntc_ref is not None:
                    guide_df['x_eff_g_ntc_matched'] = x_eff_g_ntc_ref
                    guide_df['log2fc_x_eff_g_median'] = _log2fc_ref(x_eff_g_median, x_eff_g_ntc_ref)
                    guide_df['log2fc_x_eff_g_lower'] = _log2fc_ref(x_eff_g_lower, x_eff_g_ntc_ref)
                    guide_df['log2fc_x_eff_g_upper'] = _log2fc_ref(x_eff_g_upper, x_eff_g_ntc_ref)

            guide_file = os.path.join(output_dir, 'cis_guide_summary.csv')
            guide_df.to_csv(guide_file, index=False)
            print(f"[SAVE] Cis guide summary saved to {guide_file}")
            print(f"       {len(guides)} guides")

        # ── Cell-level summary ────────────────────────────────────────────────
        if include_cell_level:
            cell_data = {
                'cell': self.model.meta['cell'].values,
                'target': self.model.meta['target'].values,
            }

            # In single-guide mode, include per-cell guide assignment. guide_used
            # is the arm-aware identity (see cis_guide_summary's guide_used vs
            # guide) -- included here too so cell-level rows can be joined back
            # to the right guide_df row.
            if not is_high_moi:
                cell_data['guide'] = self.model.meta['guide'].values
                cell_data['guide_used'] = self.model.meta['guide_used'].values
                for c in guide_covariate_cols:
                    if c not in cell_data:
                        cell_data[c] = self.model.meta[c].values

            # Add technical_group_code if available
            if 'technical_group_code' in self.model.meta.columns:
                cell_data['technical_group_code'] = self.model.meta['technical_group_code'].values

            # Use cell-level x_true directly from posterior samples, median across
            # draws -- this is exactly self.model.x_true itself (see fit_cis:
            # posterior_samples_x['x_true'].median(dim=0)), so this column is the
            # model's own canonical per-cell point estimate, not a separate stat.
            # Cell-level CI is exact even under lean loading (no cross-cell
            # aggregation involved), via the precomputed sibling keys.
            cell_data['x_true_median'] = np.median(x_true_cell_samples, axis=0)
            _x_true_cell_ci2 = _lean_ci('x_true') if is_lean_cis else None
            if _x_true_cell_ci2 is not None:
                cell_data['x_true_lower'], cell_data['x_true_upper'] = _x_true_cell_ci2
            else:
                cell_data['x_true_lower'] = np.quantile(x_true_cell_samples, 0.025, axis=0)
                cell_data['x_true_upper'] = np.quantile(x_true_cell_samples, 0.975, axis=0)
            cell_data['raw_counts'] = cis_counts
            if _x_ntc is not None:
                cell_data['x_ntc'] = _x_ntc
            if _x_ntc_matched is not None:
                cell_data['x_ntc_matched'] = _x_ntc_matched
                cell_data['log2fc_x_true_median'] = _log2fc(cell_data['x_true_median'])
                cell_data['log2fc_x_true_lower'] = _log2fc(cell_data['x_true_lower'])
                cell_data['log2fc_x_true_upper'] = _log2fc(cell_data['x_true_upper'])

            cell_df = pd.DataFrame(cell_data)

            cell_file = os.path.join(output_dir, 'cis_cell_summary.csv')
            cell_df.to_csv(cell_file, index=False)
            print(f"[SAVE] Cis cell summary saved to {cell_file}")
            print(f"       {len(cell_df)} cells")

            return guide_df, cell_df

        return guide_df

    # ========================================================================
    # Trans Fit Summary
    # ========================================================================

    def _subset_posterior_features(self, posterior: dict, n: int, orig_n: int) -> dict:
        """
        Return a copy of posterior with each array sliced to the first n features.

        Feature dimension is identified as any axis with size == orig_n.
        Arrays with no feature dimension (e.g. scalar or sample-only) are kept as-is.
        """
        subset = {}
        for k, v in posterior.items():
            if isinstance(v, torch.Tensor):
                v = v.cpu().numpy()
            if not isinstance(v, np.ndarray):
                subset[k] = v
                continue
            # Find axes whose size == orig_n (the feature dimension)
            feat_axes = [ax for ax, sz in enumerate(v.shape) if sz == orig_n]
            if not feat_axes:
                subset[k] = v  # no feature dim — keep whole array (e.g. scalar params)
            else:
                # Slice the first matching axis
                ax = feat_axes[0]
                idx = [slice(None)] * v.ndim
                idx[ax] = slice(None, n)
                subset[k] = v[tuple(idx)]
        return subset

    def save_trans_summary(
        self,
        output_dir: Optional[str] = None,
        modality_name: Optional[str] = None,
        compute_inflection: bool = True,
        compute_derivative_roots: bool = True,
        compute_log2fc_params: bool = True,
        compute_lfc_ci: bool = True,
        x_ntc: Optional[float] = None,
        y_ntc=None,
        verbose: bool = True,
        max_features: Optional[int] = None,
        fdr_threshold: float = 0.05,
    ):
        """
        Save trans fit parameters as feature-wise CSV.

        Creates: trans_feature_summary_{modality}.csv

        Columns (depend on function_type and distribution):
        - feature: Feature name
        - modality: Modality name
        - distribution: Distribution type
        - function_type: Function type (additive_hill, single_hill)
        - x_obs_min, x_obs_max: Observed x range (min/max of guide-level x_true)

        For negbinom distributions:
        - observed_log2fc: log2(y_max / y_min) over observed x range from fitted function
        - full_log2fc_median/lower/upper: log2(y_max / y_min) over theoretical x range (0 to ∞)

        For binomial distributions (e.g., splicing_sj):
        - observed_delta_p: y_max - y_min over observed x range (probability difference)
        - full_delta_p_median/lower/upper: y_max - y_min over theoretical x range

        For normal/studentt distributions (values on (-inf, inf); differences, never log2FC):
        - observed_delta, full_delta_median/lower/upper: y_max - y_min, as for binomial

        FDR columns (all function types; fdr_alpha, fdr_beta, is_dependent, fit_type
        and which_active are all NaN for fits run with fit_trans(regularise=False),
        which have no alpha/beta gates to test):
        - fdr_alpha: Bayesian q-value for component A (positive Hill, or the single Hill
                     component in single_hill).  The minimum expected FDR among all called
                     sets that include this feature's component A.  Analogous to a
                     Benjamini-Hochberg adjusted p-value: calling all features with
                     fdr_alpha <= q controls the expected false discovery rate at q.
                     For additive_hill, computed over the *pooled* family of 2*n_features
                     tests (alpha + beta), which accounts for the increased multiple-testing
                     burden relative to single_hill.
        - fdr_beta:  Bayesian q-value for component B (negative Hill).  NaN for
                     single_hill.  Computed in the same pooled family as
                     fdr_alpha for additive_hill.
        - is_dependent: True if the gene has a genuine (non-degenerate) dose-response:
                     (fdr_alpha < fdr_threshold AND n_a's 95% CI excludes 0) OR
                     (fdr_beta < fdr_threshold AND n_b's 95% CI excludes 0).
                     Guards against the case where a component is FDR-significant purely
                     because alpha/beta absorbed a constant offset while n_a/n_b ≈ 0
                     (flat Hill, unidentified K) — see FIT_TRANS_DESIGN_DECISIONS.md §12.
        - fit_type:  Per-feature functional form actually supported by the data, using
                     the same per-component (fdr < fdr_threshold) AND (n's 95% CI
                     excludes 0) criterion as is_dependent:
                     - 'additive_hill': both component A and component B are active
                     - 'single_hill':   exactly one of component A / component B is active
                     - 'not_dependent': neither component is active
        - which_active: Which component(s) are active, using the same criterion as
                     fit_type: 'a', 'b', 'both', or NaN if neither is active.
                     Mainly informative when fit_type == 'single_hill',
                     to distinguish which of the two Hill components (A vs B) is the
                     one supported by the data.

        For additive_hill (all parameters needed to recreate: y = A + alpha*Vmax_a*Hill(x;K_a,n_a) + beta*Vmax_b*Hill(x;K_b,n_b)):
        - A_median, A_lower, A_upper: Baseline (intercept)
        - Vmax_a_median, Vmax_a_lower, Vmax_a_upper: Component A magnitude
        - K_a_median, K_a_lower, K_a_upper: Component A half-max (EC50)
        - EC50_a_median, EC50_a_lower, EC50_a_upper: Same as K_a (alias)
        - n_a_median, n_a_lower, n_a_upper: Component A Hill coefficient (cooperativity)
        - alpha_median, alpha_lower, alpha_upper: Component A weight
        - Vmax_b_median, Vmax_b_lower, Vmax_b_upper: Component B magnitude
        - K_b_median, K_b_lower, K_b_upper: Component B half-max (EC50)
        - EC50_b_median, EC50_b_lower, EC50_b_upper: Same as K_b (alias)
        - n_b_median, n_b_lower, n_b_upper: Component B Hill coefficient (cooperativity)
        - beta_median, beta_lower, beta_upper: Component B weight
        - pi_y_median, pi_y_lower, pi_y_upper: Sparsity weight (optional)
        - inflection_a_median, inflection_a_lower, inflection_a_upper: Component A inflection x
        - inflection_b_median, inflection_b_lower, inflection_b_upper: Component B inflection x
        - classification: Function shape classification based on dependency masks:
          - 'single_positive': Only one Hill component active, with positive n (increasing)
          - 'single_negative': Only one Hill component active, with negative n (decreasing)
          - 'additive_positive': Both components active, both with positive n
          - 'additive_negative': Both components active, both with negative n
          - 'non_monotonic_min': Both active, opposite signs, concave up at x=x_ntc (local min)
          - 'non_monotonic_max': Both active, opposite signs, concave down at x=x_ntc (local max)
          - 'flat': No active components
        - first_deriv_roots_median: Roots of first derivative (x values where dy/dx=0)
        - second_deriv_roots_median: Roots of second derivative (x values where d²y/dx²=0, inflections)
        - third_deriv_roots_median: Roots of third derivative (x values where d³y/dx³=0)
        - n_first_deriv_roots: Number of first derivative roots (0 for monotonic)
        - n_second_deriv_roots: Number of second derivative roots (inflection points)
        - n_third_deriv_roots: Number of third derivative roots

        If compute_log2fc_params=True (log2FC relative to NTC):
        - x_ntc: NTC mean for cis gene (same for all trans genes)
        - y_ntc: NTC mean for each trans gene
        - log2fc_at_u0: log2FC value at u=0 (x = x_ntc), i.e., g(0) = log2(y(x_ntc)) - log2(y_ntc)
        - EC50_a_log2fc, EC50_b_log2fc: EC50 in log2FC x-space (log2(K) - log2(x_ntc))
        - inflection_a_log2fc_median, inflection_b_log2fc_median: Inflection points in log2FC x-space

        For negbinom (log2FC y-space):
        - dg_du_at_u0, dg_du_at_u0_lower, dg_du_at_u0_upper: First derivative of log2FC at u=0 with 95% CI
        - d2g_du2_at_u0, d2g_du2_at_u0_lower, d2g_du2_at_u0_upper: Second derivative at u=0 with 95% CI
        - d3g_du3_at_u0, d3g_du3_at_u0_lower, d3g_du3_at_u0_upper: Third derivative at u=0 with 95% CI
        - first_deriv_roots_log2fc_median: Roots of dg/du=0 in u-space (g = log2(y) - log2(y_ntc))
        - second_deriv_roots_log2fc_median: Roots of d²g/du²=0
        - third_deriv_roots_log2fc_median: Roots of d³g/du³=0
        - A_log2fc: Baseline in log2FC y-space (log2(A) - log2(y_ntc))

        For binomial distributions (delta_p y-space):
        - delta_p_at_u0: Probability difference at u=0, i.e., p(x_ntc) - p_ntc
        - dp_du_at_u0, dp_du_at_u0_lower, dp_du_at_u0_upper: First derivative of delta_p at u=0 with 95% CI
        - d2p_du2_at_u0, d2p_du2_at_u0_lower, d2p_du2_at_u0_upper: Second derivative at u=0 with 95% CI
        - d3p_du3_at_u0, d3p_du3_at_u0_lower, d3p_du3_at_u0_upper: Third derivative at u=0 with 95% CI
        - first_deriv_roots_delta_p_median: Roots of dp/du=0 in u-space
        - second_deriv_roots_delta_p_median: Roots of d²p/du²=0
        - third_deriv_roots_delta_p_median: Roots of d³p/du³=0

        For normal/studentt (difference y-space; log2fc_at_u0 is NOT written):
        - delta_at_u0, A_delta, dy_du_at_u0 / d2y_du2_at_u0 / d3y_du3_at_u0 (+ _lower/_upper),
          first/second/third_deriv_roots_delta_median: same as the binomial columns with
          'delta_p' -> 'delta' and 'p' -> 'y'.
        - A_delta_p: Baseline in delta_p space (A - y_ntc)

        For single_hill:
        - B_median, B_lower, B_upper: Hill magnitude
        - K_median, K_lower, K_upper: Hill coefficient
        - xc_median, xc_lower, xc_upper: Half-max point (EC50 or IC50)
        - inflection_median, inflection_lower, inflection_upper: Inflection x
        - full_log2fc_median, full_log2fc_lower, full_log2fc_upper: Full dynamic range

        Overdispersion and technical group effects (for simulation):
        - phi_y_median, phi_y_lower, phi_y_upper: NB overdispersion (phi_y = 1/o_y^2) from fit_trans
        - o_y_median, o_y_lower, o_y_upper: Posterior o_y (sqrt overdispersion) from fit_trans
        - o_y_ntc_median: Median o_y from fit_ntc (posterior_samples_ntc)
        - group_{g}_alpha_y_median: Technical group effect for group g (median, from fit_ntc)

        To add the fitted y effect at a given x log2FC (e.g. -1, -4, -inf), call
        add_y_at_x_log2fc() on the saved summary afterwards.

        Parameters
        ----------
        output_dir : str, optional
            Output directory (default: model.output_dir/model.label)
        modality_name : str, optional
            Modality to export (default: primary modality)
        compute_inflection : bool
            Whether to compute inflection points for Hill functions (default: True)
        compute_derivative_roots : bool
            Whether to compute roots of first and second derivatives (default: True).
            Roots are found empirically over the observed x_range.
        compute_log2fc_params : bool
            If True (default), compute parameters in log2FC space relative to NTC:
            - x-axis: log2(x) - log2(x_ntc_matched) (see x_ntc_matched note below)
            - y-axis: log2(y) - log2(y_ntc) where y_ntc is trans gene NTC mean
            Requires posterior_samples_ntc to be available, or x_ntc/y_ntc to be
            provided manually.

            x_ntc vs. x_ntc_matched (IMPORTANT, mirrors save_cis_summary()'s own
            note): the x-axis being log2FC'd here is self.model.x_true (the cis
            gene's fitted dose per cell), which fit_cis() defines as the MEDIAN of
            an extra log-normal layer on top of x_eff_g (log2(x_true) ~
            Normal(log2(x_eff_g), sigma_eff)). x_ntc (from fit_ntc()'s mu_ntc) is
            instead the direct MEAN parameter of a single-layer NegBinomial, with
            no such per-cell layer. Comparing x_true (median-type) against x_ntc
            (mean-type) biases every x-axis log2FC -- and therefore every
            log2fc-space parameter (K_a_log2fc, EC50_*_log2fc, log2fc-space root
            transforms, ...) -- by a roughly constant offset
            (~0.5*ln(2)*sigma_eff**2 in log2 units; confirmed empirically,
            2026-09-21, IKZF1/Panten, via bayesDREAM.io.summary.ModelSummarizer.
            save_cis_summary()'s independent_mu_sigma diagnosis). This method
            therefore computes x_ntc_matched (median of self.model.x_true
            restricted to NTC cells -- same scale as x_true) internally and uses
            THAT as the actual x-axis reference, falling back to x_ntc only if
            x_ntc_matched can't be resolved (e.g. no NTC cells present). Both are
            reported as their own columns ('x_ntc', 'x_ntc_matched') for
            transparency. y_ntc has NO analogous mismatch and needs no such
            fallback: the Hill dose-response output feeds directly into the NB
            mean (see bayesDREAM.fitting.distributions.sample_negbinom_trans),
            exactly like fit_ntc's mu_ntc -- both are the same (arithmetic-mean)
            kind of quantity.
        x_ntc : float, optional
            Manually provided NTC mean for the cis gene (reported for reference;
            used for the x-axis log2FC computation only as a fallback when
            x_ntc_matched can't be resolved -- see note above).
            If None (default), computed from posterior_samples_ntc of the cis modality.
            Useful when fit_technical was not run (e.g., single-group subsets).
        y_ntc : array-like, optional
            Manually provided NTC means for each trans feature (y-axis reference points).
            Shape: (n_features,). If None (default), computed from posterior_samples_ntc
            of the trans modality.
        compute_lfc_ci : bool
            If True (default), compute 95% credible intervals for observed_log2fc and
            full_log2fc by iterating over all posterior samples. This is the main
            bottleneck for large feature sets (~1.5h for 20k features × 1000 samples).
            Set to False to skip the CI loops and use the posterior mean for lower/upper
            bounds instead. EC50_log2fc, inflection_log2fc, and all parameter CIs are
            unaffected — they remain fast vectorised computations.
        fdr_threshold : float
            Threshold on fdr_alpha/fdr_beta used to compute the `is_dependent` column
            (default: 0.05). Does not affect the `classification` column, which uses
            its own internal default independently.
        """
        if output_dir is None:
            output_dir = os.path.join(self.model.output_dir, self.model.label)

        if modality_name is None:
            modality_name = self.model.primary_modality

        # Get modality
        modality = self.model.get_modality(modality_name)

        # Check if trans fit has been run for this modality
        # Primary modality: use model-level posterior (model.posterior_samples_trans)
        # Non-primary modality: use modality-level posterior
        if modality_name == self.model.primary_modality:
            if not hasattr(self.model, 'posterior_samples_trans') or self.model.posterior_samples_trans is None:
                raise ValueError(f"Trans fit not found for primary modality '{modality_name}'. Run fit_trans() first.")
            posterior = self.model.posterior_samples_trans
        else:
            if not hasattr(modality, 'posterior_samples_trans') or modality.posterior_samples_trans is None:
                raise ValueError(f"Trans fit not found for modality '{modality_name}'. Run fit_trans(modality_name='{modality_name}') first.")
            posterior = modality.posterior_samples_trans

        # Get feature names - prefer modality.feature_ids (what users see and use)
        feature_meta = modality.feature_meta

        # Extract per-feature actual category count for multinomial masking.
        # Used to identify phantom (padded) category slots so they are excluded
        # from FDR computation and the correct A_K (residual baseline) is selected.
        n_cats_per_feature = None
        if modality.distribution == 'multinomial' and feature_meta is not None and len(feature_meta) > 0:
            if 'n_categories' in feature_meta.columns:
                n_cats_per_feature = feature_meta['n_categories'].values.astype(int)
        # modality.feature_ids is populated by Modality.__init__ for every
        # construction path (explicit, DataFrame index/columns, or resolved
        # from feature_meta via resolve_feature_ids()) and deduped there —
        # this is the single source of truth, no need to re-derive it here.
        if modality.feature_ids is not None:
            feature_names = modality.feature_ids
        else:
            # No feature_ids or feature_meta at all
            feature_names = list(range(modality.counts.shape[0]))

        # feature_names must be unique: it becomes the 'feature' column, which
        # downstream code (plot_xy_data's dep_lookup/fdr_lookup, groupby, the
        # feature_meta merge below, user analysis) treats as a per-row key.
        # A silently non-unique key causes either lossy dict-based lookups or,
        # worse, an unrestricted many-to-many merge that multiplies rows.
        _fn_series = pd.Series(feature_names, dtype=str)
        if not _fn_series.is_unique:
            _dupes = _fn_series[_fn_series.duplicated()].unique().tolist()
            raise ValueError(
                f"Resolved feature names for modality '{modality_name}' are not unique "
                f"({len(_dupes)} duplicated value(s), e.g. {_dupes[:5]}). "
                "This usually means feature_meta lacks a proper per-feature identifier "
                "column (e.g. 'feature_id') and fell back to a many-to-one column "
                "like 'gene'. Set modality.feature_ids explicitly or add a unique "
                "'feature_id' column to feature_meta."
            )

        n_features = len(feature_names)

        # Optionally limit to first N features (useful for testing / debugging speed)
        if max_features is not None and max_features < n_features:
            _orig_n = n_features
            feature_names = feature_names[:max_features]
            n_features = max_features
            if n_cats_per_feature is not None:
                n_cats_per_feature = n_cats_per_feature[:max_features]
            posterior = self._subset_posterior_features(posterior, max_features, _orig_n)
            if verbose:
                print(f"[save_trans_summary] max_features={max_features}: "
                      f"using first {max_features} of {_orig_n} features")

        # Determine function type from posterior keys
        keys = set(posterior.keys())
        if {'Vmax_a','K_a','n_a','Vmax_b','K_b','n_b'} <= keys:
            # Could be additive or nested; decide by presence of an indicator you store,
            # OR fall back to model setting if available.
            function_type = getattr(self.model, 'function_type', 'additive_hill')
        elif {'Vmax_a','K_a','n_a'} <= keys:
            function_type = 'single_hill'
        else:
            raise ValueError(
                f"Cannot determine function_type from posterior_samples_trans keys. "
                f"Found: {list(posterior.keys())}"
            )

        # Initialize DataFrame with basic info
        data = {
            'feature': feature_names,
            'modality': modality_name,
            'distribution': modality.distribution,
            'function_type': function_type
        }

        # Get x_range from model (guide-level x_true values)
        # This defines the "observed" x range as min to max of x_eff_g (guide-level x_true).
        # If the modality covers fewer cells than the model, use only the modality's cells
        # so x_obs_min/x_obs_max reflect the x values actually used during fitting.
        x_range = None
        x_obs_min = None
        x_obs_max = None
        if hasattr(self.model, 'x_true') and self.model.x_true is not None:
            x_true = self.model.x_true
            if isinstance(x_true, torch.Tensor):
                x_true = x_true.cpu().numpy()
            if x_true.ndim > 1:
                # Median, not mean, over posterior samples -- matches fit_cis()'s own
                # point-estimate convention (posterior_samples_x['x_true'].median(dim=0)).
                # Legacy-format fallback only: self.model.x_true is normally already the
                # reduced 1D point estimate by this point.
                x_true = np.median(x_true, axis=0)
            # Subset to modality cells when the modality covers fewer cells than the model
            if modality.cell_names is not None:
                all_model_cells = self.model.meta['cell'].tolist()
                _cidx_map = {c: i for i, c in enumerate(all_model_cells)}
                _cidx = [_cidx_map[c] for c in modality.cell_names if c in _cidx_map]
                x_true = x_true[_cidx]
            # Store observed x range (min to max of guide-level x_true)
            x_obs_min = max(x_true.min(), 1e-6)
            x_obs_max = x_true.max()
            x_range, x_obs_min, x_obs_max = self._build_x_range_from_x_true(x_true, n_grid=6000, eps=1e-6)
            data['x_obs_min'] = x_obs_min
            data['x_obs_max'] = x_obs_max


        # Get x_ntc and y_ntc for log2FC parameter computation.
        # Always look these up and add to data if found — they are useful metadata
        # regardless of whether compute_log2fc_params is True.
        _x_ntc = float(x_ntc) if x_ntc is not None else None
        _y_ntc = np.asarray(y_ntc) if y_ntc is not None else None

        # x_ntc: from cis modality's technical fit (mu_ntc averaged over samples/groups)
        if _x_ntc is None:
            try:
                cis_mod = self.model.get_modality('cis')
                if hasattr(cis_mod, 'posterior_samples_ntc') and cis_mod.posterior_samples_ntc is not None:
                    if 'mu_ntc' in cis_mod.posterior_samples_ntc:
                        mu_ntc_cis = cis_mod.posterior_samples_ntc['mu_ntc']
                        if isinstance(mu_ntc_cis, torch.Tensor):
                            mu_ntc_cis = mu_ntc_cis.cpu().numpy()
                        _x_ntc = float(mu_ntc_cis.mean())
            except Exception:
                pass

        # x_ntc_matched: the actual x-axis log2FC reference used below (NOT _x_ntc).
        # See save_cis_summary()'s docstring for the full derivation -- in short,
        # x_ntc (above) is fit_ntc()'s mu_ntc, the direct mean parameter of a
        # single-layer NegBinomial (an arithmetic mean), while the x-values being
        # log2FC'd here (self.model.x_true, the cis gene's fitted dose per cell)
        # are the MEDIAN of an extra log-normal layer fit_cis() adds on top of
        # x_eff_g. Comparing x_true against x_ntc mixes a median-type and a
        # mean-type quantity, biasing every x-axis log2FC (and therefore every
        # log2fc-space parameter below: K_a_log2fc, EC50_*_log2fc, root
        # transforms, ...) by a roughly constant offset
        # (~0.5*ln(2)*sigma_eff**2 in log2 units; confirmed empirically,
        # 2026-09-21, IKZF1/Panten). x_ntc_matched -- the median of the model's
        # own x_true restricted to NTC cells -- is on the same scale as x_true
        # and sidesteps this. It is NOT overridden by a manually-passed x_ntc
        # (that stays as the reported 'x_ntc' column and only feeds this
        # computation as a last-resort fallback, when x_ntc_matched can't be
        # resolved at all -- e.g. no NTC cells present).
        _x_ntc_matched = None
        try:
            ntc_cell_mask = (self.model.meta['target'].values == 'ntc')
            if ntc_cell_mask.any():
                _x_true_full = self.model.x_true
                if isinstance(_x_true_full, torch.Tensor):
                    _x_true_full = _x_true_full.cpu().numpy()
                _x_ntc_matched = float(np.median(np.asarray(_x_true_full)[ntc_cell_mask]))
        except Exception:
            pass
        _x_ntc_for_log2fc = _x_ntc_matched if _x_ntc_matched is not None else _x_ntc

        # y_ntc: from trans modality's technical fit (mu_ntc averaged over posterior samples → [T])
        if _y_ntc is None:
            if hasattr(modality, 'posterior_samples_ntc') and modality.posterior_samples_ntc is not None:
                if 'mu_ntc' in modality.posterior_samples_ntc:
                    mu_ntc_trans = modality.posterior_samples_ntc['mu_ntc']
                    if isinstance(mu_ntc_trans, torch.Tensor):
                        mu_ntc_trans = mu_ntc_trans.cpu().numpy()
                    while mu_ntc_trans.ndim > 2:
                        mu_ntc_trans = mu_ntc_trans.mean(axis=0)
                    _y_ntc = mu_ntc_trans.mean(axis=0)

        # Subset y_ntc to match max_features if applied
        if max_features is not None and _y_ntc is not None:
            _y_ntc_arr = np.asarray(_y_ntc)
            if _y_ntc_arr.ndim >= 1 and _y_ntc_arr.shape[0] > max_features:
                _y_ntc = _y_ntc_arr[:max_features]

        # Guard: y_ntc must match n_features.  A common cause of mismatch is that
        # posterior_samples_ntc['mu_ntc'] was not subsetted when the modality was
        # subsetted to fewer features (e.g. a random 100-gene subset).  When the
        # modality has feature_ids we try to align by name; otherwise we fall back
        # to discarding y_ntc so the rest of the summary still completes.
        if _y_ntc is not None and np.asarray(_y_ntc).shape[0] != n_features:
            _y_ntc_arr = np.asarray(_y_ntc)
            aligned = False
            # Try name-based alignment
            ntc_feat_names = None
            if (hasattr(modality, 'posterior_samples_ntc')
                    and isinstance(modality.posterior_samples_ntc, dict)):
                ntc_feat_names = modality.posterior_samples_ntc.get(
                    'feature_ids', modality.posterior_samples_ntc.get('feature_names'))
            cur_feat_names = getattr(modality, 'feature_ids', None)
            if ntc_feat_names is not None and cur_feat_names is not None:
                ntc_idx_map = {n: i for i, n in enumerate(ntc_feat_names)}
                subset_idx = [ntc_idx_map.get(n, -1) for n in cur_feat_names]
                if all(si >= 0 for si in subset_idx):
                    _y_ntc = _y_ntc_arr[subset_idx]
                    aligned = True
            if not aligned:
                print(
                    f"[WARNING] y_ntc length ({_y_ntc_arr.shape[0]}) does not match "
                    f"n_features ({n_features}) and cannot be aligned by feature name. "
                    f"y_ntc will be ignored for log2FC computation. "
                    f"To fix: subset posterior_samples_ntc['mu_ntc'] to match the current "
                    f"modality features, or pass y_ntc manually to save_trans_summary()."
                )
                _y_ntc = None

        # Always add x_ntc / x_ntc_matched / y_ntc to data if available (useful
        # metadata even without log2fc params). x_ntc_for_log2fc (below) -- not
        # x_ntc -- is what actually feeds the log2FC computations.
        if _x_ntc is not None:
            data['x_ntc'] = _x_ntc
        if _x_ntc_matched is not None:
            data['x_ntc_matched'] = _x_ntc_matched
        if _y_ntc is not None:
            data['y_ntc'] = _y_ntc

        if compute_log2fc_params:
            if _x_ntc_for_log2fc is None:
                print("[WARNING] Cannot compute log2FC params: neither x_ntc_matched nor x_ntc "
                      "available. Provide x_ntc manually to save_trans_summary().")
                compute_log2fc_params = False
            if _y_ntc is None:
                print("[WARNING] Cannot compute log2FC params: y_ntc not available from trans modality. "
                      "Provide y_ntc manually to save_trans_summary().")
                compute_log2fc_params = False

        # Add function-specific parameters
        _S = next((v.shape[0] for v in posterior.values()
                   if isinstance(v, (np.ndarray, torch.Tensor)) and v.ndim >= 2), '?')
        if verbose:
            print(f"\n[save_trans_summary] function_type={function_type}  "
                  f"n_features={n_features}  posterior_samples={_S}")
            print(f"  compute_derivative_roots={compute_derivative_roots}  "
                  f"compute_log2fc_params={compute_log2fc_params}  "
                  f"compute_inflection={compute_inflection}")
            print(f"  x_ntc_for_log2fc={'set' if _x_ntc_for_log2fc is not None else 'None'} "
                  f"(matched={_x_ntc_matched is not None})  "
                  f"y_ntc={'set' if _y_ntc is not None else 'None'}")
        _t0 = time.time()

        if function_type == 'additive_hill':
            data = self._add_additive_hill_params(
                data, posterior, n_features,
                compute_inflection,
                compute_derivative_roots, x_range,
                compute_log2fc_params, _x_ntc_for_log2fc, _y_ntc,
                x_obs_min, x_obs_max,
                n_cats_per_feature=n_cats_per_feature,
                compute_lfc_ci=compute_lfc_ci,
                verbose=verbose,
            )
        elif function_type == 'single_hill':
            data = self._add_single_hill_params(
                data, posterior, n_features,
                compute_inflection=compute_inflection,
                compute_derivative_roots=compute_derivative_roots,
                x_range=x_range,
                x_obs_min=x_obs_min,
                x_obs_max=x_obs_max,
                compute_log2fc_params=compute_log2fc_params,
                compute_lfc_ci=compute_lfc_ci,
                x_ntc=_x_ntc_for_log2fc,
                y_ntc=_y_ntc,
                verbose=verbose,
                n_cats_per_feature=n_cats_per_feature,
            )
        if verbose:
            print(f"  _add_{function_type}_params: {time.time() - _t0:.1f}s")

        # Compute Bayesian q-values (FDR columns) for Hill components.
        # Skipped for fit_trans(regularise=False): alpha/beta are fixed at 1, so the
        # gate-based FDR (and everything derived from it) is undefined.
        _t0 = time.time()
        _trans_priors = getattr(modality, 'trans_prior_params', None) or {}
        fdr_applicable = _trans_priors.get('regularise', True)
        if fdr_applicable:
            fdr_cols = self._compute_bayesian_fdr(posterior, function_type, n_features,
                                                  n_cats_per_feature=n_cats_per_feature,
                                                  distribution=modality.distribution)
        else:
            fdr_cols = {'fdr_alpha': np.full(n_features, np.nan),
                        'fdr_beta': np.full(n_features, np.nan)}
        data.update(fdr_cols)
        if verbose:
            print(f"  _compute_bayesian_fdr:      {time.time() - _t0:.1f}s")

        # is_dependent: FDR-significant AND the corresponding Hill exponent's CI
        # excludes 0, guarding against alpha/beta being "significant" purely from a
        # constant offset while n_a/n_b ≈ 0 (flat Hill, unidentified K).
        if not fdr_applicable:
            data['is_dependent'] = np.full(n_features, np.nan)
        else:
            fdr_alpha_arr = np.asarray(data['fdr_alpha'], dtype=float)
            fdr_beta_arr = np.asarray(data['fdr_beta'], dtype=float)
            n_a_lower_arr = np.asarray(data.get('n_a_lower', np.full(n_features, np.nan)), dtype=float)
            n_a_upper_arr = np.asarray(data.get('n_a_upper', np.full(n_features, np.nan)), dtype=float)
            n_b_lower_arr = np.asarray(data.get('n_b_lower', np.full(n_features, np.nan)), dtype=float)
            n_b_upper_arr = np.asarray(data.get('n_b_upper', np.full(n_features, np.nan)), dtype=float)

            n_a_excludes_zero = ~((n_a_lower_arr <= 0) & (0 <= n_a_upper_arr))
            n_b_excludes_zero = ~((n_b_lower_arr <= 0) & (0 <= n_b_upper_arr))

            if modality.distribution == 'multinomial' and 'fdr_alpha_cat0' in data:
                # Multinomial: n_a_lower/n_a_upper above are quantiles of n averaged over
                # categories (opposite-direction effects cancel, phantoms dilute it), so
                # apply the same rule per category instead. A component is active if the
                # feature-level q passes AND some real category k has its own q below
                # the threshold with an n_k CI that excludes 0. For K = 2 this is the
                # scalar rule.
                def _any_cat_active(comp, n_name):
                    hit = np.zeros(n_features, dtype=bool)
                    k = 0
                    while f'fdr_{comp}_cat{k}' in data:
                        q_k = np.asarray(data[f'fdr_{comp}_cat{k}'], dtype=float)
                        lo = np.asarray(data.get(f'{n_name}_cat{k}_lower',
                                                 np.full(n_features, np.nan)), dtype=float)
                        hi = np.asarray(data.get(f'{n_name}_cat{k}_upper',
                                                 np.full(n_features, np.nan)), dtype=float)
                        hit |= (q_k < fdr_threshold) & ~((lo <= 0) & (0 <= hi))
                        k += 1
                    return hit
                active_a = (fdr_alpha_arr < fdr_threshold) & _any_cat_active('alpha', 'n_a')
                active_b = (fdr_beta_arr < fdr_threshold) & _any_cat_active('beta', 'n_b')
            else:
                active_a = (fdr_alpha_arr < fdr_threshold) & n_a_excludes_zero
                active_b = (fdr_beta_arr < fdr_threshold) & n_b_excludes_zero
            data['is_dependent'] = active_a | active_b

        # fit_type: per-feature functional form actually supported by the data, based
        # on the same (fdr < threshold) AND (n CI excludes 0) criterion used for
        # is_dependent, applied per-component:
        #   - 'additive_hill': both component A and component B are active
        #   - 'single_hill':   exactly one of component A / component B is active
        #   - 'not_dependent': neither component is active
        # NaN for regularise=False.
        if not fdr_applicable:
            data['fit_type'] = np.full(n_features, np.nan, dtype=object)
            data['which_active'] = np.full(n_features, np.nan, dtype=object)
        else:
            fit_type = np.full(n_features, 'not_dependent', dtype=object)
            fit_type[active_a & active_b] = 'additive_hill'
            fit_type[active_a ^ active_b] = 'single_hill'
            data['fit_type'] = fit_type

            # which_active: which component(s) drove fit_type — 'a', 'b', 'both', or
            # NaN when neither is active. Kept separate from fit_type so fit_type
            # stays a plain equality-filterable field.
            which_active = np.full(n_features, np.nan, dtype=object)
            which_active[active_a & ~active_b] = 'a'
            which_active[active_b & ~active_a] = 'b'
            which_active[active_a & active_b] = 'both'
            data['which_active'] = which_active

            if verbose:
                n_add = int(np.sum(fit_type == 'additive_hill'))
                n_single = int(np.sum(fit_type == 'single_hill'))
                n_flat = int(np.sum(fit_type == 'not_dependent'))
                n_single_a = int(np.sum(which_active == 'a'))
                n_single_b = int(np.sum(which_active == 'b'))
                print(f"  fit_type: additive_hill={n_add}  single_hill={n_single}  "
                      f"not_dependent={n_flat}  (fdr_threshold={fdr_threshold})")
                print(f"  which_active (of single_hill): a={n_single_a}  b={n_single_b}")

        # Add phi_y (overdispersion) from posterior o_y: phi_y = 1 / o_y^2
        # Also add o_y directly.
        if 'o_y' in posterior:
            o_y = posterior['o_y']
            if isinstance(o_y, torch.Tensor):
                o_y = o_y.cpu().numpy()
            # Handle [n_samples, n_features] or [n_samples, 1, n_features]
            if o_y.ndim == 3 and o_y.shape[1] == 1:
                o_y = o_y.squeeze(1)
            phi_y = 1.0 / (o_y ** 2)
            if phi_y.ndim >= 2:
                data['phi_y_median'] = np.median(phi_y, axis=0)
                data['phi_y_lower'] = np.quantile(phi_y, 0.025, axis=0)
                data['phi_y_upper'] = np.quantile(phi_y, 0.975, axis=0)
                data['o_y_median'] = np.median(o_y, axis=0)
                data['o_y_lower'] = np.quantile(o_y, 0.025, axis=0)
                data['o_y_upper'] = np.quantile(o_y, 0.975, axis=0)
            else:
                data['phi_y_median'] = phi_y
                data['phi_y_lower'] = phi_y
                data['phi_y_upper'] = phi_y
                data['o_y_median'] = o_y
                data['o_y_lower'] = o_y
                data['o_y_upper'] = o_y

        # Add fit_ntc o_y (median across posterior samples, per feature)
        ps_ntc = getattr(modality, 'posterior_samples_ntc', None) or {}
        ntc_oy = ps_ntc.get('o_y')
        if ntc_oy is not None:
            if isinstance(ntc_oy, torch.Tensor):
                ntc_oy = ntc_oy.cpu().numpy()
            if ntc_oy.ndim == 3 and ntc_oy.shape[1] == 1:
                ntc_oy = ntc_oy.squeeze(1)
            if ntc_oy.ndim >= 2:
                data['o_y_ntc_median'] = np.median(ntc_oy, axis=0)[:n_features]
            else:
                data['o_y_ntc_median'] = ntc_oy[:n_features]

        # Add alpha_y (technical group effects) from modality.alpha_y_prefit
        if hasattr(modality, 'alpha_y_prefit') and modality.alpha_y_prefit is not None:
            # Get alpha_y (prefer distribution-specific versions)
            if hasattr(modality, 'alpha_y_prefit_mult') and modality.alpha_y_prefit_mult is not None:
                alpha_y_tech = modality.alpha_y_prefit_mult
            elif hasattr(modality, 'alpha_y_prefit_add') and modality.alpha_y_prefit_add is not None:
                alpha_y_tech = modality.alpha_y_prefit_add
            else:
                alpha_y_tech = modality.alpha_y_prefit
            if isinstance(alpha_y_tech, torch.Tensor):
                alpha_y_tech = alpha_y_tech.cpu().numpy()
            alpha_y_tech = np.asarray(alpha_y_tech)
            if modality.distribution == 'multinomial':
                # [C, T, K] point estimate (or legacy [S, C, T, K] posterior): one column
                # per (group, category), as in the NTC summary. Never a median over groups.
                if alpha_y_tech.ndim == 4:
                    alpha_y_tech = np.median(alpha_y_tech, axis=0)
                if alpha_y_tech.ndim == 3:
                    for g in range(alpha_y_tech.shape[0]):
                        for k in range(alpha_y_tech.shape[2]):
                            data[f'group_{g}_alpha_y_cat{k}_median'] = alpha_y_tech[g, :n_features, k]
                alpha_y_median = None
            # Shape: [n_samples, n_groups, n_features] (legacy posterior) or [n_groups, n_features] (point)
            elif alpha_y_tech.ndim == 3:
                alpha_y_median = np.median(alpha_y_tech, axis=0)  # [n_groups, n_features]
            elif alpha_y_tech.ndim == 2:
                alpha_y_median = alpha_y_tech  # already [n_groups, n_features] point estimate
            else:
                alpha_y_median = None
            if alpha_y_median is not None and alpha_y_median.ndim == 2:
                n_groups = alpha_y_median.shape[0]
                for g in range(n_groups):
                    data[f'group_{g}_alpha_y_median'] = alpha_y_median[g, :n_features]

        df = pd.DataFrame(data)
        df['feature'] = df['feature'].astype(str)

        # Attach feature_meta columns from modality.
        #
        # This is a positional attach, not a key-based merge: feature_ids (and
        # therefore every row of `data`/`df`) was built directly from feature_meta's
        # own rows/index above, in the same order, and optionally truncated to the
        # first `max_features` rows. So feature_meta's rows are guaranteed row-aligned
        # with df's rows by construction — merging on a guessed key column (e.g.
        # 'gene') is both unnecessary and dangerous: 'gene' is many-to-one (many SJs
        # share a gene), and merge(..., how='left') with no validate= silently turns
        # that into an unrestricted many-to-many join, multiplying rows in the output.
        if modality.feature_meta is not None and len(modality.feature_meta) > 0:
            # resolve_feature_ids() (utils.py) always stamps the resolved
            # feature_id onto BOTH feature_meta['feature_id'] (a column) and
            # feature_meta.index (named 'feature_id') -- so a plain
            # reset_index() here would try to insert a second 'feature_id'
            # column and raise ValueError: cannot insert feature_id, already
            # exists. The two are guaranteed identical by construction (see
            # resolve_feature_ids' docstring), so when the index's name
            # already matches an existing column, drop the (redundant) index
            # instead of trying to turn it into a column. The plain unnamed
            # 'index' rename below still handles every other index shape.
            index_name = modality.feature_meta.index.name
            if index_name is not None and index_name in modality.feature_meta.columns:
                feature_meta_df = modality.feature_meta.reset_index(drop=True)
            else:
                feature_meta_df = modality.feature_meta.reset_index()
                if 'index' in feature_meta_df.columns:
                    feature_meta_df = feature_meta_df.rename(columns={'index': 'feature_meta_idx'})
            feature_meta_df = feature_meta_df.iloc[:n_features]

            if len(feature_meta_df) != len(df):
                raise ValueError(
                    f"feature_meta row count ({len(feature_meta_df)}) does not match "
                    f"trans summary row count ({len(df)}) for modality '{modality_name}' "
                    "after truncation — feature_meta is not row-aligned with the fitted "
                    "features, so its columns cannot be safely attached."
                )

            for col in feature_meta_df.columns:
                if col not in df.columns:
                    df[col] = feature_meta_df[col].values

        # Save
        os.makedirs(output_dir, exist_ok=True)
        output_file = os.path.join(output_dir, f'trans_feature_summary_{modality_name}.csv')
        df.to_csv(output_file, index=False)

        print(f"[SAVE] Trans summary saved to {output_file}")
        print(f"       {n_features} features, function_type={function_type}")

        return df

    def _cis_x_ref_draws(self, n_draws: int, verbose: bool = False):
        """
        Per-draw NTC x reference from the fit_cis posterior: for each of n_draws
        trans draws, the median x_true over NTC cells in one fit_cis draw (draws
        resampled with a fixed seed when the counts differ). Returns [n_draws] or
        None when no full cis posterior over model.meta's cells is available.
        """
        ps = getattr(self.model, 'posterior_samples_cis', None)
        if ps is None or is_lean_posterior(ps):
            return None
        if 'x_true' in ps:
            draws = ps['x_true']
            log2_scale = False
        elif 'log_x_true' in ps:
            draws = ps['log_x_true']
            log2_scale = True
        else:
            return None
        draws = draws.detach().cpu().double().numpy() if isinstance(draws, torch.Tensor) \
            else np.asarray(draws, dtype=float)
        if draws.ndim < 2:
            return None
        draws = draws.reshape(draws.shape[0], -1)
        if log2_scale:
            draws = 2.0 ** draws
        ntc_mask = (self.model.meta['target'].values == 'ntc')
        if draws.shape[1] != len(ntc_mask) or not ntc_mask.any():
            if verbose:
                print(f"  [y_at_x_log2fc] cis draws cover {draws.shape[1]} cells, model.meta "
                      f"has {len(ntc_mask)} ({int(ntc_mask.sum())} NTC); using x_ntc_matched")
            return None
        x_ref_cis = np.median(draws[:, ntc_mask], axis=1)  # [S_cis]
        S_cis = x_ref_cis.shape[0]
        if S_cis == n_draws:
            return x_ref_cis
        rng = np.random.default_rng(0)
        return x_ref_cis[rng.choice(S_cis, size=n_draws, replace=S_cis < n_draws)]

    @staticmethod
    def _x_log2fc_tag(v: float) -> str:
        """Column tag for an x log2FC value: -1 -> 'xm1', 0.5 -> 'xp0p5', -inf -> 'xminf'."""
        sign = 'm' if v < 0 else 'p'
        mag = 'inf' if np.isinf(v) else f"{abs(float(v)):g}".replace('.', 'p')
        return f"x{sign}{mag}"

    @staticmethod
    def _hill_frac(x, logK, n):
        """
        x^n / (K^n + x^n) elementwise (torch, broadcasting), with the exact limits at x = 0
        and x = inf: 0 / 1 for n > 0, 1 / 0 for n < 0, 1/2 for n = 0. Finite x > 0 goes
        through Hill_based_positive_logK, i.e. the same expression _model_y uses.
        """
        from ..utils import Hill_based_positive_logK
        x, logK, n = torch.broadcast_tensors(x, logK, n)
        regular = (x > 0) & torch.isfinite(x)
        x_safe = torch.where(regular, x, torch.ones_like(x))
        frac = Hill_based_positive_logK(x_safe, Vmax=1.0, A=0.0, logK=logK, n=n)
        half = torch.full_like(n, 0.5)
        at_0 = torch.where(n > 0, torch.zeros_like(n), torch.where(n < 0, torch.ones_like(n), half))
        at_inf = torch.where(n > 0, torch.ones_like(n), torch.where(n < 0, torch.zeros_like(n), half))
        return torch.where(regular, frac, torch.where(x <= 0, at_0, at_inf))

    def add_y_at_x_log2fc(
        self,
        x_log2fc,
        modality_name: Optional[str] = None,
        summary: Optional[pd.DataFrame] = None,
        output_dir: Optional[str] = None,
        save: bool = True,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """
        Append the fitted y effect at given x log2FC value(s) to a trans summary.

        For each value v, the fitted curve is evaluated at the NTC reference x_ref and at
        x_ref * 2**v, and the difference is reported:
            negbinom:         log2 y(x_ref * 2**v) - log2 y(x_ref)
            normal/studentt:  y(x_ref * 2**v) - y(x_ref)
            binomial:         p(x_ref * 2**v) - p(x_ref)
        The reference is the curve's own value at x_ref, not fit_ntc's y_ntc, so a flat
        curve gives exactly 0. v may be -inf (x -> 0) or +inf (x -> inf); both use the Hill
        function's exact limits.

        Computed per trans posterior draw (median and 95% interval over draws). When the
        full fit_cis posterior is loaded (load_cis_fit(lean=False)), x_ref is drawn too:
        for each trans draw, the median x_true over NTC cells in one fit_cis draw, so the
        interval includes the uncertainty of the NTC x level. Otherwise x_ref is the
        summary's x_ntc_matched.

        Only dependent features are evaluated (summary's is_dependent), and within them
        only the active components (which_active); inactive components are dropped in every
        draw. Not-dependent features are set to 0 without evaluation. For fits without
        gating (regularise=False, is_dependent all NaN) every feature and component is
        evaluated.

        Can be called repeatedly (e.g. once for -1, then for [-4, -inf]); columns for a
        value already present are overwritten.

        Parameters
        ----------
        x_log2fc : float or list of float
            x log2FC value(s), relative to x_ref. -1 = halving the cis gene.
        modality_name : str, optional
            Trans modality (default: primary modality).
        summary : pd.DataFrame, optional
            Trans summary from save_trans_summary(). If None, it is read from
            <output_dir>/trans_feature_summary_<modality>.csv.
        output_dir : str, optional
            Directory of the summary CSV (default: model.output_dir/model.label).
        save : bool
            Write the updated summary back to <output_dir>/trans_feature_summary_<modality>.csv
            (default True).

        Adds, per value (tag 'xm1' for -1, 'xm0p5' for -0.5, 'xp1' for +1, 'xminf' for -inf):
        - y_log2fc_at_<tag>_median/_lower/_upper (negbinom), y_diff_at_<tag>_* (normal,
          studentt) or delta_p_at_<tag>_* (binomial)
        - x_log2fc_<tag>_extrapolated: x_ntc_matched * 2**v outside [x_obs_min, x_obs_max]
          (always True for +-inf)
        and y_at_x_log2fc_x_ref_source: 'cis_draws' or 'x_ntc_matched'.

        Returns
        -------
        pd.DataFrame
            The summary with the new columns.
        """
        if modality_name is None:
            modality_name = self.model.primary_modality
        modality = self.model.get_modality(modality_name)
        distribution = modality.distribution
        if distribution == 'multinomial':
            raise ValueError("add_y_at_x_log2fc does not support multinomial modalities.")
        if output_dir is None:
            output_dir = os.path.join(self.model.output_dir, self.model.label)
        path = os.path.join(output_dir, f'trans_feature_summary_{modality_name}.csv')
        if summary is None:
            if not os.path.exists(path):
                raise FileNotFoundError(f"{path} not found; run save_trans_summary() first "
                                        "or pass summary=.")
            summary = pd.read_csv(path, low_memory=False)
        df = summary.copy()

        if modality_name == self.model.primary_modality:
            posterior = self.model.posterior_samples_trans
        else:
            posterior = getattr(modality, 'posterior_samples_trans', None)
        if posterior is None:
            raise ValueError(f"No trans posterior for modality '{modality_name}'; run or load "
                             "fit_trans first.")

        function_type = str(df['function_type'].iloc[0])
        if function_type not in ('single_hill', 'additive_hill', 'nested_hill'):
            raise ValueError(f"add_y_at_x_log2fc: unsupported function_type {function_type!r}")

        # Summary rows -> posterior feature columns, by feature id.
        feature_ids = [str(f) for f in (modality.feature_ids if modality.feature_ids is not None
                                        else range(modality.counts.shape[0]))]
        pos = {f: i for i, f in enumerate(feature_ids)}
        feats = df['feature'].astype(str)
        missing = [f for f in feats if f not in pos]
        if missing:
            raise ValueError(f"{len(missing)} summary feature(s) not in modality "
                             f"'{modality_name}', e.g. {missing[:5]}")
        col_idx = feats.map(pos).to_numpy()
        n_total = len(feature_ids)

        # Which rows / components to evaluate.
        def _as_bool(col):
            return df[col].astype(str).str.lower().eq('true').to_numpy()
        gated = 'is_dependent' in df.columns and df['is_dependent'].notna().any()
        if gated:
            evaluate = _as_bool('is_dependent')
            which = df['which_active'].astype(str) if 'which_active' in df.columns \
                else pd.Series('a', index=df.index)
            act_a = which.isin(['a', 'both']).to_numpy()
            act_b = which.isin(['b', 'both']).to_numpy()
            if function_type == 'nested_hill':  # alpha gates the whole nested curve
                act_a = act_a | act_b
        else:
            evaluate = np.ones(len(df), dtype=bool)
            act_a = act_b = np.ones(len(df), dtype=bool)
        rows = np.flatnonzero(evaluate)
        cols = col_idx[rows]

        # x reference and observed range.
        if 'x_ntc_matched' in df.columns and df['x_ntc_matched'].notna().any():
            x_ntc_matched = float(df['x_ntc_matched'].dropna().iloc[0])
        else:
            ntc_mask = (self.model.meta['target'].values == 'ntc')
            if not ntc_mask.any() or getattr(self.model, 'x_true', None) is None:
                raise ValueError("No x_ntc_matched in the summary and no NTC cells / x_true "
                                 "to compute it from.")
            xt = self.model.x_true
            xt = xt.detach().cpu().numpy() if isinstance(xt, torch.Tensor) else np.asarray(xt)
            x_ntc_matched = float(np.median(xt[ntc_mask]))
        x_obs_min = float(df['x_obs_min'].iloc[0]) if 'x_obs_min' in df.columns else None
        x_obs_max = float(df['x_obs_max'].iloc[0]) if 'x_obs_max' in df.columns else None

        def _p(name, default=None):
            if name not in posterior:
                return default
            p = posterior[name]
            p = p.detach().cpu().double().numpy() if isinstance(p, torch.Tensor) \
                else np.asarray(p, dtype=float)
            if p.ndim == 3 and p.shape[1] == 1:
                p = p.squeeze(1)
            if p.ndim == 1:
                p = p[None, :]
            if p.ndim != 2:
                raise ValueError(f"add_y_at_x_log2fc: unexpected shape {p.shape} for '{name}'")
            if p.shape[1] == 1:
                p = np.broadcast_to(p, (p.shape[0], n_total))
            return torch.as_tensor(np.ascontiguousarray(p[:, cols]), dtype=torch.float64)

        def _logK(comp):
            lk = _p(f'log_K_{comp}')
            return lk if lk is not None else torch.log(_p(f'K_{comp}').clamp_min(1e-300))

        ones = torch.ones((1, len(rows)), dtype=torch.float64)
        A = _p('A', torch.zeros_like(ones))
        Vmax_a, n_a, logK_a = _p('Vmax_a'), _p('n_a'), _logK('a')
        alpha = _p('alpha', ones) * torch.as_tensor(act_a[rows], dtype=torch.float64)
        two_comp = function_type in ('additive_hill', 'nested_hill')
        if two_comp:
            Vmax_b, n_b, logK_b = _p('Vmax_b'), _p('n_b'), _logK('b')
            beta = _p('beta', ones)
            if function_type == 'additive_hill':
                beta = beta * torch.as_tensor(act_b[rows], dtype=torch.float64)

        S = max(t.shape[0] for t in [A, Vmax_a, n_a, logK_a, alpha])
        x_ref = self._cis_x_ref_draws(S, verbose=verbose) if S > 1 else None
        x_ref_source = 'cis_draws' if x_ref is not None else 'x_ntc_matched'
        if x_ref is None:
            x_ref = np.full(S, x_ntc_matched)
        x_ref = torch.as_tensor(x_ref, dtype=torch.float64)[:, None]  # [S, 1]

        def _curve(x):  # x: [S, 1] -> y: [S, n_rows]
            Ha = Vmax_a * self._hill_frac(x, logK_a, n_a)
            if function_type == 'single_hill':
                return A + alpha * Ha
            if function_type == 'additive_hill':
                return A + alpha * Ha + beta * Vmax_b * self._hill_frac(x, logK_b, n_b)
            return A + alpha * Vmax_b * self._hill_frac(Ha, logK_b, n_b)  # nested_hill

        if distribution == 'negbinom':
            prefix = 'y_log2fc_at'
            g = lambda y: torch.log2(y.clamp_min(torch.finfo(torch.float64).tiny))
        else:
            prefix = 'delta_p_at' if distribution == 'binomial' else 'y_diff_at'
            g = lambda y: y

        values = [float(v) for v in np.atleast_1d(np.asarray(x_log2fc, dtype=object))]
        g0 = g(_curve(x_ref)) if len(rows) else None
        for v in values:
            tag = self._x_log2fc_tag(v)
            med, lo, hi = (np.zeros(len(df)) for _ in range(3))
            if len(rows):
                x1 = torch.zeros_like(x_ref) if v == -np.inf else (
                    torch.full_like(x_ref, np.inf) if v == np.inf else x_ref * 2.0 ** v)
                eff = (g(_curve(x1)) - g0).numpy()
                med[rows] = np.median(eff, axis=0)
                lo[rows] = np.quantile(eff, 0.025, axis=0)
                hi[rows] = np.quantile(eff, 0.975, axis=0)
            df[f'{prefix}_{tag}_median'] = med
            df[f'{prefix}_{tag}_lower'] = lo
            df[f'{prefix}_{tag}_upper'] = hi
            if np.isinf(v):
                df[f'x_log2fc_{tag}_extrapolated'] = True
            elif x_obs_min is not None and x_obs_max is not None:
                x_t = x_ntc_matched * 2.0 ** v
                df[f'x_log2fc_{tag}_extrapolated'] = bool(x_t < x_obs_min or x_t > x_obs_max)
        df['y_at_x_log2fc_x_ref_source'] = x_ref_source

        if verbose:
            print(f"[add_y_at_x_log2fc] {modality_name}: x log2FC {values}; evaluated "
                  f"{len(rows)}/{len(df)} features ({'dependent only' if gated else 'ungated'}), "
                  f"{S} draws, x_ref from {x_ref_source}")
        if save:
            df.to_csv(path, index=False)
            if verbose:
                print(f"[SAVE] {path}")
        return df

    # ========================================================================
    # Helper Methods
    # ========================================================================

    def _compute_empirical_log2fc(self, modality):
        """Compute empirical log2FC from raw counts (perturbed vs NTC means)."""
        counts = modality.counts  # [n_features, n_cells]

        # Get NTC and perturbed masks
        ntc_mask = (self.model.meta['target'] == 'ntc').values
        pert_mask = (self.model.meta['target'] == self.model.cis_gene).values

        if ntc_mask.sum() == 0 or pert_mask.sum() == 0:
            # Return NaN if no NTC or perturbed cells
            return np.full(counts.shape[0], np.nan), np.full(counts.shape[0], np.nan)

        # Compute mean expression
        ntc_mean = counts[:, ntc_mask].mean(axis=1)
        pert_mean = counts[:, pert_mask].mean(axis=1)

        # Log2 fold change
        log2fc = np.log2((pert_mean + 1) / (ntc_mean + 1))

        # Compute standard error (approximate)
        ntc_std = counts[:, ntc_mask].std(axis=1)
        pert_std = counts[:, pert_mask].std(axis=1)

        n_ntc = ntc_mask.sum()
        n_pert = pert_mask.sum()

        # SE on log scale (delta method approximation)
        se_ntc = ntc_std / (np.sqrt(n_ntc) * (ntc_mean + 1))
        se_pert = pert_std / (np.sqrt(n_pert) * (pert_mean + 1))
        log2fc_se = np.sqrt(se_ntc**2 + se_pert**2) / np.log(2)

        return log2fc, log2fc_se

    def _compute_bayesian_fdr(
        self,
        posterior: dict,
        function_type: str,
        n_features: int,
        activity_epsilon: float = 0.01,
        n_cats_per_feature: Optional[np.ndarray] = None,
        distribution: str = 'negbinom',
    ) -> dict:
        """
        Compute per-component Bayesian q-values (FDR-equivalents) for Hill components.

        The Bayesian q-value for component i is the minimum expected false discovery rate
        (FDR) of any called set that includes component i:

            q_i = min_{k' >= rank(i)}  BayesFDR(top-k'),

        where features are ranked by local FDR ascending (most-significant first),

            lfdr_i = 1 - P(alpha_i * Vmax_a_i / A_i > epsilon)

        and BayesFDR(top-k) = mean of lfdr over the k most-significant features.

        Using the product alpha * Vmax_a / A (normalized effect size) instead of E[alpha]
        avoids the alpha–Vmax non-identifiability: the data constrains the product well
        even when the individual factors are poorly identified.  The ratio relative to A
        makes the threshold expression-scale invariant.

        The choice of epsilon (default 0.01) is essentially arbitrary because true
        negatives have alpha * Vmax_a / A ~ 1e-50 while true positives have values
        >= ~0.15; any epsilon in [1e-8, 0.1] gives identical calls.

        For additive_hill (two components per feature), alpha and beta components are
        treated as a *single pooled family* of 2*n_features tests.

        Parameters
        ----------
        posterior : dict
            Posterior samples dict from fit_trans (keys include 'alpha', 'beta', etc.).
        function_type : str
            'additive_hill' or 'single_hill'.
        n_features : int
            Number of trans features.
        activity_epsilon : float
            Threshold for the normalized effect size alpha * Vmax / A above which a
            component is considered active.  Insensitive to the exact value chosen;
            default 0.01 (1% of baseline).

        Returns
        -------
        dict with keys:
            fdr_alpha : ndarray (n_features,)
                Bayesian q-value for component A (positive Hill / only component).
                Interpret as: the minimum expected FDR at which this feature's positive
                component would be included in a called set.
            fdr_beta : ndarray (n_features,)
                Bayesian q-value for component B (negative Hill).
                NaN for single_hill.

        Notes
        -----
        The q-value formula uses the "running minimum from the right" trick to ensure
        monotonicity: q_i <= q_j whenever lfdr_i <= lfdr_j.  Concretely:

            cumfdr     = cumulative mean of sorted lfdr array
            qvals      = reverse running minimum of cumfdr
                       = minimum.accumulate(cumfdr[::-1])[::-1]
        """

        def _to_numpy(key: str):
            """Extract posterior samples for a parameter as numpy array."""
            if key not in posterior:
                return None
            param = posterior[key]
            if isinstance(param, torch.Tensor):
                param = param.cpu().numpy()
            # Squeeze cis-gene dim (axis 1 when size 1):
            # [S, 1, T]      → [S, T]       (standard non-multinomial alpha)
            # [S, 1, T, K-1] → [S, T, K-1]  (multinomial per-category alpha)
            if param.ndim >= 3 and param.shape[1] == 1:
                param = param.squeeze(1)
            return param

        def _posterior_mean(key: str) -> Optional[np.ndarray]:
            """Extract posterior mean for a parameter → shape (n_features,)."""
            param = _to_numpy(key)
            if param is None:
                return None
            if param.ndim == 0:
                return np.full(n_features, float(param))
            if param.ndim == 1:
                if param.shape[0] == n_features:
                    return param.copy()
                return np.full(n_features, float(param.mean()))
            # ≥ 2D: average over sample axis 0
            val = param.mean(axis=0)
            val = np.squeeze(val)
            if val.shape == () or val.shape == (1,):
                return np.full(n_features, float(val))
            return val

        def _p_active(alpha_key: str, vmax_key: str) -> np.ndarray:
            """
            Compute P(alpha * Vmax / A > epsilon) across posterior samples.

            Falls back to E[alpha] if full samples or A are unavailable.
            """
            alpha_s = _to_numpy(alpha_key)
            vmax_s  = _to_numpy(vmax_key)
            A_s     = _to_numpy('A')

            # Need 2D sample arrays for the product computation
            if (alpha_s is not None and alpha_s.ndim >= 2 and
                    vmax_s is not None and vmax_s.ndim >= 2 and
                    A_s    is not None and A_s.ndim    >= 2):
                ratio = alpha_s * vmax_s / _activity_scale(posterior, distribution, A_s)
                return (ratio > activity_epsilon).mean(axis=0)

            # Fallback: use posterior mean of alpha
            E_alpha = _posterior_mean(alpha_key)
            if E_alpha is None:
                return np.ones(n_features, dtype=float)
            return np.clip(E_alpha, 0.0, 1.0)

        def _qvalues(lfdr: np.ndarray) -> np.ndarray:
            """
            Convert a local-FDR array to Bayesian q-values.

            q_i = min_{k' >= rank(i)} cumulative_mean(lfdr_sorted[:k'])

            Implemented as a right-to-left running minimum of the cumulative mean,
            which ensures q-values are non-decreasing as local FDR increases.
            """
            n = len(lfdr)
            if n == 0:
                return np.array([], dtype=float)
            order = np.argsort(lfdr)
            lfdr_sorted = lfdr[order]
            cumfdr = np.cumsum(lfdr_sorted) / (np.arange(n, dtype=float) + 1.0)
            # Running minimum from right guarantees monotonicity
            qvals_sorted = np.minimum.accumulate(cumfdr[::-1])[::-1]
            qvals = np.empty(n, dtype=float)
            qvals[order] = qvals_sorted
            return qvals

        nan_col = np.full(n_features, np.nan)

        # Detect per-category (multinomial) alpha: shape [S, T, K-1] where K-1 > 1
        # (after _to_numpy, [S, 1, T] would have been squeezed to [S, T], so ndim==3
        # with shape[1] != 1 uniquely identifies the per-category multinomial case).
        # Checked before the single_hill branch: a single_hill multinomial fit has
        # alpha/Vmax_a of shape [S, T, K-1] but A of shape [S, T, K], so the generic
        # _p_active() cannot broadcast them; it goes through the per-category path below
        # (with no beta component).
        alpha_raw_fdr = _to_numpy('alpha')
        _is_multinomial_fdr = (
            alpha_raw_fdr is not None and alpha_raw_fdr.ndim == 3
            and alpha_raw_fdr.shape[1] != 1
        )

        if function_type == 'single_hill' and not _is_multinomial_fdr:
            p_active_a = _p_active('alpha', 'Vmax_a')
            qvals_a = _qvalues(1.0 - p_active_a)
            # Floor: a test with zero posterior evidence (p_active ≈ 0) can only reach
            # q < FDR_threshold by being "carried" by many other true positives in the
            # pooled cumulative mean.  The FDR of the call set is still controlled, but
            # the individual gene has no evidence at all.  Hard-floor q to 1 so these
            # genes can never be classified as active.
            qvals_a = np.where(p_active_a < 1e-9, 1.0, qvals_a)
            return {
                'fdr_alpha': qvals_a,
                'fdr_beta':  nan_col.copy(),
            }

        if function_type in ('single_hill', 'additive_hill', 'nested_hill'):
            # single_hill reaches this point only for multinomial (see above).
            if _is_multinomial_fdr:
                # Multinomial: K-1 explicit categories per component. Two families:
                #   - feature level (fdr_alpha / fdr_beta): lfdr = 1 - P(any real category
                #     active), taken jointly within each posterior sample. One test per
                #     feature and component, pooled over alpha + beta exactly like the
                #     standard path below, so for K = 2 it is the scalar rule. Calling a
                #     feature on the smallest per-category q would control false
                #     *category* calls, not false feature calls.
                #   - category level (fdr_alpha_cat{k} / fdr_beta_cat{k}): which
                #     categories respond; all real categories of all features pooled.
                # Bayesian q-values need no extra multiplicity correction for the larger
                # category family: added null tests rank after the real ones.
                # alpha/beta, Vmax_a/Vmax_b: [S, T, K-1]; A: [S, T, K] logits.
                vmax_a_raw_fdr = _to_numpy('Vmax_a')
                vmax_b_raw_fdr = _to_numpy('Vmax_b')
                beta_raw_fdr   = _to_numpy('beta')
                A_raw_fdr      = _to_numpy('A')
                # A holds LogisticNormal logits; the activity test needs the baseline
                # category probabilities the model uses, softmax(A) over real categories.
                A_prob_fdr = (_multinomial_A_probs(A_raw_fdr, n_cats_per_feature)
                              if A_raw_fdr is not None and A_raw_fdr.ndim == 3 else None)
                phantom_fdr = (_multinomial_phantom_mask(n_cats_per_feature, n_features,
                                                         A_raw_fdr.shape[2])
                               if A_raw_fdr is not None and A_raw_fdr.ndim == 3 else None)

                def _active_cats(coef_arr, vmax_arr):
                    """[S, T, K'] bool: coef_k * Vmax_k / softmax(A)_k > epsilon, phantom
                    categories False; None if the samples are missing."""
                    if coef_arr is None or vmax_arr is None or coef_arr.ndim < 3:
                        return None
                    Kc = coef_arr.shape[2]
                    if A_prob_fdr is not None:
                        ratio = coef_arr * vmax_arr / np.maximum(A_prob_fdr[:, :, :Kc], 1e-12)
                    else:
                        ratio = coef_arr * vmax_arr
                    act = ratio > activity_epsilon
                    if phantom_fdr is not None:
                        act &= ~phantom_fdr[None, :, :Kc]
                    return act

                act_a = _active_cats(alpha_raw_fdr, vmax_a_raw_fdr)
                act_b = _active_cats(beta_raw_fdr, vmax_b_raw_fdr)
                if act_a is None:
                    return {'fdr_alpha': nan_col.copy(), 'fdr_beta': nan_col.copy()}

                result = {}
                # Category level
                p_cats = [act_a[:, :, k].mean(axis=0) for k in range(act_a.shape[2])]
                n_cat_a = len(p_cats)
                if act_b is not None:
                    p_cats += [act_b[:, :, k].mean(axis=0) for k in range(act_b.shape[2])]
                p_cats_all = np.concatenate(p_cats)
                q_cats_all = _qvalues(1.0 - p_cats_all)
                # Floor: phantom (p_active = 0) and truly null (p_active ~ 0) -> q = 1
                q_cats_all = np.where(p_cats_all < 1e-9, 1.0, q_cats_all)
                for i in range(len(p_cats)):
                    q = q_cats_all[i * n_features:(i + 1) * n_features]
                    if i < n_cat_a:
                        result[f'fdr_alpha_cat{i}'] = q
                    else:
                        result[f'fdr_beta_cat{i - n_cat_a}'] = q

                # Feature level
                p_any_a = act_a.any(axis=2).mean(axis=0)
                if act_b is not None:
                    p_any_b = act_b.any(axis=2).mean(axis=0)
                    p_feat = np.concatenate([p_any_a, p_any_b])
                else:
                    p_feat = p_any_a
                q_feat = np.where(p_feat < 1e-9, 1.0, _qvalues(1.0 - p_feat))
                result['fdr_alpha'] = q_feat[:n_features]
                result['fdr_beta'] = (q_feat[n_features:] if act_b is not None
                                      else nan_col.copy())
                # Kth residual category: affected iff any explicit category is affected
                result['fdr_alpha_K'] = result['fdr_alpha']
                return result

            # Standard (non-multinomial) path: pool alpha + beta into one family
            p_active_a = _p_active('alpha', 'Vmax_a')
            p_active_b = _p_active('beta',  'Vmax_b')

            # Pool both components into a single family of 2*n_features tests.
            # The first n_features entries correspond to alpha (component A),
            # the next n_features to beta (component B).
            lfdr_all  = np.concatenate([1.0 - p_active_a, 1.0 - p_active_b])
            qvals_all = _qvalues(lfdr_all)
            # Floor: tests with p_active ≈ 0 get q = 1 (see single_hill comment above).
            p_active_all = np.concatenate([p_active_a, p_active_b])
            qvals_all = np.where(p_active_all < 1e-9, 1.0, qvals_all)
            return {
                'fdr_alpha': qvals_all[:n_features],
                'fdr_beta':  qvals_all[n_features:],
            }

        # Unknown function type — return NaN
        return {'fdr_alpha': nan_col.copy(), 'fdr_beta': nan_col.copy()}

    def _add_additive_hill_params(self, data, posterior, n_features, compute_inflection,
                                    compute_derivative_roots=True, x_range=None,
                                    compute_log2fc_params=False, x_ntc=None, y_ntc=None,
                                    x_obs_min=None, x_obs_max=None, fdr_threshold=0.05,
                                    n_cats_per_feature=None, compute_lfc_ci=True, verbose=False):
        """
        Add additive Hill parameters to data dict.

        Uses individual parameter architecture: Vmax_a, K_a (EC50), n_a, Vmax_b, K_b, n_b.

        For binomial/multinomial:
        - Vmax_a = Vmax_sum * alpha (effective magnitude for component A)
        - Vmax_b = Vmax_sum * beta (effective magnitude for component B)
        - Where Vmax_sum comes from Beta/Dirichlet prior
        - Model: y = A + Vmax_sum * (alpha * Hill_a + beta * Hill_b)

        For negbinom/normal/studentt:
        - Vmax_a and Vmax_b are independent magnitudes sampled from log-normal priors
        """
        # All additive Hill models use individual parameters (Vmax_a, K_a, n_a, etc.)
        if 'Vmax_a' not in posterior:
            raise ValueError(
                f"Cannot find additive Hill parameters in posterior. Expected 'Vmax_a', 'K_a', 'n_a', etc. "
                f"Found keys: {list(posterior.keys())}"
            )

        return self._add_additive_hill_params_individual(
            data, posterior, n_features, compute_inflection,
            compute_derivative_roots, x_range,
            compute_log2fc_params, x_ntc, y_ntc, x_obs_min, x_obs_max,
            fdr_threshold=fdr_threshold,
            n_cats_per_feature=n_cats_per_feature,
            compute_lfc_ci=compute_lfc_ci,
            verbose=verbose,
        )

    # Helper function to compute y(x) given parameters
    def _hill_value(self, x, Vmax, K, n, epsilon=1e-12):
        x_safe = max(float(x), epsilon)
        K_safe = max(float(K), epsilon)
        Vmax = float(Vmax); n = float(n)
    
        logx = np.log(x_safe)
        logK = np.log(K_safe)
    
        x_n = self._exp_clip(n * logx)
        K_n = self._exp_clip(n * logK)
    
        denom = K_n + x_n
        with np.errstate(over='ignore', under='ignore', invalid='ignore', divide='ignore'):
            out = Vmax * x_n / denom
    
        return out if np.isfinite(out) else np.nan

    def _add_additive_hill_params_individual(self, data, posterior, n_features, compute_inflection,
                                              compute_derivative_roots=True, x_range=None,
                                              compute_log2fc_params=False, x_ntc=None, y_ntc=None,
                                              x_obs_min=None, x_obs_max=None, fdr_threshold=0.05,
                                              n_cats_per_feature=None, compute_lfc_ci=True, verbose=False):
        """
        Add additive Hill parameters from individual parameter architecture (Vmax_a, K_a, n_a, etc.).

        Includes:
        - Basic parameters with mean and 95% CI
        - Function classification based on dependency masks
        - Derivative roots (where dy/dx=0 and d²y/dx²=0)
        - full_log2fc: log2(y_max / y_min) over theoretical range (in log2 space)
        - observed_log2fc: log2(y_max / y_min) over observed x range (in log2 space)
        - Log2FC versions of parameters relative to NTC (if compute_log2fc_params=True)

        For binomial distributions:
        - Uses delta_p (y_max - y_min) instead of log2fc (log2(y_max/y_min))
        - Derivative roots are found in y-space (dy/dx=0), then converted to u-space
        """

        # Check distribution type for delta_p vs log2fc handling
        distribution = data.get('distribution', 'negbinom')
        # Difference (y - y_ntc) instead of log2FC y-space for distributions where a
        # ratio is not meaningful: binomial (probabilities) and normal/studentt
        # (continuous on (-inf, inf), can be ≤ 0). Column names: binomial keeps its
        # historical 'delta_p' / 'dp_du' names; normal/studentt use 'delta' / 'dy_du'.
        is_delta = distribution in ('binomial', 'normal', 'studentt')
        _dn = 'delta_p' if distribution == 'binomial' else 'delta'   # delta column stem
        _dv = 'p' if distribution == 'binomial' else 'y'             # derivative variable

        def extract_param(name):
            """Helper to extract parameter with consistent handling of samples vs point estimates."""
            param = posterior[name]
            if isinstance(param, torch.Tensor):
                param = param.cpu().numpy()

            # Handle different dimensionalities
            # Common shapes:
            # - [n_samples, n_features]: standard 2D
            # - [n_samples, 1, n_features]: has cis gene dimension (size 1) to squeeze
            # - [n_samples, n_features, n_categories]: multinomial, average over categories
            if param.ndim >= 2:
                if param.ndim == 3:
                    # Check if middle dimension is size 1 (cis gene dim to squeeze)
                    if param.shape[1] == 1:
                        param = param.squeeze(1)  # [n_samples, 1, n_features] -> [n_samples, n_features]
                    else:
                        # Otherwise it's [n_samples, n_features, n_categories] - average over categories
                        param = param.mean(axis=2)
                elif param.ndim > 3:
                    # Higher dimensions: squeeze size-1 dims, then average remaining extras
                    # First try to squeeze the cis gene dimension (axis 1) if size 1
                    if param.shape[1] == 1:
                        param = param.squeeze(1)
                    # Average over any remaining dimensions beyond 2
                    if param.ndim > 2:
                        param = param.mean(axis=tuple(range(2, param.ndim)))

                median_val = np.median(param, axis=0)
                lower_val = np.quantile(param, 0.025, axis=0)
                upper_val = np.quantile(param, 0.975, axis=0)
            else:
                # Point estimate: [n_features]
                median_val = param
                lower_val = param
                upper_val = param

            return median_val, lower_val, upper_val

        def extract_param_full(name):
            """Extract full posterior samples for per-sample computations."""
            param = posterior[name]
            if isinstance(param, torch.Tensor):
                param = param.cpu().numpy()
            # Handle [n_samples, 1, n_features] -> [n_samples, n_features]
            if param.ndim == 3 and param.shape[1] == 1:
                param = param.squeeze(1)
            elif param.ndim > 2:
                # For other 3D+ cases, average over extra dimensions
                if param.shape[1] == 1:
                    param = param.squeeze(1)
                if param.ndim > 2:
                    param = param.mean(axis=tuple(range(2, param.ndim)))
            return param  # [n_samples, n_features] or [n_features]

        def extract_param_abs(name):
            """
            Posterior summaries for abs(parameter). This is needed for inflection because it depends on |n|.
            Returns median, lower(2.5%), upper(97.5%) of |param|.
            """
            param = posterior[name]
            if isinstance(param, torch.Tensor):
                param = param.cpu().numpy()
        
            # Match extract_param logic:
            if param.ndim == 3 and param.shape[1] == 1:
                param = param.squeeze(1)
            elif param.ndim > 2:
                if param.shape[1] == 1:
                    param = param.squeeze(1)
                if param.ndim > 2:
                    param = param.mean(axis=tuple(range(2, param.ndim)))
        
            param_abs = np.abs(param)

            if param_abs.ndim >= 2:
                median_val = np.median(param_abs, axis=0)
                lower_val = np.quantile(param_abs, 0.025, axis=0)
                upper_val = np.quantile(param_abs, 0.975, axis=0)
            else:
                median_val = lower_val = upper_val = param_abs

            return median_val, lower_val, upper_val

        # Component A (first Hill function)
        Vmax_a_median, Vmax_a_lower, Vmax_a_upper = extract_param('Vmax_a')
        K_a_median, K_a_lower, K_a_upper = extract_param('K_a')  # EC50
        n_a_median, n_a_lower, n_a_upper = extract_param('n_a')  # Hill coefficient

        data['Vmax_a_median'] = Vmax_a_median
        data['Vmax_a_lower'] = Vmax_a_lower
        data['Vmax_a_upper'] = Vmax_a_upper
        data['EC50_a_median'] = K_a_median
        data['EC50_a_lower'] = K_a_lower
        data['EC50_a_upper'] = K_a_upper
        data['n_a_median'] = n_a_median
        data['n_a_lower'] = n_a_lower
        data['n_a_upper'] = n_a_upper

        # Component B (second Hill function)
        Vmax_b_median, Vmax_b_lower, Vmax_b_upper = extract_param('Vmax_b')
        K_b_median, K_b_lower, K_b_upper = extract_param('K_b')  # EC50
        n_b_median, n_b_lower, n_b_upper = extract_param('n_b')  # Hill coefficient

        data['Vmax_b_median'] = Vmax_b_median
        data['Vmax_b_lower'] = Vmax_b_lower
        data['Vmax_b_upper'] = Vmax_b_upper
        data['EC50_b_median'] = K_b_median
        data['EC50_b_lower'] = K_b_lower
        data['EC50_b_upper'] = K_b_upper
        data['n_b_median'] = n_b_median
        data['n_b_lower'] = n_b_lower
        data['n_b_upper'] = n_b_upper

        # Use raw posterior medians for n; component activity is determined by
        # active_a / active_b (q-value + n CI-exclusion, computed below), not by
        # clamping n itself.
        n_a_used = n_a_median
        n_b_used = n_b_median

        # Pi_y (sparsity weight) - optional
        if 'pi_y' in posterior:
            pi_y_median, pi_y_lower, pi_y_upper = extract_param('pi_y')
            data['pi_y_median'] = pi_y_median
            data['pi_y_lower'] = pi_y_lower
            data['pi_y_upper'] = pi_y_upper

        # Alpha and beta (component weights)
        # Default to 1.0 if not present (no sparsity)
        # Note: alpha/beta may be scalars (shared across features) or per-feature
        def _broadcast_to_features(arr, n_features):
            """Broadcast scalar or size-1 array to n_features length."""
            arr = np.atleast_1d(arr)
            if arr.size == 1:
                return np.full(n_features, arr.flat[0])
            return arr

        if 'alpha' in posterior:
            alpha_median, alpha_lower, alpha_upper = extract_param('alpha')
            alpha_full = extract_param_full('alpha')
            # Broadcast if scalar
            alpha_median = _broadcast_to_features(alpha_median, n_features)
            alpha_lower = _broadcast_to_features(alpha_lower, n_features)
            alpha_upper = _broadcast_to_features(alpha_upper, n_features)
            if alpha_full.ndim == 1:
                # (n_features,) point estimate → (1, n_features)
                alpha_full = alpha_full[np.newaxis, :]
            elif alpha_full.shape[-1] == 1:
                # (n_samples, 1) scalar → (n_samples, n_features)
                alpha_full = np.broadcast_to(alpha_full, (alpha_full.shape[0], n_features)).copy()
        else:
            alpha_median = np.ones(n_features)
            alpha_lower = np.ones(n_features)
            alpha_upper = np.ones(n_features)
            alpha_full = np.ones((1, n_features))

        if 'beta' in posterior:
            beta_median, beta_lower, beta_upper = extract_param('beta')
            beta_full = extract_param_full('beta')
            # Broadcast if scalar
            beta_median = _broadcast_to_features(beta_median, n_features)
            beta_lower = _broadcast_to_features(beta_lower, n_features)
            beta_upper = _broadcast_to_features(beta_upper, n_features)
            if beta_full.ndim == 1:
                # (n_features,) point estimate → (1, n_features)
                beta_full = beta_full[np.newaxis, :]
            elif beta_full.shape[-1] == 1:
                # (n_samples, 1) scalar → (n_samples, n_features)
                beta_full = np.broadcast_to(beta_full, (beta_full.shape[0], n_features)).copy()
        else:
            beta_median = np.ones(n_features)
            beta_lower = np.ones(n_features)
            beta_upper = np.ones(n_features)
            beta_full = np.ones((1, n_features))

        data['alpha_median'] = alpha_median
        data['alpha_lower'] = alpha_lower
        data['alpha_upper'] = alpha_upper
        data['beta_median'] = beta_median
        data['beta_lower'] = beta_lower
        data['beta_upper'] = beta_upper

        # Also save K_a and K_b explicitly (same as EC50 but clearer naming for function recreation)
        data['K_a_median'] = K_a_median
        data['K_a_lower'] = K_a_lower
        data['K_a_upper'] = K_a_upper
        data['K_b_median'] = K_b_median
        data['K_b_lower'] = K_b_lower
        data['K_b_upper'] = K_b_upper

        # Get A (baseline) - required to recreate the fitted function
        if 'A' in posterior:
            A_median, A_lower, A_upper = extract_param('A')
            A_full = extract_param_full('A')
            # Broadcast if scalar
            A_median = _broadcast_to_features(A_median, n_features)
            A_lower = _broadcast_to_features(A_lower, n_features)
            A_upper = _broadcast_to_features(A_upper, n_features)
            if A_full.ndim == 1 or A_full.shape[-1] == 1:
                A_full = np.broadcast_to(A_full.reshape(-1, 1), (A_full.shape[0] if A_full.ndim > 1 else 1, n_features)).copy()
        else:
            A_median = np.zeros(n_features)
            A_lower = np.zeros(n_features)
            A_upper = np.zeros(n_features)
            A_full = np.zeros((1, n_features))

        # Save A (baseline) to data dict
        data['A_median'] = A_median
        data['A_lower'] = A_lower
        data['A_upper'] = A_upper

        # Multinomial: add per-category alpha/beta columns and A_K (Kth residual baseline)
        # For multinomial, alpha/beta have shape [S, T, K-1] after model sampling.
        # extract_param averages over category dim, so we add per-category summaries here.
        is_multinomial = (distribution == 'multinomial')
        if is_multinomial:
            def _extract_cat_param(name):
                """Return raw numpy [S, T, K-1] for a per-category parameter."""
                if name not in posterior:
                    return None
                p = posterior[name]
                if isinstance(p, torch.Tensor):
                    p = p.cpu().numpy()
                # Shape [S, 1, T, K-1] → [S, T, K-1] (squeeze cis-gene dim if present)
                if p.ndim == 4 and p.shape[1] == 1:
                    p = p.squeeze(1)
                # Only return if genuinely [S, T, K-1]
                if p.ndim == 3 and p.shape[1] == n_features:
                    return p
                return None

            for param_name, prefix in [('alpha', 'alpha'), ('beta', 'beta')]:
                cat_arr = _extract_cat_param(param_name)
                if cat_arr is not None:
                    n_cats = cat_arr.shape[2]
                    for k in range(n_cats):
                        ck = cat_arr[:, :, k]  # [S, T]
                        data[f'{prefix}_cat{k}_median'] = np.median(ck, axis=0)
                        data[f'{prefix}_cat{k}_lower'] = np.quantile(ck, 0.025, axis=0)
                        data[f'{prefix}_cat{k}_upper'] = np.quantile(ck, 0.975, axis=0)

            # A_K: the implicit Kth (residual) category baseline from Dirichlet A, shape [S, T, K].
            # Modality.__init__ ensures column K_max-1 is always a real category (by swapping
            # the last real category there for features with K_actual < K_max), so [:, :, -1]
            # is always the correct residual baseline.
            # Also export all K per-category A values and per-category Hill params so that
            # simulation can reconstruct the full per-category dose-response curves.
            if 'A' in posterior:
                A_raw = posterior['A']
                if isinstance(A_raw, torch.Tensor):
                    A_raw = A_raw.cpu().numpy()
                if A_raw.ndim == 4 and A_raw.shape[1] == 1:
                    A_raw = A_raw.squeeze(1)
                if A_raw.ndim == 3 and A_raw.shape[1] == n_features:
                    # A holds logits: A_cat{k}_* / A_K_* are softmax(A) probabilities
                    # (residual always at K_max-1), A_logit_* the raw logits.
                    _export_multinomial_A(data, A_raw, n_cats_per_feature)

            # Per-category Hill parameters for simulation (Vmax, K, n for a- and b-components)
            for hill_param in ['Vmax_a', 'K_a', 'n_a', 'Vmax_b', 'K_b', 'n_b']:
                cat_arr = _extract_cat_param(hill_param)
                if cat_arr is not None:
                    n_cats = cat_arr.shape[2]
                    for k in range(n_cats):
                        ck = cat_arr[:, :, k]  # [S, T]
                        data[f'{hill_param}_cat{k}_median'] = np.median(ck, axis=0)
                        data[f'{hill_param}_cat{k}_lower'] = np.quantile(ck, 0.025, axis=0)
                        data[f'{hill_param}_cat{k}_upper'] = np.quantile(ck, 0.975, axis=0)

        # Get full posterior samples (needed for FDR and per-sample CI computations)
        Vmax_a_full = extract_param_full('Vmax_a')
        K_a_full = extract_param_full('K_a')
        n_a_full = extract_param_full('n_a')
        Vmax_b_full = extract_param_full('Vmax_b')
        K_b_full = extract_param_full('K_b')
        n_b_full = extract_param_full('n_b')

        # Compute product-based activity probabilities: P(alpha * Vmax_a / A > epsilon)
        # These avoid the alpha–Vmax non-identifiability by using the well-constrained product.
        _ACTIVITY_EPSILON = 0.01
        if is_multinomial:
            # alpha_full / A_full are averaged over categories here (a mean logit for A),
            # so use the per-category test: active if any real category is active.
            _pa = _multinomial_p_any_active(posterior, 'alpha', 'Vmax_a', n_features,
                                            n_cats_per_feature, _ACTIVITY_EPSILON)
            _pb = _multinomial_p_any_active(posterior, 'beta', 'Vmax_b', n_features,
                                            n_cats_per_feature, _ACTIVITY_EPSILON)
            p_active_a = _pa if _pa is not None else alpha_median.copy()
            p_active_b = _pb if _pb is not None else beta_median.copy()
        else:
            if (alpha_full.ndim >= 2 and Vmax_a_full.ndim >= 2 and A_full.ndim >= 2):
                _ratio_a = alpha_full * Vmax_a_full / _activity_scale(posterior, distribution, A_full)
                p_active_a = (_ratio_a > _ACTIVITY_EPSILON).mean(axis=0)
            else:
                p_active_a = alpha_median.copy()  # fallback to median[alpha]
            if (beta_full.ndim >= 2 and Vmax_b_full.ndim >= 2 and A_full.ndim >= 2):
                _ratio_b = beta_full * Vmax_b_full / _activity_scale(posterior, distribution, A_full)
                p_active_b = (_ratio_b > _ACTIVITY_EPSILON).mean(axis=0)
            else:
                p_active_b = beta_median.copy()  # fallback to median[beta]
        p_active_a = np.asarray(p_active_a, dtype=float).ravel()
        p_active_b = np.asarray(p_active_b, dtype=float).ravel()

        # Convert p_active to Bayesian q-values (pooled over both components).
        # dep_mask uses q < fdr_threshold so the criterion is globally calibrated.
        _lfdr_all = np.concatenate([1.0 - p_active_a, 1.0 - p_active_b])
        _n_all = len(_lfdr_all)
        _ord = np.argsort(_lfdr_all)
        _cumfdr = np.cumsum(_lfdr_all[_ord]) / (np.arange(_n_all, dtype=float) + 1.0)
        _qsorted = np.minimum.accumulate(_cumfdr[::-1])[::-1]
        _qall = np.empty(_n_all, dtype=float); _qall[_ord] = _qsorted
        # Floor: tests with p_active ≈ 0 get q = 1 regardless of pool dilution.
        _p_active_all = np.concatenate([p_active_a, p_active_b])
        _qall = np.where(_p_active_all < 1e-9, 1.0, _qall)
        q_active_a = _qall[:n_features]
        q_active_b = _qall[n_features:]

        # Single "active" definition used everywhere a component needs to be gated
        # on/off (point estimates, CIs, plotted curves, markers): Bayesian q-value
        # < fdr_threshold AND the Hill exponent's 95% CI excludes 0. The q-value
        # alone can't tell a real dose-response apart from alpha/beta absorbing a
        # constant offset while n ≈ 0 (flat Hill, unidentified K); the CI-exclusion
        # guard catches that degenerate case. This matches is_dependent/fit_type
        # below exactly, so every downstream consumer (summary columns, plotting,
        # predict_trans_function, _compute_hill_markers) agrees on one criterion.
        n_a_excludes_zero = ~((n_a_lower <= 0) & (0 <= n_a_upper))
        n_b_excludes_zero = ~((n_b_lower <= 0) & (0 <= n_b_upper))
        active_a = (q_active_a < fdr_threshold) & n_a_excludes_zero
        active_b = (q_active_b < fdr_threshold) & n_b_excludes_zero

        # Compute inflection points for individual Hill components
        if compute_inflection:
            # Use raw n means (activity is controlled by active_a/active_b below,
            # not by clamping n_a_used/n_b_used themselves)
            nA = np.asarray(n_a_used, dtype=float)
            nB = np.asarray(n_b_used, dtype=float)

            # For CI, we should use |n| bounds. A conservative choice:
            #   nabs_lower = min(|n_lo|, |n_hi|)  (lower bound on magnitude)
            #   nabs_upper = max(|n_lo|, |n_hi|)
            nAabs_lo = np.minimum(np.abs(n_a_lower), np.abs(n_a_upper))
            nAabs_hi = np.maximum(np.abs(n_a_lower), np.abs(n_a_upper))
            nBabs_lo = np.minimum(np.abs(n_b_lower), np.abs(n_b_upper))
            nBabs_hi = np.maximum(np.abs(n_b_lower), np.abs(n_b_upper))

            # FDR-inactive components: zero inflection magnitude bounds
            _fdr_inactive_a = ~active_a
            _fdr_inactive_b = ~active_b
            nAabs_lo[_fdr_inactive_a] = 0.0
            nAabs_hi[_fdr_inactive_a] = 0.0
            nBabs_lo[_fdr_inactive_b] = 0.0
            nBabs_hi[_fdr_inactive_b] = 0.0
        
            inflection_a_mean = self._compute_hill_inflection(nA,      K_a_median)
            inflection_a_lower = self._compute_hill_inflection(nAabs_lo, K_a_lower)  # magnitude-lower
            inflection_a_upper = self._compute_hill_inflection(nAabs_hi, K_a_upper)  # magnitude-upper

            inflection_b_mean = self._compute_hill_inflection(nB,      K_b_median)
            inflection_b_lower = self._compute_hill_inflection(nBabs_lo, K_b_lower)
            inflection_b_upper = self._compute_hill_inflection(nBabs_hi, K_b_upper)
        
            data['inflection_a_median'] = inflection_a_mean
            data['inflection_a_lower'] = inflection_a_lower
            data['inflection_a_upper'] = inflection_a_upper
            data['inflection_b_median'] = inflection_b_mean
            data['inflection_b_lower'] = inflection_b_lower
            data['inflection_b_upper'] = inflection_b_upper

        # Initialize arrays for per-feature results
        classifications = []
        first_deriv_roots_mean_list = []
        second_deriv_roots_mean_list = []
        third_deriv_roots_mean_list = []
        # For negbinom: roots of dg/du=0 in u-space (g = log2(y) - log2(y_ntc))
        # For binomial: roots of dp/du=0 in u-space (same as dy/dx=0 roots, converted to u)
        first_deriv_roots_log2fc_mean_list = []
        second_deriv_roots_log2fc_mean_list = []
        third_deriv_roots_log2fc_mean_list = []
        n_first_deriv_roots = []
        n_second_deriv_roots = []
        n_third_deriv_roots = []
        # For negbinom: log2(y_max / y_min)
        # For binomial: y_max - y_min (delta_p)
        full_log2fc_mean_list = []
        full_log2fc_lower_list = []
        full_log2fc_upper_list = []
        observed_log2fc_list = []
        observed_log2fc_lower_list = []
        observed_log2fc_upper_list = []

        # Multinomial: skip per-feature derived columns (classification, log2fc, derivative roots).
        # These assume scalar alpha/beta and a scalar dose-response curve; they are not
        # meaningful when alpha and beta are per-category vectors.
        # All core parameters (A, Vmax_a, K_a, n_a, alpha_cat{k}, etc.) and FDR columns
        # are already written to `data` above; derived columns will simply be absent.
        if is_multinomial:
            return data

        # Timing accumulators for the per-feature loop
        _n_sig = int(np.sum(active_a | active_b))
        if verbose:
            _S_val = Vmax_a_full.shape[0] if Vmax_a_full.ndim > 1 else 1
            print(f"  [loop1] {n_features} features  "
                  f"{_n_sig} active (q<{fdr_threshold} & n CI excludes 0)  "
                  f"{_S_val} posterior samples")
            _loop1_t = {'x_roots': 0.0, 'u_roots': 0.0, 'classify': 0.0,
                        'full_lfc_mean': 0.0, 'full_lfc_ci': 0.0,
                        'obs_lfc_mean': 0.0, 'obs_lfc_ci': 0.0}
            _loop1_start = time.time()

        # Process each feature
        _iter = tqdm(range(n_features), desc="  [loop1]", disable=not verbose)
        for i in _iter:
            # Compute FDR activity flag once, used throughout this iteration
            _is_flat_i = (not active_a[i]) and (not active_b[i])

            # Get median parameters for this feature
            alpha_i = alpha_median[i]
            beta_i = beta_median[i]
            Vmax_a_i = Vmax_a_median[i]
            Vmax_b_i = Vmax_b_median[i]
            K_a_i = K_a_median[i]
            K_b_i = K_b_median[i]
            n_a_i = float(n_a_used[i])
            n_b_i = float(n_b_used[i])
            A_i = A_median[i]

            # Observed-extrema arg-locations (used later for CI candidate points)
            x_minloc = np.nan
            x_maxloc = np.nan

            if verbose: _ti = time.time()

            # Find derivative roots for mean parameters (x-space)
            first_roots_mean = []
            second_roots_mean = []
            third_roots_mean = []

            if compute_derivative_roots and x_range is not None and not _is_flat_i:
                # First derivative roots (where dy/dx = 0)
                def first_deriv_func(x):
                    return self._additive_hill_first_derivative(
                        x, alpha_i, Vmax_a_i, K_a_i, n_a_i,
                        beta_i, Vmax_b_i, K_b_i, n_b_i
                    )
                first_roots_mean = self._find_roots_empirical_loose(first_deriv_func, x_range)

                # Second derivative roots (inflection points of combined function)
                def second_deriv_func(x):
                    return self._additive_hill_second_derivative(
                        x, alpha_i, Vmax_a_i, K_a_i, n_a_i,
                        beta_i, Vmax_b_i, K_b_i, n_b_i
                    )
                second_roots_mean = self._find_roots_empirical_loose(second_deriv_func, x_range)

                # Third derivative roots (where d³y/dx³ = 0)
                def third_deriv_func(x):
                    return self._additive_hill_third_derivative(
                        x, alpha_i, Vmax_a_i, K_a_i, n_a_i,
                        beta_i, Vmax_b_i, K_b_i, n_b_i
                    )
                third_roots_mean = self._find_roots_empirical_loose(third_deriv_func, x_range)

            if verbose: _loop1_t['x_roots'] += time.time() - _ti; _ti = time.time()

            # --- roots in log2FC x-space (u-space) ---
            # Only computed when compute_log2fc_params AND compute_derivative_roots AND FDR-significant.
            # For negbinom: dg/du=0, d2g/du2=0, d3g/du3=0 where g = log2(y) - log2(y_ntc)
            # For binomial: dp/du=0, etc.
            u_roots_g1 = []
            u_roots_g2 = []
            u_roots_g3 = []

            if (compute_log2fc_params and compute_derivative_roots and not _is_flat_i
                    and (x_ntc is not None) and np.isfinite(x_ntc) and (x_ntc > 0)
                    and (x_obs_min is not None) and (x_obs_max is not None)):

                eps = 1e-10
                log2_xntc = np.log2(max(float(x_ntc), eps))

                # Build u-range for root finding (used for both binomial and negbinom)
                u_range_local = self._build_u_range_from_observed_x(
                    x_obs_min=x_obs_min,
                    x_obs_max=x_obs_max,
                    x_ntc=x_ntc,
                    n_grid=6000,
                    pad_u=0.25
                )

                # WIDEN using EC50s so we don't miss roots outside observed x-range
                u_ec50 = []
                if np.isfinite(K_a_i) and K_a_i > 0:
                    u_ec50.append(np.log2(max(float(K_a_i), eps)) - log2_xntc)
                if np.isfinite(K_b_i) and K_b_i > 0:
                    u_ec50.append(np.log2(max(float(K_b_i), eps)) - log2_xntc)

                if len(u_ec50) > 0:
                    umin = min(float(np.nanmin(u_range_local)), float(np.min(u_ec50))) - 1.0
                    umax = max(float(np.nanmax(u_range_local)), float(np.max(u_ec50))) + 1.0
                    u_range_local = np.linspace(umin, umax, 6000)

                if is_delta:
                    # For binomial (delta_p = S - S_ntc):
                    # dp/du = S' * x * ln(2) → roots when S' = 0
                    # d²p/du² ∝ S' + x*S'' → roots when S' + x*S'' = 0
                    # d³p/du³ ∝ S' + 3x*S'' + x²*S''' → roots when S' + 3x*S'' + x²*S''' = 0

                    def p1_num_u(u):
                        # dp/du = 0 when S' = 0
                        x, S, Sp, Spp, Sppp = self._S_derivs_at_u(
                            u,
                            A=A_i, alpha=alpha_i, Vmax_a=Vmax_a_i, K_a=K_a_i, n_a=n_a_i,
                            beta=beta_i, Vmax_b=Vmax_b_i, K_b=K_b_i, n_b=n_b_i,
                            x_ntc=x_ntc
                        )
                        return Sp

                    def p2_num_u(u):
                        # d²p/du² = 0 when S' + x*S'' = 0
                        x, S, Sp, Spp, Sppp = self._S_derivs_at_u(
                            u,
                            A=A_i, alpha=alpha_i, Vmax_a=Vmax_a_i, K_a=K_a_i, n_a=n_a_i,
                            beta=beta_i, Vmax_b=Vmax_b_i, K_b=K_b_i, n_b=n_b_i,
                            x_ntc=x_ntc
                        )
                        return Sp + x * Spp

                    def p3_num_u(u):
                        # d³p/du³ = 0 when S' + 3x*S'' + x²*S''' = 0
                        x, S, Sp, Spp, Sppp = self._S_derivs_at_u(
                            u,
                            A=A_i, alpha=alpha_i, Vmax_a=Vmax_a_i, K_a=K_a_i, n_a=n_a_i,
                            beta=beta_i, Vmax_b=Vmax_b_i, K_b=K_b_i, n_b=n_b_i,
                            x_ntc=x_ntc
                        )
                        return Sp + 3.0 * x * Spp + (x ** 2) * Sppp

                    u_roots_g1 = self._find_roots_on_grid(p1_num_u, u_range_local, include_tangent=True)
                    u_roots_g2 = self._find_roots_on_grid(p2_num_u, u_range_local, include_tangent=True)
                    u_roots_g3 = self._find_roots_on_grid(p3_num_u, u_range_local, include_tangent=True)
                else:
                    # For negbinom: find roots of dg/du = 0 directly (involves log2 transformation)
                    # g = log2(S) - log2(S_ntc)
                    # dg/du = x * S' / S → roots when S' = 0
                    # d²g/du² has numerator: S*(S' + x*S'') - x*S'^2
                    # d³g/du³ has numerator: S²*(S' + 3x*S'' + x²*S''') - 3S*x*S'*(S' + x*S'') + 2x²*S'^3

                    def g1_num_u(u):
                        # root of g'(u) is root of Sp (since x>0 and ln2>0)
                        x, S, Sp, Spp, Sppp = self._S_derivs_at_u(
                            u,
                            A=A_i, alpha=alpha_i, Vmax_a=Vmax_a_i, K_a=K_a_i, n_a=n_a_i,
                            beta=beta_i, Vmax_b=Vmax_b_i, K_b=K_b_i, n_b=n_b_i,
                            x_ntc=x_ntc
                        )
                        return Sp

                    def g2_num_u(u):
                        # numerator of g''(u):  N2 = S*(Sp + x*Spp) - x*Sp^2
                        x, S, Sp, Spp, Sppp = self._S_derivs_at_u(
                            u,
                            A=A_i, alpha=alpha_i, Vmax_a=Vmax_a_i, K_a=K_a_i, n_a=n_a_i,
                            beta=beta_i, Vmax_b=Vmax_b_i, K_b=K_b_i, n_b=n_b_i,
                            x_ntc=x_ntc
                        )
                        return S * (Sp + x * Spp) - x * (Sp ** 2)

                    def g3_num_u(u):
                        # numerator of g'''(u):
                        # N3 = S^2*(Sp + 3x*Spp + x^2*Sppp) - 3S*(x*Sp*(Sp + x*Spp)) + 2*x^2*Sp^3
                        x, S, Sp, Spp, Sppp = self._S_derivs_at_u(
                            u,
                            A=A_i, alpha=alpha_i, Vmax_a=Vmax_a_i, K_a=K_a_i, n_a=n_a_i,
                            beta=beta_i, Vmax_b=Vmax_b_i, K_b=K_b_i, n_b=n_b_i,
                            x_ntc=x_ntc
                        )
                        t1 = (Sp + 3.0 * x * Spp + (x ** 2) * Sppp)
                        t2 = (x * Sp * (Sp + x * Spp))
                        t3 = ((x ** 2) * (Sp ** 3))
                        return (S ** 2) * t1 - 3.0 * S * t2 + 2.0 * t3

                    u_roots_g1 = self._find_roots_on_grid(g1_num_u, u_range_local, include_tangent=True)
                    u_roots_g2 = self._find_roots_on_grid(g2_num_u, u_range_local, include_tangent=True)
                    u_roots_g3 = self._find_roots_on_grid(g3_num_u, u_range_local, include_tangent=True)

            else:
                u_roots_g1 = []
                u_roots_g2 = []
                u_roots_g3 = []
            
            # store alongside x-roots (recommended)
            # These are genuinely dg/du roots in u-units:
            # (use NaN when empty to match your other columns)
            u1_str = ";".join([f"{v:.4f}" for v in u_roots_g1]) if u_roots_g1 else np.nan
            u2_str = ";".join([f"{v:.4f}" for v in u_roots_g2]) if u_roots_g2 else np.nan
            u3_str = ";".join([f"{v:.4f}" for v in u_roots_g3]) if u_roots_g3 else np.nan
            
            # append per-feature strings (make lists outside the loop like you do for x-roots)
            first_deriv_roots_log2fc_mean_list.append(u1_str)
            second_deriv_roots_log2fc_mean_list.append(u2_str)
            third_deriv_roots_log2fc_mean_list.append(u3_str)

            first_deriv_roots_mean_list.append(first_roots_mean)
            second_deriv_roots_mean_list.append(second_roots_mean)
            third_deriv_roots_mean_list.append(third_roots_mean)
            n_first_deriv_roots.append(len(first_roots_mean))
            n_second_deriv_roots.append(len(second_roots_mean))
            n_third_deriv_roots.append(len(third_roots_mean))

            if verbose: _loop1_t['u_roots'] += time.time() - _ti; _ti = time.time()

            # Classify function
            classification = self._classify_additive_hill(
                alpha_i, alpha_lower[i], alpha_upper[i],
                beta_i, beta_lower[i], beta_upper[i],
                n_a_i, n_a_lower[i], n_a_upper[i],
                n_b_i, n_b_lower[i], n_b_upper[i],
                first_roots_mean, second_roots_mean,
                x_range if x_range is not None else np.array([1.0]),
                Vmax_a_i, K_a_i, Vmax_b_i, K_b_i,
                x_ntc=x_ntc,
                p_active_a=float(q_active_a[i]),
                p_active_b=float(q_active_b[i]),
                fdr_threshold=fdr_threshold
            )

            classifications.append(classification)

            if verbose: _loop1_t['classify'] += time.time() - _ti; _ti = time.time()

            # Compute full and observed dynamic ranges — only when compute_log2fc_params=True.
            # For negbinom: log2(y_max / y_min); for binomial: y_max - y_min (delta_p).
            # Inactive components (active_a/active_b False — q >= fdr_threshold OR n's CI
            # includes 0) are gated to zero here (same criterion used below for the
            # per-sample CI), so a point estimate never includes a "phantom" contribution
            # from a component that's individually insignificant or unidentified —
            # consistent with predict_trans_function, _compute_hill_markers, and
            # predict_hill_from_summary_row.
            if compute_log2fc_params:
                _alpha_range_i = 0.0 if not active_a[i] else alpha_i
                _beta_range_i  = 0.0 if not active_b[i] else beta_i
                if _is_flat_i:
                    full_log2fc_i = 0.0
                elif is_delta:
                    full_log2fc_i = self._full_delta_p_from_extrema_and_boundaries(
                        A_i, _alpha_range_i, Vmax_a_i, K_a_i, n_a_i,
                        _beta_range_i, Vmax_b_i, K_b_i, n_b_i,
                        x_range if x_range is not None else np.linspace(1e-3, 1e3, 6000)
                    )
                else:
                    full_log2fc_i = self._full_log2fc_from_extrema_and_boundaries(
                        A_i, _alpha_range_i, Vmax_a_i, K_a_i, n_a_i,
                        _beta_range_i, Vmax_b_i, K_b_i, n_b_i,
                        x_range if x_range is not None else np.linspace(1e-3, 1e3, 6000)
                    )
                full_log2fc_mean_list.append(full_log2fc_i)

                if verbose: _loop1_t['full_lfc_mean'] += time.time() - _ti; _ti = time.time()

                # Observed dynamic range over observed x range
                if x_obs_min is not None and x_obs_max is not None:
                    if is_delta:
                        obs_log2fc_i, (x_minloc, x_maxloc) = self._compute_observed_delta_p_fitted(
                            A_i, _alpha_range_i, Vmax_a_i, _beta_range_i, Vmax_b_i,
                            K_a_i, n_a_i, K_b_i, n_b_i,
                            x_obs_min, x_obs_max,
                            return_argextrema=True
                        )
                    else:
                        obs_log2fc_i, (x_minloc, x_maxloc) = self._compute_observed_log2fc_fitted(
                            A_i, _alpha_range_i, Vmax_a_i, _beta_range_i, Vmax_b_i,
                            K_a_i, n_a_i, K_b_i, n_b_i,
                            x_obs_min, x_obs_max,
                            return_argextrema=True
                        )
                    observed_log2fc_list.append(obs_log2fc_i)
                else:
                    observed_log2fc_list.append(np.nan)

                if verbose: _loop1_t['obs_lfc_mean'] += time.time() - _ti; _ti = time.time()

                # CI for observed dynamic range from all posterior samples
                if (x_obs_min is not None) and (x_obs_max is not None) and (Vmax_a_full.ndim > 1) and compute_lfc_ci:
                    S = Vmax_a_full.shape[0]

                    x0 = float(max(x_obs_min, 1e-10))
                    x1 = float(max(x_obs_max, 1e-10))
                    x_candidates_obs = [r for r in first_roots_mean if (x0 <= r <= x1)]
                    for xx in (x_minloc, x_maxloc):
                        if np.isfinite(xx) and (x0 <= xx <= x1):
                            x_candidates_obs.append(float(xx))
                    x_candidates_obs = self._dedup_roots_log2(x_candidates_obs, tol_log2=1e-3)

                    if _is_flat_i:
                        observed_log2fc_lower_list.append(0.0)
                        observed_log2fc_upper_list.append(0.0)
                    else:
                        vals = []
                        for s in range(S):
                            sa = s % alpha_full.shape[0] if alpha_full.ndim > 1 else None
                            sb = s % beta_full.shape[0]  if beta_full.ndim > 1 else None
                            sA = s % A_full.shape[0]     if A_full.ndim > 1 else None
                            alpha_s = float(alpha_full[sa, i]) if alpha_full.ndim > 1 else float(alpha_full[i])
                            beta_s  = float(beta_full[sb, i])  if beta_full.ndim > 1 else float(beta_full[i])
                            A_s     = float(A_full[sA, i])     if A_full.ndim > 1 else float(A_full[i])
                            Vmax_a_s = float(Vmax_a_full[s, i])
                            Vmax_b_s = float(Vmax_b_full[s, i])
                            K_a_s    = float(K_a_full[s, i])
                            K_b_s    = float(K_b_full[s, i])
                            n_a_s = float(n_a_full[s, i])
                            n_b_s = float(n_b_full[s, i])
                            if not active_a[i]:
                                alpha_s = 0.0
                            if not active_b[i]:
                                beta_s = 0.0

                            if is_delta:
                                v = self._observed_delta_p_candidates_no_roots(
                                    A_s, alpha_s, Vmax_a_s, K_a_s, n_a_s,
                                    beta_s, Vmax_b_s, K_b_s, n_b_s,
                                    x_obs_min=x0, x_obs_max=x1,
                                    x_candidates=x_candidates_obs
                                )
                            else:
                                v = self._observed_log2fc_candidates_no_roots(
                                    A_s, alpha_s, Vmax_a_s, K_a_s, n_a_s,
                                    beta_s, Vmax_b_s, K_b_s, n_b_s,
                                    x_obs_min=x0, x_obs_max=x1,
                                    x_candidates=x_candidates_obs
                                )
                            if np.isfinite(v):
                                vals.append(v)

                        if vals:
                            observed_log2fc_lower_list.append(np.quantile(vals, 0.025))
                            observed_log2fc_upper_list.append(np.quantile(vals, 0.975))
                        else:
                            observed_log2fc_lower_list.append(np.nan)
                            observed_log2fc_upper_list.append(np.nan)
                else:
                    # no posterior samples or no x-range -> fall back to mean
                    observed_log2fc_lower_list.append(obs_log2fc_i if 'obs_log2fc_i' in dir() else np.nan)
                    observed_log2fc_upper_list.append(obs_log2fc_i if 'obs_log2fc_i' in dir() else np.nan)

                if verbose: _loop1_t['obs_lfc_ci'] += time.time() - _ti; _ti = time.time()

                # CI for full dynamic range from all posterior samples
                if Vmax_a_full.ndim > 1 and compute_lfc_ci:
                    S = Vmax_a_full.shape[0]
                    x_candidates = first_roots_mean

                    if _is_flat_i:
                        full_log2fc_lower_list.append(0.0)
                        full_log2fc_upper_list.append(0.0)
                    else:
                        sample_log2fcs = []
                        for s in range(S):
                            sa = s % alpha_full.shape[0] if alpha_full.ndim > 1 else None
                            sb = s % beta_full.shape[0]  if beta_full.ndim > 1 else None
                            sA = s % A_full.shape[0]     if A_full.ndim > 1 else None
                            alpha_s = float(alpha_full[sa, i]) if alpha_full.ndim > 1 else float(alpha_full[i])
                            beta_s  = float(beta_full[sb, i])  if beta_full.ndim > 1 else float(beta_full[i])
                            A_s     = float(A_full[sA, i])     if A_full.ndim > 1 else float(A_full[i])
                            Vmax_a_s = float(Vmax_a_full[s, i])
                            Vmax_b_s = float(Vmax_b_full[s, i])
                            K_a_s    = float(K_a_full[s, i])
                            K_b_s    = float(K_b_full[s, i])
                            n_a_s = float(n_a_full[s, i])
                            n_b_s = float(n_b_full[s, i])
                            if not active_a[i]:
                                alpha_s = 0.0
                            if not active_b[i]:
                                beta_s = 0.0

                            if is_delta:
                                val = self._full_delta_p_candidates_no_roots(
                                    A_s, alpha_s, Vmax_a_s, K_a_s, n_a_s,
                                    beta_s, Vmax_b_s, K_b_s, n_b_s,
                                    x_candidates=x_candidates
                                )
                            else:
                                val = self._full_log2fc_candidates_no_roots(
                                    A_s, alpha_s, Vmax_a_s, K_a_s, n_a_s,
                                    beta_s, Vmax_b_s, K_b_s, n_b_s,
                                    x_candidates=x_candidates
                                )
                            if np.isfinite(val):
                                sample_log2fcs.append(val)

                        if sample_log2fcs:
                            full_log2fc_lower_list.append(np.quantile(sample_log2fcs, 0.025))
                            full_log2fc_upper_list.append(np.quantile(sample_log2fcs, 0.975))
                        else:
                            full_log2fc_lower_list.append(np.nan)
                            full_log2fc_upper_list.append(np.nan)
                else:
                    full_log2fc_lower_list.append(full_log2fc_i)
                    full_log2fc_upper_list.append(full_log2fc_i)

                if verbose: _loop1_t['full_lfc_ci'] += time.time() - _ti

        if verbose:
            _loop1_total = time.time() - _loop1_start
            print(f"  [loop1] total: {_loop1_total:.1f}s")
            for _k, _v in _loop1_t.items():
                if _v > 0.05 or _k in ('obs_lfc_ci', 'full_lfc_ci'):
                    print(f"    {_k:20s}: {_v:.1f}s  ({100*_v/_loop1_total:.0f}%)")

        # Add computed values to data dict
        data['classification'] = classifications
        data['n_first_deriv_roots'] = n_first_deriv_roots
        data['n_second_deriv_roots'] = n_second_deriv_roots
        data['n_third_deriv_roots'] = n_third_deriv_roots

        # Store derivative roots as strings (list of x values)
        # Computed at posterior median parameters
        data['first_deriv_roots_median'] = [
            ';'.join(f'{r:.4f}' for r in roots) if roots else np.nan
            for roots in first_deriv_roots_mean_list
        ]

        data['second_deriv_roots_median'] = [
            ';'.join(f'{r:.4f}' for r in roots) if roots else np.nan
            for roots in second_deriv_roots_mean_list
        ]

        data['third_deriv_roots_median'] = [
            ';'.join(f'{r:.4f}' for r in roots) if roots else np.nan
            for roots in third_deriv_roots_mean_list
        ]

        # Derivative roots in u-space: only add when both flags were True
        if compute_log2fc_params and compute_derivative_roots:
            if is_delta:
                data[f'first_deriv_roots_{_dn}_median']  = first_deriv_roots_log2fc_mean_list
                data[f'second_deriv_roots_{_dn}_median'] = second_deriv_roots_log2fc_mean_list
                data[f'third_deriv_roots_{_dn}_median']  = third_deriv_roots_log2fc_mean_list
            else:
                data['first_deriv_roots_log2fc_median']  = first_deriv_roots_log2fc_mean_list
                data['second_deriv_roots_log2fc_median'] = second_deriv_roots_log2fc_mean_list
                data['third_deriv_roots_log2fc_median']  = third_deriv_roots_log2fc_mean_list

        # Full and observed dynamic ranges: only add when compute_log2fc_params=True
        if compute_log2fc_params:
            if is_delta:
                data[f'full_{_dn}_median'] = full_log2fc_mean_list
                data[f'full_{_dn}_lower'] = full_log2fc_lower_list
                data[f'full_{_dn}_upper'] = full_log2fc_upper_list
                data[f'observed_{_dn}'] = observed_log2fc_list
                data[f'observed_{_dn}_lower'] = observed_log2fc_lower_list
                data[f'observed_{_dn}_upper'] = observed_log2fc_upper_list
            else:
                data['full_log2fc_median'] = full_log2fc_mean_list
                data['full_log2fc_lower'] = full_log2fc_lower_list
                data['full_log2fc_upper'] = full_log2fc_upper_list
                data['observed_log2fc'] = observed_log2fc_list
                data['observed_log2fc_lower'] = observed_log2fc_lower_list
                data['observed_log2fc_upper'] = observed_log2fc_upper_list

        # Compute log2FC versions of parameters relative to NTC
        if compute_log2fc_params and x_ntc is not None and y_ntc is not None:
            if verbose:
                _t_loop2_start = time.time()
                print(f"  [loop2] log2fc_at_u0 + derivatives  "
                      f"compute_derivative_roots={compute_derivative_roots}")
            epsilon = 1e-12  # Avoid log(0)
            ln2 = np.log(2)

            # Log2FC x-transformation: u = log2(x) - log2(x_ntc)
            log2_x_ntc = np.log2(max(x_ntc, epsilon))

            # =====================================================================
            # Compute log2FC (g), dg/du, d²g/du² at u=0 (x = x_ntc)
            # =====================================================================
            # At u=0, x = x_ntc
            # g(u) = log2(y(x)) - log2(y_ntc)
            #
            # Chain rule derivation:
            # u = log2(x) - log2(x_ntc), so x = x_ntc * 2^u, dx/du = x * ln(2)
            # g = log2(y) - const = ln(y)/ln(2) - const
            # dg/du = (1/ln(2)) * (1/y) * dy/dx * dx/du
            #       = (1/ln(2)) * (1/y) * S'(x) * x * ln(2)
            #       = x * S'(x) / y
            #
            # d²g/du² = d/du [x * S'/S] = dx/du * d/dx [x * S'/S]
            #         = x*ln(2) * [S'/S + x*S''/S - x*(S'/S)²]
            #         = ln(2) * [x*S'/S + x²*S''/S - x²*(S'/S)²]
            #
            # d³g/du³ = ln(2) * (x²*S'''/S - 3x²*S'*S''/S² + 3x*S''/S
            #                    + 2x²*S'³/S³ - 3x*S'²/S² + S'/S)

            log2fc_at_0 = np.full(n_features, np.nan)
            delta_p_at_0 = np.full(n_features, np.nan)  # For binomial: p(x_ntc) - p_ntc
            dg_du_at_0 = np.full(n_features, np.nan)
            d2g_du2_at_0 = np.full(n_features, np.nan)
            d3g_du3_at_0 = np.full(n_features, np.nan)

            # CI arrays
            dg_du_at_0_lower = np.full(n_features, np.nan)
            dg_du_at_0_upper = np.full(n_features, np.nan)
            d2g_du2_at_0_lower = np.full(n_features, np.nan)
            d2g_du2_at_0_upper = np.full(n_features, np.nan)
            d3g_du3_at_0_lower = np.full(n_features, np.nan)
            d3g_du3_at_0_upper = np.full(n_features, np.nan)

            # Helper to compute all three derivatives at u=0 for given parameters
            # For negbinom: compute dg/du (log2FC derivatives)
            # For binomial: compute dp/du (delta_p derivatives)
            def _compute_derivs_at_u0(alpha_i, beta_i, Vmax_a_i, Vmax_b_i, K_a_i, K_b_i, n_a_i, n_b_i, A_i, y_ntc_i):
                H_a_at_ntc = self._hill_value(x_ntc, Vmax_a_i, K_a_i, n_a_i)
                H_b_at_ntc = self._hill_value(x_ntc, Vmax_b_i, K_b_i, n_b_i)
                y_at_ntc = A_i + alpha_i * H_a_at_ntc + beta_i * H_b_at_ntc

                # For negbinom, we need y_at_ntc > 0 and y_ntc_i > 0
                # For binomial, we only need y_at_ntc to be valid (y_ntc_i can be any probability)
                if not is_delta and (y_at_ntc <= epsilon or y_ntc_i <= epsilon):
                    return np.nan, np.nan, np.nan

                S_prime = self._additive_hill_first_derivative(
                    x_ntc, alpha_i, Vmax_a_i, K_a_i, n_a_i,
                    beta_i, Vmax_b_i, K_b_i, n_b_i
                )
                S_double_prime = self._additive_hill_second_derivative(
                    x_ntc, alpha_i, Vmax_a_i, K_a_i, n_a_i,
                    beta_i, Vmax_b_i, K_b_i, n_b_i
                )
                S_triple_prime = self._additive_hill_third_derivative(
                    x_ntc, alpha_i, Vmax_a_i, K_a_i, n_a_i,
                    beta_i, Vmax_b_i, K_b_i, n_b_i
                )

                x2 = x_ntc ** 2
                x3 = x_ntc ** 3
                ln2_sq = ln2 ** 2

                if is_delta:
                    # For binomial: compute dp/du (delta_p derivatives in u-space)
                    # where p = S(x) and u = log2(x) - log2(x_ntc), so dx/du = x * ln(2)
                    #
                    # dp/du = ln(2) · x · S'
                    dp_du = ln2 * x_ntc * S_prime

                    # d²p/du² = (ln2)² · x · (S' + x·S'')
                    d2p_du2 = ln2_sq * x_ntc * (S_prime + x_ntc * S_double_prime)

                    # d³p/du³ = (ln2)³ · x · (S' + 3x·S'' + x²·S''')
                    ln2_cubed = ln2_sq * ln2
                    d3p_du3 = ln2_cubed * x_ntc * (S_prime + 3 * x_ntc * S_double_prime + x2 * S_triple_prime)

                    return dp_du, d2p_du2, d3p_du3
                else:
                    # For negbinom: compute dg/du (log2FC derivatives)
                    # dg/du = x * S'(x) / S(x)
                    dg_du = x_ntc * S_prime / y_at_ntc

                    # d²g/du² = ln(2) * [x*S'/S + x²*S''/S - x²*(S'/S)²]
                    term1 = x_ntc * S_prime / y_at_ntc
                    term2 = x2 * S_double_prime / y_at_ntc
                    term3 = x2 * (S_prime / y_at_ntc) ** 2
                    d2g_du2 = ln2 * (term1 + term2 - term3)

                    # d³g/du³ = (ln(2))² * [x*S'/S + 3x²*S''/S - 3x²*(S'/S)²
                    #                      + x³*S'''/S - 3x³*(S'/S)*(S''/S) + 2x³*(S'/S)³]
                    S_ratio = S_prime / y_at_ntc      # S'/S
                    S2_ratio = S_double_prime / y_at_ntc  # S''/S
                    S3_ratio = S_triple_prime / y_at_ntc  # S'''/S

                    t1 = x_ntc * S_ratio              # x*S'/S
                    t2 = 3 * x2 * S2_ratio            # 3x²*S''/S
                    t3 = -3 * x2 * S_ratio ** 2       # -3x²*(S'/S)²
                    t4 = x3 * S3_ratio                # x³*S'''/S
                    t5 = -3 * x3 * S_ratio * S2_ratio # -3x³*(S'/S)*(S''/S)
                    t6 = 2 * x3 * S_ratio ** 3        # 2x³*(S'/S)³
                    d3g_du3 = ln2_sq * (t1 + t2 + t3 + t4 + t5 + t6)

                    return dg_du, d2g_du2, d3g_du3

            for i in range(n_features):
                is_flat_i = (not active_a[i]) and (not active_b[i])
                
                if is_flat_i:
                    y_ntc_i = y_ntc[i] if y_ntc is not None else np.nan
                    # if n==0 for both, Hill(x_ntc)=0.5*Vmax
                    H_a = 0.5 * Vmax_a_median[i]
                    H_b = 0.5 * Vmax_b_median[i]
                    y_at_ntc = A_median[i] + alpha_median[i] * H_a + beta_median[i] * H_b
                    if (y_at_ntc > epsilon) and (y_ntc_i > epsilon):
                        log2fc_at_0[i] = np.log2(y_at_ntc) - np.log2(y_ntc_i)
                    else:
                        log2fc_at_0[i] = np.nan
                    # For binomial: compute delta_p = p(x_ntc) - p_ntc
                    if is_delta and np.isfinite(y_ntc_i):
                        delta_p_at_0[i] = y_at_ntc - y_ntc_i
                    # Derivatives at u0 are zero for flat genes (only stored if compute_derivative_roots)
                    if compute_derivative_roots:
                        dg_du_at_0[i] = 0.0
                        d2g_du2_at_0[i] = 0.0
                        d3g_du3_at_0[i] = 0.0
                        dg_du_at_0_lower[i] = 0.0
                        dg_du_at_0_upper[i] = 0.0
                        d2g_du2_at_0_lower[i] = 0.0
                        d2g_du2_at_0_upper[i] = 0.0
                        d3g_du3_at_0_lower[i] = 0.0
                        d3g_du3_at_0_upper[i] = 0.0
                    continue

                # Get median parameters for this feature.
                # Inactive components (active_a/active_b False) are gated to zero (same
                # criterion as the per-sample CI loop below), so y_at_ntc/log2fc_at_0/
                # delta_p_at_0 never include a phantom contribution from an individually
                # inactive component — consistent with the full/observed range point
                # estimates above.
                alpha_i = 0.0 if not active_a[i] else alpha_median[i]
                beta_i = 0.0 if not active_b[i] else beta_median[i]
                Vmax_a_i = Vmax_a_median[i]
                Vmax_b_i = Vmax_b_median[i]
                K_a_i = K_a_median[i]
                K_b_i = K_b_median[i]
                n_a_i = float(n_a_used[i])
                n_b_i = float(n_b_used[i])
                A_i = A_median[i]
                y_ntc_i = y_ntc[i] if y_ntc is not None else 1.0

                # Compute y(x_ntc) and log2fc_at_u0 for all significant genes (cheap)
                H_a_at_ntc = self._hill_value(x_ntc, Vmax_a_i, K_a_i, n_a_i)
                H_b_at_ntc = self._hill_value(x_ntc, Vmax_b_i, K_b_i, n_b_i)
                y_at_ntc = A_i + alpha_i * H_a_at_ntc + beta_i * H_b_at_ntc

                if is_delta and np.isfinite(y_ntc_i):
                    delta_p_at_0[i] = y_at_ntc - y_ntc_i

                _y_positive = (y_at_ntc > epsilon and y_ntc_i > epsilon)
                # Delta-space derivatives don't need positive y (normal/studentt can be ≤ 0).
                if is_delta or _y_positive:
                    if _y_positive:
                        log2fc_at_0[i] = np.log2(y_at_ntc) - np.log2(y_ntc_i)

                    # Derivatives at u0: only computed when compute_derivative_roots=True
                    if compute_derivative_roots:
                        dg_du, d2g_du2, d3g_du3 = _compute_derivs_at_u0(
                            alpha_i, beta_i, Vmax_a_i, Vmax_b_i, K_a_i, K_b_i, n_a_i, n_b_i, A_i, y_ntc_i
                        )
                        dg_du_at_0[i] = dg_du
                        d2g_du2_at_0[i] = d2g_du2
                        d3g_du3_at_0[i] = d3g_du3

                        # CI from all posterior samples (no cap)
                        if Vmax_a_full.ndim > 1:
                            S = Vmax_a_full.shape[0]
                            sample_dg_du = []
                            sample_d2g_du2 = []
                            sample_d3g_du3 = []

                            for s in range(S):
                                alpha_s = float(alpha_full[s, i] if alpha_full.ndim > 1 else alpha_full[i])
                                beta_s  = float(beta_full[s, i]  if beta_full.ndim > 1 else beta_full[i])
                                Vmax_a_s = Vmax_a_full[s, i]
                                Vmax_b_s = Vmax_b_full[s, i]
                                K_a_s = K_a_full[s, i]
                                K_b_s = K_b_full[s, i]
                                n_a_s = float(n_a_full[s, i])
                                n_b_s = float(n_b_full[s, i])
                                if not active_a[i]:
                                    alpha_s = 0.0
                                if not active_b[i]:
                                    beta_s = 0.0
                                A_s = A_full[s, i] if A_full.ndim > 1 else A_full[i]

                                dg, d2g, d3g = _compute_derivs_at_u0(
                                    alpha_s, beta_s, Vmax_a_s, Vmax_b_s, K_a_s, K_b_s, n_a_s, n_b_s, A_s, y_ntc_i
                                )
                                if not np.isnan(dg):
                                    sample_dg_du.append(dg)
                                if not np.isnan(d2g):
                                    sample_d2g_du2.append(d2g)
                                if not np.isnan(d3g):
                                    sample_d3g_du3.append(d3g)

                            if sample_dg_du:
                                dg_du_at_0_lower[i] = np.quantile(sample_dg_du, 0.025)
                                dg_du_at_0_upper[i] = np.quantile(sample_dg_du, 0.975)
                            if sample_d2g_du2:
                                d2g_du2_at_0_lower[i] = np.quantile(sample_d2g_du2, 0.025)
                                d2g_du2_at_0_upper[i] = np.quantile(sample_d2g_du2, 0.975)
                            if sample_d3g_du3:
                                d3g_du3_at_0_lower[i] = np.quantile(sample_d3g_du3, 0.025)
                                d3g_du3_at_0_upper[i] = np.quantile(sample_d3g_du3, 0.975)
                        else:
                            # No posterior samples, use mean as lower/upper
                            dg_du_at_0_lower[i] = dg_du
                            dg_du_at_0_upper[i] = dg_du
                            d2g_du2_at_0_lower[i] = d2g_du2
                            d2g_du2_at_0_upper[i] = d2g_du2
                            d3g_du3_at_0_lower[i] = d3g_du3
                            d3g_du3_at_0_upper[i] = d3g_du3

            if verbose:
                print(f"  [loop2] total: {time.time() - _t_loop2_start:.1f}s")

            # log2fc_at_u0 is always added (cheap, per-gene scalar) when compute_log2fc_params=True
            # (not for normal/studentt: a log-ratio of values that can be ≤ 0 is meaningless)
            if distribution not in ('normal', 'studentt'):
                data['log2fc_at_u0'] = log2fc_at_0
            if is_delta:
                data[f'{_dn}_at_u0'] = delta_p_at_0

            # Derivative columns only added when compute_derivative_roots=True
            if compute_derivative_roots:
                if is_delta:
                    data[f'd{_dv}_du_at_u0'] = dg_du_at_0
                    data[f'd{_dv}_du_at_u0_lower'] = dg_du_at_0_lower
                    data[f'd{_dv}_du_at_u0_upper'] = dg_du_at_0_upper
                    data[f'd2{_dv}_du2_at_u0'] = d2g_du2_at_0
                    data[f'd2{_dv}_du2_at_u0_lower'] = d2g_du2_at_0_lower
                    data[f'd2{_dv}_du2_at_u0_upper'] = d2g_du2_at_0_upper
                    data[f'd3{_dv}_du3_at_u0'] = d3g_du3_at_0
                    data[f'd3{_dv}_du3_at_u0_lower'] = d3g_du3_at_0_lower
                    data[f'd3{_dv}_du3_at_u0_upper'] = d3g_du3_at_0_upper
                else:
                    data['dg_du_at_u0'] = dg_du_at_0
                    data['dg_du_at_u0_lower'] = dg_du_at_0_lower
                    data['dg_du_at_u0_upper'] = dg_du_at_0_upper
                    data['d2g_du2_at_u0'] = d2g_du2_at_0
                    data['d2g_du2_at_u0_lower'] = d2g_du2_at_0_lower
                    data['d2g_du2_at_u0_upper'] = d2g_du2_at_0_upper
                    data['d3g_du3_at_u0'] = d3g_du3_at_0
                    data['d3g_du3_at_u0_lower'] = d3g_du3_at_0_lower
                    data['d3g_du3_at_u0_upper'] = d3g_du3_at_0_upper

            # EC50 in log2FC space: log2(K) - log2(x_ntc)
            data['EC50_a_log2fc'] = np.log2(np.maximum(K_a_median, epsilon)) - log2_x_ntc
            data['EC50_b_log2fc'] = np.log2(np.maximum(K_b_median, epsilon)) - log2_x_ntc

            # Inflection points in log2FC space
            if compute_inflection:
                def _log2fc_transform(arr):
                    out = np.full(n_features, np.nan)
                    ok = np.isfinite(arr) & (arr > epsilon)
                    out[ok] = np.log2(arr[ok]) - log2_x_ntc
                    return out

                data['inflection_a_log2fc_median'] = _log2fc_transform(data.get('inflection_a_median', np.full(n_features, np.nan)))
                data['inflection_a_log2fc_lower']  = _log2fc_transform(data.get('inflection_a_lower', np.full(n_features, np.nan)))
                data['inflection_a_log2fc_upper']  = _log2fc_transform(data.get('inflection_a_upper', np.full(n_features, np.nan)))

                data['inflection_b_log2fc_median'] = _log2fc_transform(data.get('inflection_b_median', np.full(n_features, np.nan)))
                data['inflection_b_log2fc_lower']  = _log2fc_transform(data.get('inflection_b_lower', np.full(n_features, np.nan)))
                data['inflection_b_log2fc_upper']  = _log2fc_transform(data.get('inflection_b_upper', np.full(n_features, np.nan)))
                            
            # A (baseline) in transformed y-space
            # For negbinom: A_log2fc = log2(A) - log2(y_ntc)
            # For binomial: A_delta_p = A - y_ntc
            if is_delta:
                A_delta_p = A_median - y_ntc
                data[f'A_{_dn}'] = A_delta_p
            else:
                A_log2fc = np.full(n_features, np.nan)
                valid_A = (A_median > epsilon) & (y_ntc > epsilon)
                if np.any(valid_A):
                    A_log2fc[valid_A] = np.log2(A_median[valid_A]) - np.log2(y_ntc[valid_A])
                data['A_log2fc'] = A_log2fc

        return data

    def _add_single_hill_params(
        self, data, posterior, n_features,
        compute_inflection: bool = True,
        compute_derivative_roots: bool = True,
        x_range: Optional[np.ndarray] = None,
        x_obs_min: Optional[float] = None,
        x_obs_max: Optional[float] = None,
        compute_log2fc_params: bool = False,
        compute_lfc_ci: bool = True,
        x_ntc=None,
        y_ntc=None,
        fdr_threshold: float = 0.05,
        verbose: bool = False,
        n_cats_per_feature=None,
    ):
        """
        Add single Hill parameters to data dict.

        Single Hill model: y = A + alpha * Vmax * x^n / (K^n + x^n)

        Parameters stored (with _mean, _lower, _upper suffixes):
        - Vmax_a: Hill amplitude (maximum effect)
        - K_a: Half-max concentration (EC50/IC50)
        - n_a: Hill coefficient (cooperativity, sign determines direction)
        - alpha: Weight/scale factor
        - A: Baseline offset

        Also computes:
        - inflection_a: Inflection point (exists when |n| > 1)
        - full_log2fc: log2(y_max / y_min) over theoretical range
        - observed_log2fc: log2(y_max / y_min) over observed x range
        - Derivative roots (first, second, third) where dy/dx=0, d²y/dx²=0, d³y/dx³=0
        - Log2FC transforms if x_ntc and y_ntc are provided
        """
        # --- shared extraction helpers ---
        def extract_param(name):
            param = posterior[name]
            if isinstance(param, torch.Tensor):
                param = param.cpu().numpy()
            # squeeze [S,1,T] -> [S,T]
            if param.ndim == 3 and param.shape[1] == 1:
                param = param.squeeze(1)
            # average over extra dims if needed (e.g. multinomial categories)
            if param.ndim > 2:
                param = param.mean(axis=tuple(range(2, param.ndim)))

            if param.ndim == 2:  # [S, T]
                median = np.median(param, axis=0)
                lo = np.quantile(param, 0.025, axis=0)
                hi = np.quantile(param, 0.975, axis=0)
            else:                # [T] point
                median = lo = hi = param
            return median, lo, hi

        def extract_param_full(name):
            param = posterior[name]
            if isinstance(param, torch.Tensor):
                param = param.cpu().numpy()
            if param.ndim == 3 and param.shape[1] == 1:
                param = param.squeeze(1)
            if param.ndim > 2:
                param = param.mean(axis=tuple(range(2, param.ndim)))
            return param  # [S,T] or [T]

        def extract_param_abs(name):
            param = posterior[name]
            if isinstance(param, torch.Tensor):
                param = param.cpu().numpy()
            if param.ndim == 3 and param.shape[1] == 1:
                param = param.squeeze(1)
            if param.ndim > 2:
                param = param.mean(axis=tuple(range(2, param.ndim)))

            param_abs = np.abs(param)
            if param_abs.ndim == 2:
                median = np.median(param_abs, axis=0)
                lo = np.quantile(param_abs, 0.025, axis=0)
                hi = np.quantile(param_abs, 0.975, axis=0)
            else:
                median = lo = hi = param_abs
            return median, lo, hi

        def _broadcast(arr):
            arr = np.atleast_1d(arr)
            if arr.size == 1:
                return np.full(n_features, arr.item())
            return arr
    
        # --- core params ---
        Vmax_mean, Vmax_lo, Vmax_hi = extract_param('Vmax_a')
        K_mean,    K_lo,    K_hi    = extract_param('K_a')
        n_mean,    n_lo,    n_hi    = extract_param('n_a')

        # Use raw n means; FDR thresholding controls activity.
        n_used = n_mean
    
        Vmax_full = extract_param_full('Vmax_a')
        K_full    = extract_param_full('K_a')
        n_full    = extract_param_full('n_a')
    
        if 'alpha' in posterior:
            alpha_mean, alpha_lo, alpha_hi = extract_param('alpha')
            alpha_full = extract_param_full('alpha')
            alpha_mean = _broadcast(alpha_mean); alpha_lo = _broadcast(alpha_lo); alpha_hi = _broadcast(alpha_hi)
            if alpha_full.ndim == 1:
                alpha_full = alpha_full.reshape(-1, 1)
            if alpha_full.shape[-1] == 1:
                alpha_full = np.broadcast_to(alpha_full, (alpha_full.shape[0], n_features)).copy()
        else:
            alpha_mean = np.ones(n_features); alpha_lo = np.ones(n_features); alpha_hi = np.ones(n_features)
            alpha_full = np.ones((1, n_features))
    
        if 'A' in posterior:
            A_mean, A_lo, A_hi = extract_param('A')
            A_full = extract_param_full('A')
            A_mean = _broadcast(A_mean); A_lo = _broadcast(A_lo); A_hi = _broadcast(A_hi)
            if A_full.ndim == 1:
                A_full = A_full.reshape(-1, 1)
            if A_full.shape[-1] == 1:
                A_full = np.broadcast_to(A_full, (A_full.shape[0], n_features)).copy()
        else:
            A_mean = np.zeros(n_features); A_lo = np.zeros(n_features); A_hi = np.zeros(n_features)
            A_full = np.zeros((1, n_features))

        
        data['Vmax_a_median'] = Vmax_mean
        data['Vmax_a_lower'] = Vmax_lo
        data['Vmax_a_upper'] = Vmax_hi
        data['K_a_median'] = K_mean
        data['K_a_lower'] = K_lo
        data['K_a_upper'] = K_hi
        data['n_a_median'] = n_mean
        data['n_a_lower'] = n_lo
        data['n_a_upper'] = n_hi
        data['alpha_median'] = alpha_mean
        data['alpha_lower'] = alpha_lo
        data['alpha_upper'] = alpha_hi
        data['A_median'] = A_mean
        data['A_lower'] = A_lo
        data['A_upper'] = A_hi

        # Multinomial: export per-category A, Vmax_a, K_a, n_a, alpha for simulation.
        # These parallel the per-category alpha/beta columns already in _add_additive_hill_params.
        distribution = data.get('distribution', 'negbinom')
        if distribution == 'multinomial':
            def _extract_single_cat_param(name):
                """Return raw numpy [S, T, K-1] (or [S, T, K] for A) for a per-category parameter."""
                if name not in posterior:
                    return None
                p = posterior[name]
                if isinstance(p, torch.Tensor):
                    p = p.cpu().numpy()
                if p.ndim == 4 and p.shape[1] == 1:
                    p = p.squeeze(1)
                if p.ndim == 3 and p.shape[1] == n_features:
                    return p
                return None

            # A: shape [S, T, K] — export K-1 fitted categories and residual
            A_raw_sh = _extract_single_cat_param('A')
            if A_raw_sh is not None:
                # A holds logits: A_cat{k}_* / A_K_* are softmax(A) probabilities,
                # A_logit_* the raw logits.
                _export_multinomial_A(data, A_raw_sh, n_cats_per_feature)

            # Vmax_a, K_a, n_a, alpha: shape [S, T, K-1]
            for hill_param in ['Vmax_a', 'K_a', 'n_a', 'alpha']:
                cat_arr = _extract_single_cat_param(hill_param)
                if cat_arr is not None:
                    n_cats = cat_arr.shape[2]
                    for k in range(n_cats):
                        ck = cat_arr[:, :, k]
                        data[f'{hill_param}_cat{k}_median'] = np.median(ck, axis=0)
                        data[f'{hill_param}_cat{k}_lower'] = np.quantile(ck, 0.025, axis=0)
                        data[f'{hill_param}_cat{k}_upper'] = np.quantile(ck, 0.975, axis=0)

        # y-space for range/baseline columns: difference (y - y_ntc) for binomial and
        # normal/studentt, log2FC for negbinom (same convention as additive_hill).
        _sh_dist = data.get('distribution', 'negbinom')
        _sh_is_delta = _sh_dist in ('binomial', 'normal', 'studentt')
        _sh_y = ('delta_p' if _sh_dist == 'binomial'
                 else 'delta' if _sh_is_delta else 'log2fc')

        # Compute product-based FDR for single_hill: P(alpha * Vmax / A > epsilon)
        _ACTIVITY_EPSILON = 0.01
        _pa_mn = (_multinomial_p_any_active(posterior, 'alpha', 'Vmax_a', n_features,
                                            n_cats_per_feature, _ACTIVITY_EPSILON)
                  if _sh_dist == 'multinomial' else None)
        if _pa_mn is not None:
            # alpha_full / A_full are averaged over categories (A a mean logit):
            # per-category test instead, active if any real category is active.
            p_active = _pa_mn
        elif (_sh_dist != 'multinomial' and alpha_full.ndim >= 2
              and Vmax_full.ndim >= 2 and A_full.ndim >= 2):
            _ratio = alpha_full * Vmax_full / _activity_scale(posterior, _sh_dist, A_full)
            p_active = (_ratio > _ACTIVITY_EPSILON).mean(axis=0)
        else:
            p_active = alpha_mean.copy()
        p_active = np.asarray(p_active, dtype=float).ravel()
        _lfdr = 1.0 - p_active
        _ord = np.argsort(_lfdr)
        _cumfdr = np.cumsum(_lfdr[_ord]) / (np.arange(n_features, dtype=float) + 1.0)
        _qsorted = np.minimum.accumulate(_cumfdr[::-1])[::-1]
        q_active = np.empty(n_features, dtype=float); q_active[_ord] = _qsorted
        q_active = np.where(p_active < 1e-9, 1.0, q_active)

        # --- inflection of the Hill component ---
        if compute_inflection:
            n_abs_mean, n_abs_lo, n_abs_hi = extract_param_abs('n_a')
            
            infl_mean = self._compute_hill_inflection(n_abs_mean, K_mean)
            infl_lo   = self._compute_hill_inflection(n_abs_lo,   K_lo)
            infl_hi   = self._compute_hill_inflection(n_abs_hi,   K_hi)
            
            # (optional) store |n| summaries too
            data['n_a_abs_median'] = n_abs_mean
            data['n_a_abs_lower'] = n_abs_lo
            data['n_a_abs_upper'] = n_abs_hi
            data['inflection_a_median'] = infl_mean
            data['inflection_a_lower'] = infl_lo
            data['inflection_a_upper'] = infl_hi
    
        # --- full log2FC range for y = A + alpha*Hill ---
        if compute_log2fc_params:
            _S_val = Vmax_full.shape[0] if Vmax_full.ndim == 2 else 1
            if verbose:
                _n_sig = int(np.sum(q_active < fdr_threshold))
                print(f"  [single_hill] {n_features} features  {_n_sig} FDR-sig  {_S_val} samples")
            _t_sh = time.time()
            eps = 1e-10

            # mean version using n_used, with correct n==0 limits (Hill == 0.5*V everywhere)
            n_u = np.asarray(n_used, dtype=float)

            hill0 = np.where(
                np.abs(n_u) < 1e-15,
                0.5 * Vmax_mean,
                np.where(n_u < 0, Vmax_mean, 0.0)
            )
            hillinf = np.where(
                np.abs(n_u) < 1e-15,
                0.5 * Vmax_mean,
                np.where(n_u < 0, 0.0, Vmax_mean)
            )

            fdr_inactive = q_active >= fdr_threshold
            if _sh_is_delta:
                # Difference space (binomial / normal / studentt): |y(inf) - y(0)|,
                # no positivity floor (normal/studentt values can be <= 0).
                y0 = A_mean + alpha_mean * hill0
                yinf = A_mean + alpha_mean * hillinf
                range_vals = np.abs(yinf - y0)
            else:
                y0 = np.maximum(A_mean + alpha_mean * hill0, eps)
                yinf = np.maximum(A_mean + alpha_mean * hillinf, eps)
                range_vals = np.log2(np.maximum(y0, yinf) / np.minimum(y0, yinf))
            data[f'full_{_sh_y}_median'] = np.where(fdr_inactive, 0.0, range_vals)

            # CI from posterior samples (coherent; use all available samples)
            if Vmax_full.ndim == 2 and compute_lfc_ci:
                S = Vmax_full.shape[0]
                lo = np.full(n_features, np.nan)
                hi = np.full(n_features, np.nan)

                for i in range(n_features):
                    vals = []
                    for s in range(S):
                        V_s = float(Vmax_full[s, i])
                        K_s = float(K_full[s, i])
                        a_s = float(alpha_full[s, i]) if alpha_full.ndim == 2 else float(alpha_full[i])
                        A_s = float(A_full[s, i]) if A_full.ndim == 2 else float(A_full[i])
                        n_s = float(n_full[s, i])
                        # Gate inactive component via FDR (zero alpha, not n)
                        if q_active[i] >= fdr_threshold:
                            a_s = 0.0
        
                        # boundaries for single hill
                        if abs(n_s) < 1e-15:
                            # constant hill = 0.5*V everywhere -> no boundary range
                            y0_s = A_s + a_s * 0.5 * V_s
                            yinf_s = y0_s
                        else:
                            h0 = V_s if n_s < 0 else 0.0
                            hinf = 0.0 if n_s < 0 else V_s
                            y0_s = A_s + a_s * h0
                            yinf_s = A_s + a_s * hinf

                        if _sh_is_delta:
                            vals.append(abs(yinf_s - y0_s))
                        else:
                            y0_s, yinf_s = max(y0_s, eps), max(yinf_s, eps)
                            vals.append(np.log2(max(y0_s, yinf_s) / min(y0_s, yinf_s)))
        
                    if vals:
                        lo[i] = np.quantile(vals, 0.025)
                        hi[i] = np.quantile(vals, 0.975)
        
                data[f'full_{_sh_y}_lower'] = lo
                data[f'full_{_sh_y}_upper'] = hi
            else:
                data[f'full_{_sh_y}_lower'] = data[f'full_{_sh_y}_median']
                data[f'full_{_sh_y}_upper'] = data[f'full_{_sh_y}_median']

            if verbose:
                print(f"    full_log2fc (median + CI):  {time.time() - _t_sh:.1f}s")
                _t_sh = time.time()

        # --- observed log2FC over observed x-range (gated by compute_log2fc_params) ---
        if compute_log2fc_params:
            if (x_obs_min is not None) and (x_obs_max is not None) and np.isfinite(x_obs_min) and np.isfinite(x_obs_max):
                obs = []
                _obs_fn = (self._compute_observed_delta_p_fitted if _sh_is_delta
                           else self._compute_observed_log2fc_fitted)
                for i in range(n_features):
                    obs.append(
                        _obs_fn(
                            A_mean[i], alpha_mean[i], Vmax_mean[i], 0.0, 0.0,
                            K_mean[i], n_used[i], 1.0, 1.0,
                            float(x_obs_min), float(x_obs_max)
                        )
                    )
                data[f'observed_{_sh_y}'] = obs

            if (x_obs_min is not None) and (x_obs_max is not None) and (Vmax_full.ndim == 2) and compute_lfc_ci:
                eps = 1e-10
                x0 = float(max(x_obs_min, eps))
                x1 = float(max(x_obs_max, eps))

                lo = np.full(n_features, np.nan)
                hi = np.full(n_features, np.nan)

                S = Vmax_full.shape[0]

                for i in range(n_features):
                    if q_active[i] >= fdr_threshold:
                        lo[i] = 0.0
                        hi[i] = 0.0
                        continue

                    vals = []
                    for s in range(S):
                        V_s = float(Vmax_full[s, i])
                        K_s = float(K_full[s, i])
                        a_s = float(alpha_full[s, i])
                        A_s = float(A_full[s, i])
                        n_s = float(n_full[s, i])

                        def y_at(x):
                            H = self._hill_value(x, V_s, K_s, n_s)
                            return A_s + a_s * H

                        if _sh_is_delta:
                            vals.append(abs(y_at(x1) - y_at(x0)))
                        else:
                            y0 = max(y_at(x0), eps)
                            y1 = max(y_at(x1), eps)
                            vals.append(np.log2(max(y0, y1) / min(y0, y1)))

                    lo[i] = np.quantile(vals, 0.025)
                    hi[i] = np.quantile(vals, 0.975)

                data[f'observed_{_sh_y}_lower'] = lo
                data[f'observed_{_sh_y}_upper'] = hi
            else:
                data[f'observed_{_sh_y}_lower'] = data.get(f'observed_{_sh_y}', np.full(n_features, np.nan))
                data[f'observed_{_sh_y}_upper'] = data.get(f'observed_{_sh_y}', np.full(n_features, np.nan))

            if verbose:
                print(f"    observed_log2fc (mean + CI): {time.time() - _t_sh:.1f}s")

        # --- derivative roots over x_range ---
        if compute_derivative_roots and (x_range is not None):
            first_roots = []
            second_roots = []
            third_roots = []
            n_first = []
            n_second = []
            n_third = []
    
            for i in range(n_features):
                if q_active[i] >= fdr_threshold:
                    # FDR-inactive: skip expensive root-finding, emit empty roots
                    first_roots.append([]); second_roots.append([]); third_roots.append([])
                    n_first.append(0); n_second.append(0); n_third.append(0)
                    continue
                r1, r2, r3 = self._single_hill_derivative_roots(
                    alpha=float(alpha_mean[i]),
                    Vmax=float(Vmax_mean[i]),
                    K=float(K_mean[i]),
                    n=float(n_used[i]),
                    x_range=x_range,
                    compute_third=True
                )
                first_roots.append(r1); second_roots.append(r2); third_roots.append(r3)
                n_first.append(len(r1)); n_second.append(len(r2)); n_third.append(len(r3))
    
            data['n_first_deriv_roots'] = n_first
            data['n_second_deriv_roots'] = n_second
            data['n_third_deriv_roots'] = n_third
            data['first_deriv_roots_median'] = [';'.join([f'{r:.4f}' for r in rr]) if rr else np.nan for rr in first_roots]
            data['second_deriv_roots_median'] = [';'.join([f'{r:.4f}' for r in rr]) if rr else np.nan for rr in second_roots]
            data['third_deriv_roots_median']  = [';'.join([f'{r:.4f}' for r in rr]) if rr else np.nan for rr in third_roots]

        # --- log2FC transforms ---
        if compute_log2fc_params and (x_ntc is not None) and (y_ntc is not None):
            eps = 1e-10
            log2_x_ntc = np.log2(max(float(x_ntc), eps))
            data['K_a_log2fc'] = np.log2(np.maximum(K_mean, eps)) - log2_x_ntc
    
            if compute_inflection:
                eps = 1e-10
                infl_mean = data.get('inflection_a_median', np.full(n_features, np.nan))
                infl_lo   = data.get('inflection_a_lower', np.full(n_features, np.nan))
                infl_hi   = data.get('inflection_a_upper', np.full(n_features, np.nan))

                def _log2fc(arr):
                    out = np.full(n_features, np.nan)
                    ok = np.isfinite(arr) & (arr > eps)
                    out[ok] = np.log2(arr[ok]) - log2_x_ntc
                    return out

                data['inflection_a_log2fc_median'] = _log2fc(infl_mean)
                data['inflection_a_log2fc_lower']  = _log2fc(infl_lo)
                data['inflection_a_log2fc_upper']  = _log2fc(infl_hi)

    
            y_ntc_arr = np.asarray(y_ntc, dtype=float)
            if _sh_is_delta:
                data[f'A_{_sh_y}'] = A_mean - y_ntc_arr
            else:
                outA = np.full(n_features, np.nan)
                okA = (A_mean > eps) & (y_ntc_arr > eps)
                outA[okA] = np.log2(A_mean[okA]) - np.log2(y_ntc_arr[okA])
                data['A_log2fc'] = outA

    
            # Also roots in log2FC x-space, if present:
            if compute_derivative_roots and (x_range is not None) and ('first_deriv_roots_median' in data):
                first_log = []
                second_log = []
                third_log = []
                for i in range(n_features):
                    # Parse from stored strings to avoid recomputing
                    def _parse(s):
                        """Parse root string, handling np.nan and empty strings."""
                        if s is None or (isinstance(s, float) and np.isnan(s)):
                            return []
                        if isinstance(s, str) and s.strip() == '':
                            return []
                        return [float(x) for x in str(s).split(';') if x != '']

                    r1 = _parse(data['first_deriv_roots_median'][i])
                    r2 = _parse(data['second_deriv_roots_median'][i])
                    r3 = _parse(data['third_deriv_roots_median'][i])

                    # Use np.nan for empty roots (consistent with additive_hill)
                    first_log.append(';'.join([f'{(np.log2(max(r, eps)) - log2_x_ntc):.4f}' for r in r1]) if r1 else np.nan)
                    second_log.append(';'.join([f'{(np.log2(max(r, eps)) - log2_x_ntc):.4f}' for r in r2]) if r2 else np.nan)
                    third_log.append(';'.join([f'{(np.log2(max(r, eps)) - log2_x_ntc):.4f}' for r in r3]) if r3 else np.nan)
                data['first_deriv_roots_log2fc_median'] = first_log
                data['second_deriv_roots_log2fc_median'] = second_log
                data['third_deriv_roots_log2fc_median'] = third_log
    
        return data

    def _compute_hill_inflection(self, n, K, epsilon=1e-12):
        """
        Inflection point of Hill: Vmax * x^n / (K^n + x^n) (+ A)
    
        Exists iff |n| > 1.
    
        x_inflection = K * ((|n| - 1)/(|n| + 1))^(1/|n|)
        """
        n = np.asarray(n, dtype=float)
        K = np.asarray(K, dtype=float)
    
        nabs = np.abs(n)
        out = np.full(np.broadcast(n, K).shape, np.nan, dtype=float)
    
        valid = (nabs > 1) & np.isfinite(nabs) & np.isfinite(K) & (K > epsilon)
        if np.any(valid):
            ratio = (nabs[valid] - 1.0) / (nabs[valid] + 1.0)   # in (0,1)
            out[valid] = K[valid] * (ratio ** (1.0 / nabs[valid]))
        return out

    # ========================================================================
    # Derivative and Root Finding Methods (for Additive Hill)
    # ========================================================================

    def _exp_clip(self, z):
        # double precision exp overflow ~ 709; underflow ~ -745 is safe to clip
        return np.exp(np.clip(z, -745.0, 709.0))
    
    def _hill_first_derivative(self, x, Vmax, K, n, epsilon=1e-12):
        """
        d/dx [V * x^n / (K^n + x^n)] = (K^n * V * n * x^(n-1)) / (K^n + x^n)^2
        Stable for tiny x and/or negative n.
        """
        n = float(n)
        if abs(n) < 1e-15:
            return np.zeros_like(np.asarray(x, dtype=float))

        x = np.asarray(x, dtype=float)
        K = float(K); Vmax = float(Vmax); n = float(n)
    
        x_safe = np.maximum(x, epsilon)
        K_safe = max(K, epsilon)
    
        logx = np.log(x_safe)
        logK = np.log(K_safe)
    
        K_n   = self._exp_clip(n * logK)
        x_n   = self._exp_clip(n * logx)
        x_nm1 = self._exp_clip((n - 1.0) * logx)
    
        denom = (K_n + x_n) ** 2
        with np.errstate(over='ignore', under='ignore', invalid='ignore', divide='ignore'):
            out = (K_n * Vmax * n * x_nm1) / denom
    
        return np.where(np.isfinite(out), out, np.nan)
    
    def _hill_second_derivative(self, x, Vmax, K, n, epsilon=1e-12):
        """
        d²/dx² [V * x^n / (K^n + x^n)]
        = -(K^n * V * n * x^(n-2) * ((n+1)*x^n - K^n*(n-1))) / (K^n + x^n)^3
        Stable for tiny x and/or negative n.
        """
        n = float(n)
        if abs(n) < 1e-15:
            return np.zeros_like(np.asarray(x, dtype=float))

        x = np.asarray(x, dtype=float)
        K = float(K); Vmax = float(Vmax); n = float(n)
    
        x_safe = np.maximum(x, epsilon)
        K_safe = max(K, epsilon)
    
        logx = np.log(x_safe)
        logK = np.log(K_safe)
    
        K_n   = self._exp_clip(n * logK)
        x_n   = self._exp_clip(n * logx)
        x_nm2 = self._exp_clip((n - 2.0) * logx)
    
        denom = (K_n + x_n) ** 3
        inner = (n + 1.0) * x_n - K_n * (n - 1.0)
    
        with np.errstate(over='ignore', under='ignore', invalid='ignore', divide='ignore'):
            out = -(K_n * Vmax * n * x_nm2 * inner) / denom
    
        return np.where(np.isfinite(out), out, np.nan)

    def _additive_hill_first_derivative(self, x, alpha, Vmax_a, K_a, n_a,
                                         beta, Vmax_b, K_b, n_b, epsilon=1e-12):
        """
        First derivative of additive Hill: dy/dx = alpha * dHill_a/dx + beta * dHill_b/dx
        """
        d_a = self._hill_first_derivative(x, Vmax_a, K_a, n_a, epsilon)
        d_b = self._hill_first_derivative(x, Vmax_b, K_b, n_b, epsilon)
        return alpha * d_a + beta * d_b

    def _additive_hill_second_derivative(self, x, alpha, Vmax_a, K_a, n_a,
                                          beta, Vmax_b, K_b, n_b, epsilon=1e-6):
        """
        Second derivative of additive Hill: d²y/dx² = alpha * d²Hill_a/dx² + beta * d²Hill_b/dx²
        """
        d2_a = self._hill_second_derivative(x, Vmax_a, K_a, n_a, epsilon)
        d2_b = self._hill_second_derivative(x, Vmax_b, K_b, n_b, epsilon)
        return alpha * d2_a + beta * d2_b

    def _hill_third_derivative(self, x, Vmax, K, n, epsilon=1e-12):
        """
        Numerically-stable third derivative of:
            f(x) = V * x^n / (K^n + x^n)
    
        Uses log-space exponentiation to avoid overflow/underflow.
        Returns NaN where the expression is numerically non-finite.
        """
        n = float(n)
        if abs(n) < 1e-15:
            return np.zeros_like(np.asarray(x, dtype=float))

        x = np.asarray(x, dtype=float)
        K = float(K)
        Vmax = float(Vmax)
        n = float(n)
    
        # Keep positivity, but use a *much smaller* epsilon so you don't flatten a wide region near 0.
        x_safe = np.maximum(x, epsilon)
        K_safe = max(K, epsilon)
    
        logx = np.log(x_safe)
        logK = np.log(K_safe)
    
        # helper: exp with clipping to avoid overflow
        # double precision exp overflows around ~709
        def exp_clip(z):
            return np.exp(np.clip(z, -745.0, 709.0))
    
        # powers in log-space
        x_n   = exp_clip(n * logx)
        x_2n  = exp_clip((2.0 * n) * logx)
        x_nm3 = exp_clip((n - 3.0) * logx)
    
        K_n   = exp_clip(n * logK)
        K_2n  = exp_clip((2.0 * n) * logK)
    
        denom = (K_n + x_n) ** 4
    
        term1 = (n**2 + 3.0*n + 2.0) * x_2n
        term2 = 4.0 * K_n * (1.0 - n**2) * x_n
        term3 = K_2n * (n**2 - 3.0*n + 2.0)
    
        numer = K_n * Vmax * n * x_nm3 * (term1 + term2 + term3)
    
        with np.errstate(over='ignore', under='ignore', invalid='ignore', divide='ignore'):
            out = numer / denom
    
        # Do NOT turn inf into 0; that creates fake roots.
        out = np.where(np.isfinite(out), out, np.nan)
        return out

    def _additive_hill_third_derivative(self, x, alpha, Vmax_a, K_a, n_a,
                                         beta, Vmax_b, K_b, n_b, epsilon=1e-12):
        """
        Third derivative of additive Hill: d³y/dx³ = alpha * d³Hill_a/dx³ + beta * d³Hill_b/dx³
        """
        d3_a = self._hill_third_derivative(x, Vmax_a, K_a, n_a, epsilon)
        d3_b = self._hill_third_derivative(x, Vmax_b, K_b, n_b, epsilon)
        return alpha * d3_a + beta * d3_b

    def _dedup_roots_log2(self, roots, tol_log2=1e-3):
        """
        Deduplicate roots by proximity in log2(x).
        tol_log2=1e-3 means ~0.1% multiplicative tolerance.
        """
        if not roots:
            return []
        roots = np.array([r for r in roots if np.isfinite(r) and r > 0], dtype=float)
        if roots.size == 0:
            return []
        roots.sort()
        out = [roots[0]]
        last = roots[0]
        for r in roots[1:]:
            if abs(np.log2(r) - np.log2(last)) > tol_log2:
                out.append(r)
                last = r
        return out
        
    def _find_roots_empirical( 
        self, 
        func, 
        x_range: np.ndarray, 
        tol_log2_dedup: float = 1e-3, 
        # baseline “zero” settings 
        zero_atol: float = 1e-12, 
        zero_rtol: float = 1e-9, 
        # new: noise floor multiplier (helps for flat curves) 
        noise_mult: float = 5.0, 
        # new: require endpoints to exceed thr_hi (hysteresis) 
        hysteresis: float = 2.0, 
        # new: validate found root by probing around it in log2 space 
        validate: bool = True, 
        validate_dlog2: float = 2e-3, # ~0.14% multiplicative 
    ): 
        y_vals = np.asarray(func(x_range), dtype=float) 
        x_vals = np.asarray(x_range, dtype=float) 
        
        finite = np.isfinite(y_vals) & np.isfinite(x_vals) 
        if finite.sum() < 2: 
            return [] 
        
        y = y_vals[finite] 
        x = x_vals[finite] 
        
        # global scale 
        scale = np.nanmax(np.abs(y)) 
        if not np.isfinite(scale) or scale == 0.0: 
            return [] 
        
        # estimate a numerical noise floor from local variation 
        # (MAD of first differences is a decent proxy for “flat + jitter”) 
        dy = np.diff(y) 
        dy = dy[np.isfinite(dy)] 
        if dy.size > 0:
            mad = np.median(np.abs(dy - np.median(dy))) 
            noise = 1.4826 * mad 
        else: 
            noise = 0.0 
        
        thr = max(zero_atol, zero_rtol * scale, noise_mult * noise)
        thr_hi = hysteresis * thr 
        
        # If everything is within the deadband, treat as “no roots” 
        if np.all(np.abs(y) <= thr): 
            return [] 
        
        # deadband snap
        y0 = y.copy() 
        y0[np.abs(y0) <= thr] = 0.0 
        s = np.sign(y0) 
        
        roots = [] 
        
        # helper for validation 
        def _ok_root(r): 
            if not validate: 
                return True 
            if (not np.isfinite(r)) or (r <= 0): 
                return False 
            
            # probe multiplicatively around r: r * 2^(±dlog2) 
            rL = r * (2.0 ** (-validate_dlog2)) 
            rR = r * (2.0 ** ( validate_dlog2)) 
            
            try: 
                f0 = float(np.asarray(func(np.array([r]))).ravel()[0]) 
                fL = float(np.asarray(func(np.array([rL]))).ravel()[0]) 
                fR = float(np.asarray(func(np.array([rR]))).ravel()[0]) 
            except Exception: 
                return False 
            
            if not (np.isfinite(f0) and np.isfinite(fL) and np.isfinite(fR)): 
                return False 
            
            # require a *real* crossing: opposite signs on the two sides, 
            # and at least one side has magnitude above the stronger threshold 
            if fL == 0.0 or fR == 0.0: 
                return False 
            if (fL * fR) >= 0.0: 
                return False 
            if (abs(fL) < thr_hi) and (abs(fR) < thr_hi): 
                return False 
            
            # avoid “flat root” where everything is ~0
            if abs(f0) < thr and (abs(fL) < thr_hi) and (abs(fR) < thr_hi):
                return False 
            
            return True

        for i in range(len(s) - 1): 
            # skip if either endpoint is inside the deadband (prevents “zero-touch” roots) 
            if s[i] == 0 or s[i + 1] == 0: 
                continue 
            
            # hysteresis: insist endpoints are not just barely outside thr 
            if (abs(y[i]) < thr_hi) or (abs(y[i + 1]) < thr_hi): 
                continue 
            
            if s[i] != s[i + 1]: 
                xL = float(x[i]) 
                xR = float(x[i + 1]) 
                
                try: 
                    root = brentq(lambda z: float(np.asarray(func(np.array([z]))).ravel()[0]), xL, xR) 
                except Exception: 
                    # fallback linear interpolation 
                    yL = float(y[i]) 
                    yR = float(y[i + 1]) 
                    t = abs(yL) / (abs(yL) + abs(yR)) 
                    root = float(xL + t * (xR - xL)) 
                    
                if _ok_root(root): 
                    roots.append(float(root)) 
                
        return self._dedup_roots_log2(roots, tol_log2=tol_log2_dedup)

    def _find_roots_empirical_loose(
        self,
        func,
        x_range: np.ndarray,
        tol_log2_dedup: float = 1e-3,
        zero_atol: float = 1e-12,
        zero_rtol: float = 1e-9,
        include_near_zero_minima: bool = True,   # capture “touching” roots
    ):
        """
        Permissive empirical root finder:
          - finds sign-change roots (brentq)
          - optionally also returns local minima of |f| that are very close to zero
            (captures tangent roots where sign doesn't flip)
        """
        x = np.asarray(x_range, dtype=float)
        y = np.asarray(func(x), dtype=float)
    
        finite = np.isfinite(x) & np.isfinite(y)
        if finite.sum() < 3:
            return []
    
        x = x[finite]
        y = y[finite]
    
        scale = np.nanmax(np.abs(y))
        if not np.isfinite(scale) or scale == 0.0:
            return []
    
        thr = max(zero_atol, zero_rtol * scale)
    
        # ---------- 1) sign-change roots (DO NOT skip near-zero endpoints) ----------
        # snap tiny values to 0 only for sign bookkeeping
        y_snap = y.copy()
        y_snap[np.abs(y_snap) <= thr] = 0.0
        s = np.sign(y_snap)
    
        roots = []
    
        # to avoid missing crossings through long near-zero stretches, hop between
        # the nearest non-zero sign points.
        nz = np.where(s != 0)[0]
        if nz.size >= 2:
            for a, b in zip(nz[:-1], nz[1:]):
                if s[a] == s[b]:
                    continue
                xL, xR = float(x[a]), float(x[b])
                try:
                    root = brentq(lambda z: float(np.asarray(func(np.array([z]))).ravel()[0]), xL, xR)
                except Exception:
                    # fallback: linear interpolation
                    yL = float(y[a]); yR = float(y[b])
                    t = abs(yL) / (abs(yL) + abs(yR))
                    root = xL + t * (xR - xL)
                if np.isfinite(root) and root > 0:
                    roots.append(float(root))
    
        # ---------- 2) tangent “touching” roots (local minima of |y| near 0) ----------
        if include_near_zero_minima and y.size >= 3:
            ay = np.abs(y)
            # local minima indices of |y|
            mins = np.where((ay[1:-1] <= ay[:-2]) & (ay[1:-1] <= ay[2:]))[0] + 1
            for i in mins:
                if ay[i] <= thr:
                    roots.append(float(x[i]))
    
        return self._dedup_roots_log2(roots, tol_log2=tol_log2_dedup)

    
    def _classify_additive_hill(self, alpha, alpha_lower, alpha_upper,
                                 beta, beta_lower, beta_upper,
                                 n_a, n_a_lower, n_a_upper,
                                 n_b, n_b_lower, n_b_upper,
                                 first_deriv_roots: List[float],
                                 second_deriv_roots: List[float],
                                 x_range: np.ndarray,
                                 Vmax_a, K_a, Vmax_b, K_b,
                                 x_ntc: float = None,
                                 p_active_a: float = None,
                                 p_active_b: float = None,
                                 fdr_threshold: float = 0.05) -> str:
        """
        Classify additive Hill function into categories based on dependency masks.

        Classification Logic:
        - dep_mask_a: Component A is active — Bayesian q-value < fdr_threshold (default 0.05)
          AND n_a's 95% CI excludes 0, where q-value is derived from
          P(alpha*Vmax_a/A > epsilon) pooled over both components.
          Note: p_active_a is actually the q-value passed from _add_additive_hill_params_individual.
          The n_a CI-exclusion guard matches the criterion used for `is_dependent`/`fit_type`
          (see the `active_a`/`active_b` computation above): without it, a component can be
          "significant" purely because alpha/beta absorbed a constant offset while n_a/n_b ≈ 0
          (flat Hill, unidentified K) -- the same degenerate case is_dependent guards against.
          Falls back to CI-based check on alpha/beta (instead of the q-value) if
          p_active_a/p_active_b not provided.
        - dep_mask_b: Component B is active — same as dep_mask_a for n_b/beta.
        - dep_mask: Either component is active

        Categories:
        - 'single_positive': Only one component active, with positive n (increasing)
            Formula: (~(dep_mask_a & dep_mask_b) & dep_mask) & (n >= 0 for active component)
        - 'single_negative': Only one component active, with negative n (decreasing)
            Formula: (~(dep_mask_a & dep_mask_b) & dep_mask) & (n <= 0 for active component)
        - 'additive_positive': Both components active, both with positive n
            Formula: (dep_mask_a & dep_mask_b) & (n_a >= 0) & (n_b >= 0)
        - 'additive_negative': Both components active, both with negative n
            Formula: (dep_mask_a & dep_mask_b) & (n_a <= 0) & (n_b <= 0)
        - 'non_monotonic_min': Both active, opposite signs, local minimum at nearest extremum to x_ntc
            (where S'=0, checked via S'' > 0 at that point)
        - 'non_monotonic_max': Both active, opposite signs, local maximum at nearest extremum to x_ntc
            (where S'=0, checked via S'' < 0 at that point)
        """
        # Define dependency masks using Bayesian q-value < fdr_threshold AND n's CI
        # excluding 0 when q-values are available (p_active_a/b are actually q-values
        # passed from _add_additive_hill_params_individual), falling back to a pure
        # CI-based check on alpha/beta otherwise. This mirrors exactly the
        # active_a/active_b criterion used for is_dependent/fit_type above, so
        # dep_mask (and therefore whether classification == 'flat') is consistent
        # with is_dependent: a component can no longer be classified as active from
        # q-value alone while its Hill exponent is unidentified (CI includes 0).
        n_a_active = not (n_a_lower <= 0 <= n_a_upper)
        n_b_active = not (n_b_lower <= 0 <= n_b_upper)

        if p_active_a is not None:
            dep_mask_a = (p_active_a < fdr_threshold) and n_a_active
        else:
            alpha_active = not (alpha_lower <= 0 <= alpha_upper)
            dep_mask_a   = alpha_active and n_a_active

        if p_active_b is not None:
            dep_mask_b = (p_active_b < fdr_threshold) and n_b_active
        else:
            beta_active = not (beta_lower <= 0 <= beta_upper)
            dep_mask_b  = beta_active and n_b_active
        dep_mask = dep_mask_a or dep_mask_b  # At least one component active

        # Check if both components are active
        both_active = dep_mask_a and dep_mask_b
        single_active = dep_mask and not both_active

        # Determine signs of Hill coefficients for active components
        # Use mean values for classification
        if single_active:
            # Only one component is active
            if dep_mask_a:
                # Only component A is active
                if n_a >= 0:
                    return 'single_positive'
                else:
                    return 'single_negative'
            else:
                # Only component B is active
                if n_b >= 0:
                    return 'single_positive'
                else:
                    return 'single_negative'

        if both_active:
            # Both components are active - check if same or opposite signs
            same_sign = (n_a * n_b) >= 0  # Both positive or both negative

            if same_sign:
                # Additive: both increasing or both decreasing
                if n_a >= 0 and n_b >= 0:
                    return 'additive_positive'
                else:
                    return 'additive_negative'
            else:
                # Non-monotonic: opposite signs of n
                # Determine min vs max based on second derivative at the extremum
                # (where first derivative = 0)
                # S''(x_extremum) > 0 → concave up → local minimum
                # S''(x_extremum) < 0 → concave down → local maximum
                #
                # If multiple extrema, pick the one closest to x_ntc (u=0)

                if len(first_deriv_roots) > 0:
                    # Find the extremum closest to x_ntc
                    if x_ntc is not None and x_ntc > 0:
                        # Find root closest to x_ntc
                        distances = [abs(np.log2(r) - np.log2(x_ntc)) for r in first_deriv_roots if r > 0]
                        if distances:
                            closest_idx = np.argmin(distances)
                            x_extremum = first_deriv_roots[closest_idx]
                        else:
                            x_extremum = first_deriv_roots[0]
                    else:
                        x_extremum = first_deriv_roots[0]

                    # Check curvature at the extremum
                    d2_extremum = self._additive_hill_second_derivative(
                        x_extremum, alpha, Vmax_a, K_a, n_a, beta, Vmax_b, K_b, n_b
                    )
                    if d2_extremum > 0:
                        return 'non_monotonic_min'  # Concave up at extremum → local min
                    else:
                        return 'non_monotonic_max'  # Concave down at extremum → local max

                return 'non_monotonic'  # Generic non-monotonic fallback (no roots found)

        # No active components or indeterminate
        return 'flat'

    def _compute_full_log2fc_additive(self, A, alpha, Vmax_a, beta, Vmax_b,
                                       x_range: np.ndarray,
                                       K_a, n_a, K_b, n_b,
                                       classification: str,
                                       first_deriv_roots: List[float] = None) -> float:
        """
        Compute full log2FC for additive Hill based on classification.

        Returns log2(y_max / y_min) - the dynamic range in log2 space.

        Hill function limits depend on sign of n:
        - n > 0: Hill(0) = 0, Hill(∞) = Vmax
        - n < 0: Hill(0) = Vmax, Hill(∞) = 0
        """
        epsilon = 1e-12

        # Compute boundary values based on signs of n
        # At x→0: Hill = Vmax if n<0, else 0
        # At x→∞: Hill = 0 if n<0, else Vmax
        hill_a_at_0 = Vmax_a if n_a < 0 else 0
        hill_a_at_inf = 0 if n_a < 0 else Vmax_a
        hill_b_at_0 = Vmax_b if n_b < 0 else 0
        hill_b_at_inf = 0 if n_b < 0 else Vmax_b

        y_at_0 = A + alpha * hill_a_at_0 + beta * hill_b_at_0
        y_at_inf = A + alpha * hill_a_at_inf + beta * hill_b_at_inf

        # Ensure positive values for log
        y_at_0 = max(y_at_0, epsilon)
        y_at_inf = max(y_at_inf, epsilon)

        if classification in ['monotonic_positive', 'monotonic_negative',
                               'single_positive', 'single_negative',
                               'additive_positive', 'additive_negative',
                               'single_hill_a', 'single_hill_b']:
            # For monotonic, log2FC is log2(y_max / y_min)
            y_max = max(y_at_0, y_at_inf)
            y_min = min(y_at_0, y_at_inf)
            return np.log2(max(y_max, epsilon) / max(y_min, epsilon))

        # For non-monotonic, find interior extrema
        if first_deriv_roots is None:
            def first_deriv(x):
                return self._additive_hill_first_derivative(
                    x, alpha, Vmax_a, K_a, n_a, beta, Vmax_b, K_b, n_b
                )
            first_deriv_roots = self._find_roots_empirical(first_deriv, x_range)

        if len(first_deriv_roots) == 0:
            # No interior extremum, use boundary difference
            y_max = max(y_at_0, y_at_inf)
            y_min = min(y_at_0, y_at_inf)
            return np.log2(max(y_max, epsilon) / max(y_min, epsilon))

        # Evaluate y at the extrema
        def hill_func(x):
            x_safe = max(x, epsilon)
            K_a_safe = max(K_a, epsilon)
            K_b_safe = max(K_b, epsilon)

            # Handle potential numerical issues with negative n
            if n_a >= 0:
                H_a = Vmax_a * (x_safe ** n_a) / (K_a_safe ** n_a + x_safe ** n_a + epsilon)
            else:
                # For n < 0: x^n = 1/x^|n|, need careful handling
                x_n_a = x_safe ** n_a
                K_n_a = K_a_safe ** n_a
                H_a = Vmax_a * x_n_a / (K_n_a + x_n_a + epsilon)

            if n_b >= 0:
                H_b = Vmax_b * (x_safe ** n_b) / (K_b_safe ** n_b + x_safe ** n_b + epsilon)
            else:
                x_n_b = x_safe ** n_b
                K_n_b = K_b_safe ** n_b
                H_b = Vmax_b * x_n_b / (K_n_b + x_n_b + epsilon)

            return A + alpha * H_a + beta * H_b

        y_extrema = [hill_func(r) for r in first_deriv_roots]

        # Find the largest range (total dynamic range) in log2 space
        all_y = [y_at_0, y_at_inf] + y_extrema
        y_max = max(all_y)
        y_min = min(all_y)
        return np.log2(max(y_max, epsilon) / max(y_min, epsilon))

    def _compute_observed_log2fc_fitted(
        self, A, alpha, Vmax_a, beta, Vmax_b,
        K_a, n_a, K_b, n_b,
        x_obs_min: float, x_obs_max: float,
        return_argextrema: bool = False
    ):
        eps = 1e-10
    
        n_points = 1000
        log2_min = np.log2(max(x_obs_min, eps))
        log2_max = np.log2(max(x_obs_max, eps))
        x_eval = 2.0 ** np.linspace(log2_min, log2_max, n_points)
    
        K_a_safe = max(K_a, eps)
        K_b_safe = max(K_b, eps)
    
        # Hill A/B in log-space
        x_n_a = self._exp_clip(n_a * np.log(x_eval))
        K_n_a = self._exp_clip(n_a * np.log(K_a_safe))
        H_a = Vmax_a * x_n_a / (K_n_a + x_n_a)
    
        x_n_b = self._exp_clip(n_b * np.log(x_eval))
        K_n_b = self._exp_clip(n_b * np.log(K_b_safe))
        H_b = Vmax_b * x_n_b / (K_n_b + x_n_b)
    
        y_vals = A + alpha * H_a + beta * H_b
    
        # IMPORTANT: don't overwrite invalids with A (that can create fake extrema)
        y_vals = np.asarray(y_vals, dtype=float)
        y_vals[~np.isfinite(y_vals)] = np.nan
    
        if np.all(np.isnan(y_vals)):
            if return_argextrema:
                return np.nan, (np.nan, np.nan)
            return np.nan
    
        # positivity for log-ratio
        y_clip = np.maximum(y_vals, eps)
    
        imax = int(np.nanargmax(y_clip))
        imin = int(np.nanargmin(y_clip))
        y_max = float(y_clip[imax])
        y_min = float(y_clip[imin])
    
        out = float(np.log2(y_max / y_min))
        if return_argextrema:
            return out, (float(x_eval[imin]), float(x_eval[imax]))
        return out

    def _compute_observed_delta_p_fitted(
        self, A, alpha, Vmax_a, beta, Vmax_b,
        K_a, n_a, K_b, n_b,
        x_obs_min: float, x_obs_max: float,
        return_argextrema: bool = False
    ):
        """
        Compute observed delta_p (y_max - y_min) over the observed x range.
        For binomial distributions where delta_p = p - p_ntc.
        """
        eps = 1e-10

        n_points = 1000
        log2_min = np.log2(max(x_obs_min, eps))
        log2_max = np.log2(max(x_obs_max, eps))
        x_eval = 2.0 ** np.linspace(log2_min, log2_max, n_points)

        K_a_safe = max(K_a, eps)
        K_b_safe = max(K_b, eps)

        # Hill A/B in log-space
        x_n_a = self._exp_clip(n_a * np.log(x_eval))
        K_n_a = self._exp_clip(n_a * np.log(K_a_safe))
        H_a = Vmax_a * x_n_a / (K_n_a + x_n_a)

        x_n_b = self._exp_clip(n_b * np.log(x_eval))
        K_n_b = self._exp_clip(n_b * np.log(K_b_safe))
        H_b = Vmax_b * x_n_b / (K_n_b + x_n_b)

        y_vals = A + alpha * H_a + beta * H_b

        # IMPORTANT: don't overwrite invalids with A (that can create fake extrema)
        y_vals = np.asarray(y_vals, dtype=float)
        y_vals[~np.isfinite(y_vals)] = np.nan

        if np.all(np.isnan(y_vals)):
            if return_argextrema:
                return np.nan, (np.nan, np.nan)
            return np.nan

        # For delta_p, we use the raw values (no positivity constraint needed)
        imax = int(np.nanargmax(y_vals))
        imin = int(np.nanargmin(y_vals))
        y_max = float(y_vals[imax])
        y_min = float(y_vals[imin])

        out = float(y_max - y_min)
        if return_argextrema:
            return out, (float(x_eval[imin]), float(x_eval[imax]))
        return out

    # ------------------------------------------------------------------
    # Post-processing helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_semicolon_roots(val):
        """Parse a semicolon-separated root string (e.g. '0.8;2.1') into a sorted list of floats."""
        if val is None:
            return []
        if isinstance(val, float) and np.isnan(val):
            return []
        s = str(val).strip()
        if s == "" or s.lower() == "nan":
            return []
        out = []
        for tok in s.split(";"):
            tok = tok.strip()
            if not tok:
                continue
            try:
                x = float(tok)
            except ValueError:
                continue
            if np.isfinite(x):
                out.append(x)
        return sorted(set(out))

    def classify_second_deriv_roots(
        self,
        df: "pd.DataFrame",
        root_col: str = "second_deriv_roots_log2fc_median",
        tol_f: float = 1e-10,
        tol_f3: float = 1e-12,
    ) -> "pd.DataFrame":
        """
        Classify second-derivative roots as local maxima or minima of |g'(u)|.

        At each root u* where g''(u*) = 0, the first derivative g'(u) is either at a
        local maximum or minimum of its absolute value:
          - sign(g') * g'''  > 0  →  local_min_abs  (|g'| decreasing through u*)
          - sign(g') * g'''  < 0  →  local_max_abs  (|g'| increasing through u*)
          - g' ≈ 0                →  local_min_abs  (|g'| can't go below 0)

        Only supported for additive_hill function type.  Rows with missing parameters
        or no roots are skipped.

        Parameters
        ----------
        df : pd.DataFrame
            Summary DataFrame returned by ``save_trans_summary`` (with
            ``compute_derivative_roots=True``).  Required columns:
            ``feature``, ``x_ntc``, ``A_median``, ``alpha_median``, ``beta_median``,
            ``Vmax_a_median``, ``K_a_median``, ``n_a_median``, ``Vmax_b_median``,
            ``K_b_median``, ``n_b_median``, and the root column specified by
            ``root_col``.
        root_col : str
            Column in *df* containing the semicolon-separated root strings to
            evaluate (default: ``"second_deriv_roots_log2fc_median"``).
        tol_f : float
            Absolute tolerance below which g'(u) is treated as zero (default 1e-10).
        tol_f3 : float
            Absolute tolerance below which g'''(u) is treated as zero (default 1e-12).

        Returns
        -------
        pd.DataFrame
            One row per (feature, root) with columns:
            - ``feature``: feature name
            - ``u_root``: the root value in log2FC space
            - ``dg_du``: first derivative g'(u) at the root
            - ``d3g_du3``: third derivative g'''(u) at the root
            - ``abs_dg_du``: absolute value of g'(u)
            - ``extremum_type_abs``: ``"local_min_abs"``, ``"local_max_abs"``,
              or ``"ambiguous"``
            - ``classification``: the feature's classification column from *df*
              (passed through unchanged, NaN if absent)

        Examples
        --------
        >>> df = model.save_trans_summary(compute_derivative_roots=True)
        >>> df_roots = model.classify_second_deriv_roots(df)
        >>> # Keep only clear local maxima of rate of change
        >>> peaks = df_roots[df_roots["extremum_type_abs"] == "local_max_abs"]
        """
        required_params = ["x_ntc", "A_median", "alpha_median", "beta_median",
                           "Vmax_a_median", "K_a_median", "n_a_median",
                           "Vmax_b_median", "K_b_median", "n_b_median"]
        missing = [c for c in ["feature", root_col] + required_params if c not in df.columns]
        if missing:
            raise ValueError(
                f"classify_second_deriv_roots: DataFrame is missing required columns: {missing}. "
                "Ensure save_trans_summary was called with compute_derivative_roots=True and "
                "function_type='additive_hill'."
            )

        rows = []
        for _, r in df.iterrows():
            roots_u = self._parse_semicolon_roots(r.get(root_col, ""))
            if not roots_u:
                continue

            try:
                x_ntc  = float(r["x_ntc"])
                A      = float(r["A_median"])
                alpha  = float(r["alpha_median"])
                beta   = float(r["beta_median"])
                Vmax_a = float(r["Vmax_a_median"])
                K_a    = float(r["K_a_median"])
                n_a    = float(r["n_a_median"])
                Vmax_b = float(r["Vmax_b_median"])
                K_b    = float(r["K_b_median"])
                n_b    = float(r["n_b_median"])
            except (KeyError, TypeError, ValueError):
                continue

            u_arr = np.array(roots_u, dtype=float)
            g1, _g2, g3 = self._g_derivs_at_u(
                u_arr, A, alpha, Vmax_a, K_a, n_a, beta, Vmax_b, K_b, n_b, x_ntc
            )

            feat = r["feature"]
            classif = r.get("classification", None)
            for u, dg_du, d3g_du3 in zip(roots_u, g1, g3):
                rows.append({
                    "feature":        feat,
                    "u_root":         u,
                    "dg_du":          dg_du,
                    "d3g_du3":        d3g_du3,
                    "classification": classif,
                })

        if not rows:
            return pd.DataFrame(columns=["feature", "u_root", "dg_du", "d3g_du3",
                                         "abs_dg_du", "extremum_type_abs", "classification"])

        df_roots = pd.DataFrame(rows)
        df_roots = (df_roots
                    .replace([np.inf, -np.inf], np.nan)
                    .dropna(subset=["u_root", "dg_du", "d3g_du3"])
                    .reset_index(drop=True))

        f  = df_roots["dg_du"].to_numpy(dtype=float)
        f3 = df_roots["d3g_du3"].to_numpy(dtype=float)

        sgn_f = np.zeros_like(f)
        sgn_f[f >  tol_f] =  1.0
        sgn_f[f < -tol_f] = -1.0

        curv_abs = sgn_f * f3

        ext_type = np.full(len(df_roots), "ambiguous", dtype=object)
        # |g'| ~ 0 → can only be a minimum of |g'|
        ext_type[np.abs(f) <= tol_f] = "local_min_abs"
        mask = np.abs(f) > tol_f
        ext_type[mask & (curv_abs >  tol_f3)] = "local_min_abs"
        ext_type[mask & (curv_abs < -tol_f3)] = "local_max_abs"

        df_roots["extremum_type_abs"] = ext_type
        df_roots["abs_dg_du"]         = np.abs(f)

        return df_roots
