"""
Load methods for bayesDREAM fitted parameters.
"""

import os
import pickle
import torch
import pandas as pd

from ..utils import (make_names_unique, LEAN_POSTERIOR_KEY, get_guide_axis_labels,
                     feature_axis, modality_feature_axis_kwargs)


# ---------------------------------------------------------------------------
# Alignment helpers
# ---------------------------------------------------------------------------

def _align_tensor(tensor, saved_names, target_names, dim):
    """
    Align one dimension of `tensor` from `saved_names` ordering to `target_names`.

    Features present in target_names but absent from saved_names are filled with
    NaN (float tensors) or 0 (integer tensors).  Features present in saved_names
    but absent from target_names are dropped.

    Parameters
    ----------
    tensor : torch.Tensor
    saved_names : list of str
    target_names : list of str
    dim : int  (may be negative)

    Returns
    -------
    aligned : torch.Tensor  shape has target_names length along `dim`
    mask    : torch.BoolTensor  shape (len(target_names),)
              True for positions that were present in the saved fit
    """
    if dim < 0:
        dim = tensor.ndim + dim

    n_target = len(target_names)

    # Legacy fit saved before feature-name deduplication was introduced:
    # saved_names may still contain raw duplicate names (e.g. Ensembl gene_name
    # collisions), which the current modality now disambiguates
    # (name, name-1, name-2, ...). If re-running the same dedup transform on
    # saved_names reproduces target_names exactly, the underlying feature
    # order/identity is unchanged -- only the strings were disambiguated --
    # so positions correspond 1:1 and no reindexing is needed.
    if list(saved_names) != list(target_names) and make_names_unique(saved_names) == list(target_names):
        return tensor, torch.ones(n_target, dtype=torch.bool)

    saved_idx = {n: i for i, n in enumerate(saved_names)}
    mapping = [saved_idx.get(n, -1) for n in target_names]
    mask = torch.tensor([i >= 0 for i in mapping], dtype=torch.bool)

    # Move feature axis to last, do the reindex, move back
    t = tensor.transpose(dim, tensor.ndim - 1)        # [..., T_saved]
    out_shape = t.shape[:-1] + (n_target,)
    if t.is_floating_point():
        out = torch.full(out_shape, float('nan'), dtype=t.dtype, device=t.device)
    else:
        out = torch.zeros(out_shape, dtype=t.dtype, device=t.device)
    for ci, si in enumerate(mapping):
        if si >= 0:
            out[..., ci] = t[..., si]
    aligned = out.transpose(dim, tensor.ndim - 1)     # restore original axis order

    return aligned, mask


def _detect_feature_dim(tensor, n_features_saved, distribution=None, n_categories=None):
    """
    Return the dimension index that corresponds to features, or None.

    Delegates to utils.feature_axis: for multinomial the [..., T, cat] layout is
    resolved explicitly (pass ``distribution``/``n_categories``); otherwise the
    last dim is checked first, then second-to-last. Returns None when no
    dimension matches n_features_saved (scalars, per-group tensors, etc.).
    """
    return feature_axis(tensor, n_features_saved, distribution, n_categories)


def _align_posterior_features(posterior_dict, saved_names, target_names, n_features_saved,
                              distribution=None, n_categories=None):
    """
    Align every tensor in `posterior_dict` whose feature dimension equals
    `n_features_saved`, reindexing from `saved_names` to `target_names`.

    Returns
    -------
    aligned_dict : dict
    mask         : torch.BoolTensor | None   (None when no tensor needed aligning)
    """
    if saved_names is None or target_names is None:
        return posterior_dict, None
    if list(saved_names) == list(target_names):
        return posterior_dict, torch.ones(len(target_names), dtype=torch.bool)

    # Guard: n_features_saved must match len(saved_names) to correctly identify feature
    # dimensions. If they differ (e.g., save.py picked the wrong tensor to infer the
    # feature count), fall back to len(saved_names) which is always authoritative.
    if n_features_saved is not None and n_features_saved != len(saved_names):
        n_features_saved = len(saved_names)

    aligned = {}
    mask = None
    for k, v in posterior_dict.items():
        if not isinstance(v, torch.Tensor):
            aligned[k] = v
            continue
        dim = _detect_feature_dim(v, n_features_saved, distribution, n_categories)
        if dim is None:
            aligned[k] = v
        else:
            av, m = _align_tensor(v, saved_names, target_names, dim)
            aligned[k] = av
            if mask is None:
                mask = m
    return aligned, mask


def _align_cell_tensor(tensor, saved_cell_names, target_cell_names):
    """
    Align a 1-D per-cell tensor from `saved_cell_names` to `target_cell_names`.

    Returns
    -------
    aligned : torch.Tensor  shape (len(target_cell_names),)
    mask    : torch.BoolTensor  shape (len(target_cell_names),)
    """
    if saved_cell_names is None or target_cell_names is None:
        return tensor, None
    if list(saved_cell_names) == list(target_cell_names):
        return tensor, torch.ones(len(target_cell_names), dtype=torch.bool)
    return _align_tensor(tensor, saved_cell_names, target_cell_names, dim=0)


def _report_alignment(label, saved_names, target_names, mask):
    """Print a one-line alignment summary."""
    if mask is None:
        return
    n_matched = int(mask.sum())
    n_target = len(target_names)
    n_saved = len(saved_names)
    n_dropped = n_saved - n_matched       # in saved but not in target → dropped
    n_missing = n_target - n_matched      # in target but not in saved  → NaN
    if n_dropped == 0 and n_missing == 0:
        return  # perfect match, nothing to report
    parts = []
    if n_dropped:
        parts.append(f"{n_dropped} dropped (not in current modality)")
    if n_missing:
        parts.append(f"{n_missing} missing → NaN")
    print(f"[LOAD] {label}: {n_matched}/{n_target} matched; {', '.join(parts)}")


def _check_nan_features(feat_mask, mod_name, mask_features):
    """
    Raise or warn when alignment would introduce NaN feature values.

    Parameters
    ----------
    feat_mask : torch.BoolTensor | None
    mod_name  : str
    mask_features : bool
        If False, raise an error.  If True, proceed silently (caller will fill NaNs).
    """
    if feat_mask is None or feat_mask.all():
        return
    n_missing = int((~feat_mask).sum())
    if not mask_features:
        raise ValueError(
            f"[LOAD] {mod_name}: {n_missing} feature(s) in the current modality were not present "
            f"in the saved technical fit and would be filled with NaN.\n"
            f"Options:\n"
            f"  • load_ntc_fit(..., mask_features=True)  — fill missing features with "
            f"the baseline alpha_y value (1.0 for negbinom, 0.0 for other distributions), "
            f"exactly as fit_ntc does for zero-count features; they are marked in "
            f"modality.fitted_feature_mask.\n"
            f"  • load_trans_fit(..., subset_features=True)  — after loading, subset the "
            f"modality to only features present in the saved fit.\n"
            f"  • Rerun fit_ntc() on the current feature set to produce a matching fit."
        )


def _fill_nan_with_baseline(tensor, feat_mask, distribution):
    """
    Replace NaN positions (where feat_mask is False) with the baseline alpha_y value,
    matching what fit_ntc's _reconstruct_full_2d does for excluded features:
      - negbinom (multiplicative): baseline = 1.0
      - all others (additive: normal, binomial, multinomial): baseline = 0.0

    Works for 2D [C, T] and 3D [C, T, K] tensors.
    """
    if tensor is None or not isinstance(tensor, torch.Tensor):
        return tensor
    if feat_mask.all():
        return tensor
    baseline = 1.0 if distribution == 'negbinom' else 0.0
    t = tensor.clone()
    feat_dim = _detect_feature_dim(t, len(feat_mask), distribution)
    if feat_dim is None:
        return t
    # Move feature axis to last for uniform indexing
    t = t.transpose(feat_dim, t.ndim - 1)      # [..., T]
    t[..., ~feat_mask] = baseline
    return t.transpose(feat_dim, tensor.ndim - 1)


def _check_nan_cells(cell_mask, subset_cells):
    """
    Raise when alignment would introduce NaN cell values and subset_cells is False.
    """
    if cell_mask is None or cell_mask.all():
        return
    n_missing = int((~cell_mask).sum())
    if not subset_cells:
        raise ValueError(
            f"[LOAD] {n_missing} cell(s) in the current model were not present in the saved "
            f"cis fit and would receive NaN x_true values.\n"
            f"Options:\n"
            f"  • load_cis_fit(..., subset_cells=True)  — drop those cells from the model so "
            f"every cell has a fitted x_true.\n"
            f"  • Rerun fit_cis() on the current cell set to produce a matching fit."
        )


def _subset_model_cells_inplace(model, keep_cells):
    """
    Drop all cells not in `keep_cells` from model.meta and every modality in-place.

    This is used by load_cis_fit(subset_cells=True) to shrink the model so that
    every remaining cell has a fitted x_true value.
    """
    import numpy as np
    keep_set = set(keep_cells)

    # Subset model.meta
    model.meta = model.meta[model.meta['cell'].isin(keep_set)].reset_index(drop=True)

    # Subset each modality
    for mod in model.modalities.values():
        if mod.counts is None:
            continue
        # Build boolean index aligned to current cell_names or positional order
        if mod.cell_names is not None:
            keep_idx = [i for i, c in enumerate(mod.cell_names) if c in keep_set]
            mod.cell_names = [mod.cell_names[i] for i in keep_idx]
        else:
            # No explicit cell names — assume same positional order as model.meta
            n_cells = (mod.counts.shape[1] if mod.cells_axis == 1
                       else mod.counts.shape[0])
            keep_idx = list(range(min(n_cells, len(keep_cells))))

        # Subset counts array
        if hasattr(mod.counts, 'toarray'):
            arr = mod.counts.toarray()
        else:
            arr = mod.counts
        if mod.cells_axis == 1:
            mod.counts = arr[:, keep_idx]
        else:
            mod.counts = arr[keep_idx, :]

        # Subset denominator (binomial)
        if mod.denominator is not None:
            if mod.cells_axis == 1:
                mod.denominator = mod.denominator[:, keep_idx]
            else:
                mod.denominator = mod.denominator[keep_idx, :]

        # Subset sum_factors DataFrame
        if hasattr(mod, 'sum_factors') and mod.sum_factors is not None:
            if hasattr(mod.sum_factors, 'loc'):
                mod.sum_factors = mod.sum_factors.loc[
                    mod.sum_factors.index.isin(keep_set)
                ].copy()

    # GOTCHA: this does NOT re-compact meta['guide_code'] (single-guide mode). If the
    # subset removes every cell of a guide, guide_code is left with gaps while the
    # guide-axis latents (x_eff_g, sigma_eff, ...) stay positional over the guides the
    # fit was made with, so guide_code no longer indexes them. _align_cis_guide_axis()
    # (called by load_cis_fit right after this) repairs that -- aligns the latents by
    # name and re-compacts guide_code -- but only for fits that saved guide_axis_labels.
    # A legacy fit without them takes its early-return path: no alignment, no
    # re-compaction, and guide-level results can be silently mis-indexed after a
    # subset_cells=True load that drops a guide.
    # Also subset guide-level info if it lives on meta
    if hasattr(model, 'guide_meta') and 'cell' in model.guide_meta.columns:
        model.guide_meta = model.guide_meta[
            model.guide_meta['cell'].isin(keep_set)
        ].reset_index(drop=True)


def _torch_load(path, map_location=None):
    """
    Load a torch checkpoint, falling back to weights_only=False for files
    that contain numpy arrays or other non-tensor globals.

    PyTorch 2.6 changed the default of weights_only from False to True.
    Old checkpoints saved with numpy arrays (e.g. via torch.save on a dict
    containing numpy arrays) will fail with weights_only=True.  We retry
    with weights_only=False when that happens.
    """
    try:
        return torch.load(path, map_location=map_location)
    except pickle.UnpicklingError as e:
        if "Weights only load failed" in str(e):
            return torch.load(path, map_location=map_location, weights_only=False)
        raise


# Guide-axis sites of _model_x (positional over guide_code / guide_assignment columns);
# a lean posterior adds '<site>_lower' / '<site>_upper' siblings.
_GUIDE_AXIS_SITES = ('eps_x_eff_g', 'x_eff_g', 'sigma_eff')


def _is_guide_axis_key(key):
    base = key[:-6] if key.endswith(('_lower', '_upper')) else key
    return base in _GUIDE_AXIS_SITES


def _align_cis_guide_axis(model, posterior_raw, saved_labels, saved_group_labels,
                          saved_guide_groups):
    """
    Align the guide-level cis latents in `posterior_raw` to the current model's guides
    by name, and restore the fit's mu/sigma group labels.

    Guide-level latents (x_eff_g, sigma_eff, eps_x_eff_g) are positional; without the
    names saved by save_cis_fit() a model with a different guide / covariate-level set
    would silently pair them with the wrong guides. Same set in a different order is
    reordered; extra saved guides are dropped; a current guide missing from the fit
    raises. The mu_target_i/sigma_target_i sites are group hyperparameters, not
    guide-indexed, so they are left as fit and interpreted via `saved_group_labels`.

    Fits saved before these names existed load unchanged (positional), with a warning.
    Returns the (possibly re-indexed) posterior dict.
    """
    import warnings
    model.mu_sigma_group_labels = list(saved_group_labels) if saved_group_labels is not None else None
    if saved_group_labels is not None:
        n_sites = sum(1 for k in posterior_raw if k.startswith('mu_target_') and k[len('mu_target_'):].isdigit())
        if n_sites != len(saved_group_labels):
            raise ValueError(
                f"load_cis_fit(): saved mu_sigma_group_labels has {len(saved_group_labels)} groups "
                f"but the posterior has {n_sites} mu_target_i sites.")

    if saved_labels is None:
        model.cis_guide_labels = None
        model.mu_sigma_guide_groups = None
        warnings.warn(
            "load_cis_fit(): this cis fit predates saved guide-axis labels, so guide-level "
            "latents (x_eff_g, sigma_eff, ...) are assumed to match the current model's guides "
            "positionally (not checked). Re-run save_cis_fit() from the fitting session to add them.")
        return posterior_raw

    saved_labels = list(saved_labels)
    current = get_guide_axis_labels(model)
    if saved_labels == current:
        model.cis_guide_labels = saved_labels
        model.mu_sigma_guide_groups = saved_guide_groups
        return posterior_raw

    saved_set = set(saved_labels)
    missing = [n for n in current if n not in saved_set]
    if missing:
        raise ValueError(
            f"load_cis_fit(): the current model has {len(missing)} guide effect(s) that are not in "
            f"the saved cis fit, so guide-level latents cannot be aligned: {missing[:5]}"
            f"{' ...' if len(missing) > 5 else ''}. The model must be built with the same guides and "
            f"guide_covariates/guide_covariates_ntc as the fit (or a subset of its guides).")

    n_saved = len(saved_labels)
    for k in list(posterior_raw):
        v = posterior_raw[k]
        if _is_guide_axis_key(k) and isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[-1] == n_saved:
            posterior_raw[k], _ = _align_tensor(v, saved_labels, current, dim=-1)

    model.cis_guide_labels = current
    if saved_guide_groups is not None:
        idx = {n: i for i, n in enumerate(saved_labels)}
        model.mu_sigma_guide_groups = [saved_guide_groups[idx[n]] for n in current]
    else:
        model.mu_sigma_guide_groups = None

    # Dropped guides leave gaps in the single-guide guide_code; re-compact so it indexes
    # the aligned guide axis (order is unchanged: both are alphabetical over guide_used).
    if not getattr(model, 'is_high_moi', False):
        codes = sorted(model.meta['guide_code'].unique())
        if codes != list(range(len(codes))):
            import pandas as _pd
            model.meta['guide_code'] = _pd.Categorical(model.meta['guide_used']).codes

    print(f"[LOAD] cis guide-level latents aligned by name: {n_saved} saved -> {len(current)} current guide effects"
          + (f" ({n_saved - len(current)} dropped)" if n_saved != len(current) else " (reordered)"))
    return posterior_raw


def _reduce_posterior_samples(posterior: dict) -> dict:
    """
    Collapse every leading-sample-dimension tensor in a posterior_samples dict
    (as produced by fit_ntc/fit_cis via pyro.infer.Predictive) down to a point
    estimate, for `lean=True` loading.

    Each tensor's sample axis (dim 0) is replaced by the posterior **median**,
    kept as a singleton dim (`keepdim=True`) rather than squeezed away. This
    makes the reduced tensor a transparent drop-in for the `.median(dim=0)` /
    `.mean(dim=0)` / `ndim>=3` collapsing idioms already used throughout
    model.py, fitting/cis.py and io/summary.py to extract point estimates from
    raw posteriors (median-of-1 == mean-of-1 == that value) — so pipeline
    continuation (add_cis_gene, fit_cis, refit_sumfactor) and point-estimate
    summary columns work unchanged on lean-loaded data.

    For callers that need genuine uncertainty, two sibling keys are added per
    tensor: `<key>_lower` / `<key>_upper` (2.5% / 97.5% quantiles, no leading
    dim). These are the ONLY source of real credible-interval width once the
    raw samples are discarded here.

    IMPORTANT: this is a lossy, one-way reduction — the discarded per-draw
    samples cannot be recovered. Any code that reads a reduced key directly
    for per-draw uncertainty (e.g. `torch.quantile(ps['alpha_y'], ...)`) will
    silently see a zero-width interval, since only one "sample" remains. Most
    of `bayesDREAM.plotting` does this — lean-loaded posteriors are intended
    for summary export (io/summary.py) and pipeline continuation, not
    posterior visualization. Use `lean=False` for that.

    Non-tensor entries and tensors without a real sample axis (shape[0] <= 1)
    pass through unchanged.
    """
    reduced = {}
    for key, v in posterior.items():
        if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] > 1 and v.numel() == 0:
            # A sample axis but nothing per sample (e.g. per-technical-group
            # parameters with a single group, shape [S, 0, T]): torch.quantile
            # raises on empty input, so keep the same reduced shapes directly.
            reduced[key] = v[:1]
            reduced[f'{key}_lower'] = v[0]
            reduced[f'{key}_upper'] = v[0]
        elif isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] > 1:
            v_float = v.float()
            # Use quantile(0.5) rather than torch's .median() for the point
            # estimate: torch.median() picks the lower of the two middle
            # values for an even sample count instead of averaging them,
            # which disagrees with np.median() (used throughout io/summary.py
            # to re-derive point estimates from posterior_samples_ntc/cis) —
            # quantile(0.5) with linear interpolation matches np.median exactly.
            reduced[key] = torch.quantile(v_float, 0.5, dim=0, keepdim=True)
            reduced[f'{key}_lower'] = torch.quantile(v_float, 0.025, dim=0)
            reduced[f'{key}_upper'] = torch.quantile(v_float, 0.975, dim=0)
        else:
            reduced[key] = v
    reduced[LEAN_POSTERIOR_KEY] = True
    return reduced


def _find_feature_by_aliases(aliases, saved_names, saved_feature_meta=None):
    """
    Locate one feature in a saved fit by any of its identifiers (issue #23).

    Parameters
    ----------
    aliases : list of str
        Every identifier the feature is known by (feature id, gene_id,
        gene_name, ...).
    saved_names : list of str
        Feature ids saved with the fit (feature-axis order).
    saved_feature_meta : list of dict, optional
        Per-feature metadata records saved with the fit (same order); every
        string value is treated as a possible identifier of that feature.

    Returns
    -------
    int or None
        Position in ``saved_names``; None if no alias identifies a feature.

    Raises
    ------
    ValueError
        If different aliases identify different features.

    An alias that matches several saved features (e.g. a shared biotype value
    in feature_meta) does not identify anything and is ignored; only aliases
    that pin down exactly one saved feature count.
    """
    value_to_rows = {}

    def _add(value, row):
        if isinstance(value, str) and value.strip():
            value_to_rows.setdefault(value, set()).add(row)

    for i, name in enumerate(saved_names):
        _add(str(name), i)
    for i, rec in enumerate(saved_feature_meta or []):
        if isinstance(rec, dict):
            for v in rec.values():
                _add(v, i)

    hits = {}
    for a in aliases:
        rows = value_to_rows.get(str(a), set())
        if len(rows) == 1:
            hits.setdefault(next(iter(rows)), []).append(a)
    if not hits:
        return None
    if len(hits) > 1:
        detail = "; ".join(f"{saved_names[i]!r} via {als}" for i, als in hits.items())
        raise ValueError(
            f"Identifiers {list(aliases)} point to different features in the saved fit: {detail}"
        )
    return next(iter(hits))


def _extract_cis_from_saved_primary(raw_posterior, cis_idx, n_features, lean):
    """
    Build the cis modality's posterior_samples_ntc (and alpha_x_prefit) from a
    saved primary-modality NTC posterior, matching what fit_ntc/add_cis_gene
    produce. Handles a full posterior (reduced afterwards if ``lean``) and a
    precomputed lean one (point estimates plus their _lower/_upper siblings).
    """
    from ..fitting.ntc import extract_cis_ntc_posterior
    from ..utils import is_lean_posterior, LEAN_POSTERIOR_KEY

    cis_posterior, alpha_x = extract_cis_ntc_posterior(raw_posterior, cis_idx, n_features)

    if is_lean_posterior(raw_posterior):
        # Siblings have no sample dim: add one, slice the same way, drop it again
        for suffix in ('_lower', '_upper'):
            sub = {k[:-len(suffix)]: v.unsqueeze(0) for k, v in raw_posterior.items()
                   if k.endswith(suffix) and isinstance(v, torch.Tensor)}
            part, _ = extract_cis_ntc_posterior(sub, cis_idx, n_features)
            for k, v in part.items():
                cis_posterior[k + suffix] = v.squeeze(0)
        cis_posterior[LEAN_POSTERIOR_KEY] = True
    elif lean:
        cis_posterior = _reduce_posterior_samples(cis_posterior)

    return cis_posterior, alpha_x


class ModelLoader:
    """Handles loading fitted parameters."""

    def __init__(self, model):
        """
        Initialize model loader.

        Parameters
        ----------
        model : bayesDREAM
            The parent model instance
        """
        self.model = model

    @staticmethod
    def _read_saved_ntc(input_dir, mod_name, lean):
        """Read a modality's saved NTC posterior file (same path rules as
        load_ntc_fit: precomputed lean file if lean, legacy filename fallback).
        Returns the loaded object, or None if no file exists."""
        candidates = []
        if lean:
            candidates.append(f'posterior_samples_ntc_{mod_name}_lean.pt')
        candidates += [f'posterior_samples_ntc_{mod_name}.pt',
                       f'posterior_samples_technical_{mod_name}.pt']
        for fname in candidates:
            path = os.path.join(input_dir, fname)
            if os.path.exists(path):
                return _torch_load(path, map_location='cpu')
        return None

    def _load_cis_from_primary_ntc(self, primary_saved, lean, loaded, loaded_summary, verbose):
        """
        Populate the 'cis' modality's posterior_samples_ntc (and alpha_x_prefit,
        and its recorded prior parameters) from the primary modality's saved NTC
        fit, locating the cis gene by any of its identifiers (issue #23).
        Warns, rather than raises, if that is not possible: fit_cis() then
        reports the missing alpha_x itself.
        """
        import warnings
        cis_mod = self.model.modalities['cis']
        primary = self.model.primary_modality

        def _warn(reason):
            warnings.warn(
                f"[WARNING] No NTC fit loaded for the 'cis' modality: no "
                f"posterior_samples_ntc_cis.pt, and {reason} fit_cis() needs alpha_x "
                f"from fit_ntc when technical groups are used.", UserWarning)

        if primary_saved is None:
            _warn(f"no saved NTC fit for primary modality '{primary}' to take the cis gene from.")
            return
        if not (isinstance(primary_saved, dict) and 'posterior_samples' in primary_saved):
            _warn(f"the saved '{primary}' NTC fit predates saved feature names, so the cis gene "
                  f"cannot be located in it.")
            return
        saved_names = primary_saved.get('feature_ids', primary_saved.get('feature_names'))
        if saved_names is None:
            _warn(f"the saved '{primary}' NTC fit has no feature names.")
            return
        saved_names = [str(n) for n in saved_names]

        # Every identifier the cis gene is known by
        aliases = []
        for a in ([cis_mod.feature_ids[0]] if cis_mod.feature_ids is not None else []) \
                + [self.model.cis_gene] + list(cis_mod.feature_meta.iloc[0].tolist()):
            if isinstance(a, str) and a.strip() and a not in aliases:
                aliases.append(a)

        idx = _find_feature_by_aliases(aliases, saved_names, primary_saved.get('feature_meta'))
        if idx is None:
            _warn(f"none of the cis gene's identifiers {aliases} were found in the saved "
                  f"'{primary}' NTC fit.")
            return

        cis_posterior, alpha_x = _extract_cis_from_saved_primary(
            primary_saved['posterior_samples'], idx, len(saved_names), lean)
        if not any(isinstance(v, torch.Tensor) for v in cis_posterior.values()):
            _warn(f"the saved '{primary}' NTC posterior has no per-feature tensors over its "
                  f"{len(saved_names)} saved features.")
            return
        cis_posterior = {k: (v.to(self.model.device) if isinstance(v, torch.Tensor) else v)
                         for k, v in cis_posterior.items()}
        cis_mod.posterior_samples_ntc = cis_posterior
        loaded['posterior_samples_ntc_cis'] = True
        parts = ['posterior']

        if alpha_x is not None and not loaded.get('alpha_x_prefit'):
            self.model._set_alpha_x_prefit(alpha_x.flatten().to(self.model.device))
            loaded['alpha_x_prefit'] = True
            parts.append('alpha_x')

        pp = primary_saved.get('prior_params')
        if pp is not None and saved_names[idx] in pp.get('feature_id', []):
            j = pp['feature_id'].index(saved_names[idx])
            if getattr(self.model, 'ntc_prior_params', None) is None:
                self.model.ntc_prior_params = {}
            self.model.ntc_prior_params['cis'] = pd.DataFrame(
                {k: [v[j]] for k, v in pp.items() if k != 'feature_id'},
                index=pd.Index([saved_names[idx]], name='feature_id'))

        loaded_summary.append(f"cis: {', '.join(parts)} (from '{primary}' NTC fit)")
        print(f"[LOAD] cis: no posterior_samples_ntc_cis.pt; took '{self.model.cis_gene}' from "
              f"the '{primary}' NTC fit (saved feature {saved_names[idx]!r}, position {idx})")

    def load_ntc_fit(self, input_dir: str = None,
                          modalities: list = None, verbose: bool = False,
                          load_model_level: bool = None,
                          mask_features: bool = False,
                          lean: bool = False):
        """
        Load fitted technical parameters.

        Parameters
        ----------
        input_dir : str, optional
            Directory to load from. If None, uses self.model.output_dir.
        modalities : list of str, optional
            List of modality names to load. If None, attempts to load all existing modalities.
            Example: ['gene', 'atac']
        verbose : bool
            If True, print detailed loading information. Default False (summary only).
        lean : bool
            If True, collapse each modality's posterior_samples_ntc to point
            estimates (median, plus `<key>_lower`/`<key>_upper` 2.5%/97.5%
            sibling keys) instead of keeping the full multi-sample tensors —
            the raw samples are what makes these files huge (e.g. all 1000
            posterior draws x every technical group x every feature). Safe for
            summary export (save_ntc_summary) and pipeline continuation
            (add_cis_gene, fit_cis, refit_sumfactor), which already only ever
            read point estimates from posterior_samples_ntc. NOT safe for most
            of bayesDREAM.plotting, which reads raw per-draw samples for
            uncertainty bands — those will silently see zero-width intervals.
            See `bayesDREAM.io.load._reduce_posterior_samples` for details.
            If save_ntc_fit() wrote a `posterior_samples_ntc_<modality>_lean.pt`
            companion file (automatic since it started doing so), that small
            file is read directly instead of the full multi-sample file —
            cutting peak memory/disk I/O during this call too, not just the
            steady-state footprint afterward. Falls back to loading the full
            file and reducing in-memory for fits saved before that existed.
            Default False (full load, unchanged behavior).

        Returns
        -------
        dict
            Loaded parameters (keys only, not full tensors)
        """
        if input_dir is None:
            input_dir = os.path.join(self.model.output_dir, self.model.label)

        loaded = {}
        loaded_summary = []  # Track what was loaded for summary

        # ── technical_group_code: re-derive from the saved mapping (authoritative) ──
        # pandas' groupby(...).ngroup() (used by set_technical_groups()) numbers
        # groups 0..k-1 from the distinct covariate combinations *present in
        # whatever dataframe it's run on* — it is not a stable/global code. A
        # technical_group_code column already sitting in self.model.meta (e.g.
        # from a set_technical_groups() call made on a per-cis-gene subset with
        # fewer batches than the full NTC panel) therefore cannot be trusted to
        # line up with the numbering alpha_x_prefit/alpha_y_prefit were actually
        # fit and saved under. When save_ntc_fit() wrote a technical_group_labels.csv
        # (covariate values -> technical_group_code), it is the single source of
        # truth here and overwrites whatever technical_group_code is already set,
        # regardless of call order.
        tg_labels_path = os.path.join(input_dir, 'technical_group_labels.csv')
        if os.path.exists(tg_labels_path):
            tg_mapping = pd.read_csv(tg_labels_path)
            tg_cols = [c for c in tg_mapping.columns if c != 'technical_group_code']
            if not tg_cols:
                # Single technical group (no covariates) -- trivially group 0 for every cell.
                self.model.meta['technical_group_code'] = 0
                self.model._technical_group_covariates = []
                if verbose:
                    print(f"[LOAD] technical_group_code ← {tg_labels_path} (single group, no covariates)")
            else:
                missing_cols = [c for c in tg_cols if c not in self.model.meta.columns]
                if missing_cols:
                    raise ValueError(
                        f"load_ntc_fit(): technical_group_labels.csv at {tg_labels_path} keys "
                        f"technical groups by {tg_cols}, but meta is missing column(s) {missing_cols}. "
                        f"Cannot re-derive technical_group_code."
                    )
                merge_left = self.model.meta[tg_cols].astype(str)
                merge_right = tg_mapping.astype({c: str for c in tg_cols})
                merged = merge_left.merge(merge_right, on=tg_cols, how='left')
                unmatched = merged['technical_group_code'].isna()
                if unmatched.any():
                    unseen = self.model.meta.loc[unmatched.values, tg_cols].drop_duplicates()
                    raise ValueError(
                        f"load_ntc_fit(): {int(unmatched.sum())} cell(s) have covariate "
                        f"combination(s) of {tg_cols} not present among the NTC fit's technical "
                        f"groups (see {tg_labels_path}):\n{unseen.to_string(index=False)}\n"
                        f"No alpha_x_prefit/alpha_y_prefit estimate exists for these batches — "
                        f"either they were excluded from the NTC fit, or this model's covariate "
                        f"columns don't match the ones the NTC fit used."
                    )
                self.model.meta['technical_group_code'] = merged['technical_group_code'].astype(int).values
                self.model._technical_group_covariates = tg_cols
                if verbose:
                    print(f"[LOAD] technical_group_code ← {tg_labels_path} "
                          f"({tg_mapping['technical_group_code'].nunique()} groups, covariates={tg_cols})")
        elif verbose:
            print(f"[LOAD] No technical_group_labels.csv found at {tg_labels_path} — "
                  f"technical_group_code left as-is (fit predates this safeguard).")

        # Determine which modalities to load
        if modalities is None:
            modalities_to_load = list(self.model.modalities.keys())
        else:
            # Validate requested modalities
            invalid = set(modalities) - set(self.model.modalities.keys())
            if invalid:
                raise ValueError(f"Unknown modalities: {invalid}. Available: {list(self.model.modalities.keys())}")
            modalities_to_load = modalities

        # Determine whether to load model-level parameters
        if load_model_level is None:
            should_load_model_level = self.model.primary_modality in modalities_to_load
        else:
            should_load_model_level = load_model_level

        # Load model-level parameters (when primary modality is being loaded)
        if should_load_model_level:
            # Load alpha_x_prefit
            alpha_x_path = os.path.join(input_dir, 'alpha_x_prefit.pt')
            if os.path.exists(alpha_x_path):
                alpha_x = _torch_load(alpha_x_path, map_location=self.model.device)
                # Backward compat: if saved as 3D posterior, collapse to mean
                if isinstance(alpha_x, torch.Tensor) and alpha_x.ndim >= 2 and alpha_x.shape[0] > 1:
                    alpha_x = alpha_x.mean(dim=0)
                if 'cis' in self.model.modalities:
                    # Stored on the cis modality as alpha_y_prefit_mult [C, 1] (issue #14)
                    self.model._set_alpha_x_prefit(alpha_x.flatten())
                    loaded['alpha_x_prefit'] = True
                    loaded_summary.append('alpha_x')
                    if verbose:
                        print(f"[LOAD] alpha_x_prefit ← {alpha_x_path}")
                else:
                    print(f"[LOAD] Skipped {alpha_x_path}: this model has no cis gene yet "
                          f"('cis' modality), which is where alpha_x is stored.")

            # Load alpha_y_prefit (legacy model-level file → primary modality)
            alpha_y_path = os.path.join(input_dir, 'alpha_y_prefit.pt')
            if os.path.exists(alpha_y_path):
                alpha_y = _torch_load(alpha_y_path, map_location=self.model.device)
                # Backward compat: if saved as 3D posterior, collapse to mean
                if isinstance(alpha_y, torch.Tensor) and alpha_y.ndim >= 3:
                    alpha_y = alpha_y.mean(dim=0)
                primary_mod = self.model.get_modality(self.model.primary_modality)
                primary_mod.alpha_y_prefit = alpha_y  # Uses property to set distribution-specific attr
                loaded['alpha_y_prefit'] = True
                if verbose:
                    print(f"[LOAD] alpha_y_prefit → {self.model.primary_modality} modality ← {alpha_y_path}")

        # Cis fallback needed? (issue #23) The model has a cis modality, but this
        # fit has no separate cis file: the cis gene's NTC results are a row of the
        # primary modality's saved posterior (fit_ntc ran once for all genes).
        _need_cis_fallback = (
            'cis' in modalities_to_load
            and not any(os.path.exists(os.path.join(input_dir, f))
                        for f in ('posterior_samples_ntc_cis.pt',
                                  'posterior_samples_technical_cis.pt',
                                  'posterior_samples_ntc_cis_lean.pt'))
        )

        # Load per-modality alpha_y_prefit and posterior_samples_ntc
        for mod_name in modalities_to_load:
            mod = self.model.modalities[mod_name]
            mod_loaded = []

            # Resolve current feature names for alignment
            current_feature_names = (mod.feature_ids
                                     if mod.feature_ids is not None
                                     else (list(mod.feature_meta.index)
                                           if mod.feature_meta is not None else None))

            # ── posterior_samples_ntc (load first to get saved feature names) ──
            saved_feature_names = None
            n_features_saved = None

            posterior_path = os.path.join(input_dir, f'posterior_samples_ntc_{mod_name}.pt')
            if not os.path.exists(posterior_path):
                # Backward compat: try old filename
                legacy_path = os.path.join(input_dir, f'posterior_samples_technical_{mod_name}.pt')
                if os.path.exists(legacy_path):
                    posterior_path = legacy_path

            # lean=True: prefer the small precomputed companion file (written
            # automatically by save_ntc_fit) so we never have to deserialize
            # the full multi-sample file at all — this is what actually cuts
            # peak memory/disk I/O during loading, not just the steady-state
            # footprint (see io.save.ModelSaver.save_ntc_fit). Falls back to
            # loading the full file and reducing in-memory (old behavior) for
            # fits saved before this existed.
            _used_precomputed_lean = False
            if lean:
                lean_posterior_path = os.path.join(
                    input_dir, f'posterior_samples_ntc_{mod_name}_lean.pt')
                if os.path.exists(lean_posterior_path):
                    posterior_path = lean_posterior_path
                    _used_precomputed_lean = True

            if os.path.exists(posterior_path):
                loaded_data = _torch_load(posterior_path, map_location=self.model.device)
                n_features = None

                if isinstance(loaded_data, dict) and 'posterior_samples' in loaded_data:
                    posterior_raw = loaded_data['posterior_samples']
                    n_features = loaded_data.get('n_features')
                    saved_feature_names = loaded_data.get('feature_ids', loaded_data.get('feature_names'))
                    n_features_saved = n_features

                    # Cis fallback (issue #23): take the cis gene's slice from the
                    # primary modality's saved data now, before alignment drops
                    # features absent from the current modality (the cis gene).
                    if mod_name == self.model.primary_modality and _need_cis_fallback:
                        self._load_cis_from_primary_ntc(loaded_data, lean, loaded,
                                                        loaded_summary, verbose)
                        _need_cis_fallback = False

                    # Align posteriors to current modality's feature set. Works
                    # unchanged on precomputed-lean tensors: _detect_feature_dim
                    # locates the feature axis by size, not by assuming a
                    # leading sample dim, so it's correct whether or not one
                    # is present (point estimates keep a singleton; the
                    # <key>_lower/<key>_upper siblings don't have one at all).
                    if (current_feature_names is not None and saved_feature_names is not None
                            and current_feature_names != saved_feature_names):
                        posterior_raw, feat_mask = _align_posterior_features(
                            posterior_raw, saved_feature_names, current_feature_names, n_features_saved,
                            **modality_feature_axis_kwargs(mod))
                        _report_alignment(f"{mod_name} NTC posterior",
                                          saved_feature_names, current_feature_names, feat_mask)
                        _check_nan_features(feat_mask, mod_name, mask_features)
                        if feat_mask is not None:
                            mod.fitted_feature_mask = feat_mask
                            if mask_features and not feat_mask.all():
                                # Fill NaN positions with baseline alpha_y — same treatment as
                                # zero-NTC-count features in fit_ntc's _reconstruct_full_2d:
                                # 1.0 for negbinom (multiplicative), 0.0 for all other distributions.
                                for k in list(posterior_raw.keys()):
                                    if isinstance(posterior_raw[k], torch.Tensor):
                                        posterior_raw[k] = _fill_nan_with_baseline(
                                            posterior_raw[k], feat_mask, mod.distribution)
                                n_missing = int((~feat_mask).sum())
                                print(f"[LOAD] {mod_name}: {n_missing} missing feature(s) filled "
                                      f"with baseline alpha_y (mask_features=True).")
                    if lean and not _used_precomputed_lean:
                        print(f"[LOAD] {mod_name}: no precomputed lean file found "
                              f"(posterior_samples_ntc_{mod_name}_lean.pt) — this fit was saved "
                              f"before automatic lean-file writing was added. Falling back to a "
                              f"full load + in-memory reduction (same steady-state result, but "
                              f"does not reduce peak memory/disk I/O during this load). Re-run "
                              f"save_ntc_fit() to write the lean file for next time.")
                        posterior_raw = _reduce_posterior_samples(posterior_raw)
                    mod.posterior_samples_ntc = posterior_raw

                    # Reconstruct feature_meta DataFrame if present
                    if loaded_data.get('feature_meta') is not None:
                        _ = pd.DataFrame(loaded_data['feature_meta'])  # available if needed

                    loaded[f'posterior_samples_ntc_{mod_name}_metadata'] = {
                        'modality_name': loaded_data.get('modality_name'),
                        'distribution': loaded_data.get('distribution'),
                        'n_features': n_features
                    }

                    # Data-driven prior parameters fit_ntc used; absent in fits saved
                    # before they were recorded (prior sampling then omits the
                    # data-driven priors rather than approximating them).
                    if loaded_data.get('prior_params') is not None:
                        if getattr(self.model, 'ntc_prior_params', None) is None:
                            self.model.ntc_prior_params = {}
                        _pp = dict(loaded_data['prior_params'])
                        self.model.ntc_prior_params[mod_name] = pd.DataFrame(
                            {k: v for k, v in _pp.items() if k != 'feature_id'},
                            index=pd.Index(_pp['feature_id'], name='feature_id'),
                        )

                    if loaded_data.get('loss_ntc') is not None:
                        mod.loss_ntc = loaded_data['loss_ntc']
                        mod_loaded.append(f'loss({len(mod.loss_ntc)})')

                    if verbose:
                        print(f"[LOAD] {mod_name}.posterior_samples_ntc ({n_features} features) ← {posterior_path}")
                else:
                    # Old format without feature metadata — no alignment possible
                    mod.posterior_samples_ntc = loaded_data
                    if verbose:
                        print(f"[LOAD] {mod_name}.posterior_samples_ntc (old format) ← {posterior_path}")

                loaded[f'posterior_samples_ntc_{mod_name}'] = True
                mod_loaded.append(f'posterior({n_features or "?"} features)')

                # Extract and set specific alpha attributes from posterior_samples
                if 'alpha_y_add' in mod.posterior_samples_ntc:
                    if not hasattr(mod, 'alpha_y_prefit_add') or mod.alpha_y_prefit_add is None:
                        alpha_y_add = mod.posterior_samples_ntc['alpha_y_add']
                        if isinstance(alpha_y_add, torch.Tensor):
                            collapse_threshold = 4 if mod.distribution == 'multinomial' else 3
                            if alpha_y_add.ndim >= collapse_threshold:
                                alpha_y_add = alpha_y_add.mean(dim=0)
                        mod.alpha_y_prefit_add = alpha_y_add
                        if not hasattr(mod, 'alpha_y_prefit') or mod.alpha_y_prefit is None:
                            if mod.distribution != 'negbinom':
                                mod.alpha_y_prefit = alpha_y_add
                        if verbose:
                            print(f"[LOAD] {mod_name}.alpha_y_prefit_add ← extracted from posterior_samples_ntc")

                if 'alpha_y_mult' in mod.posterior_samples_ntc or 'alpha_y' in mod.posterior_samples_ntc:
                    alpha_y_mult_key = 'alpha_y_mult' if 'alpha_y_mult' in mod.posterior_samples_ntc else 'alpha_y'
                    if not hasattr(mod, 'alpha_y_prefit_mult') or mod.alpha_y_prefit_mult is None:
                        alpha_y_mult = mod.posterior_samples_ntc[alpha_y_mult_key]
                        if isinstance(alpha_y_mult, torch.Tensor) and alpha_y_mult.ndim >= 3:
                            alpha_y_mult = alpha_y_mult.mean(dim=0)
                        mod.alpha_y_prefit_mult = alpha_y_mult
                        if not hasattr(mod, 'alpha_y_prefit') or mod.alpha_y_prefit is None:
                            if mod.distribution == 'negbinom':
                                mod.alpha_y_prefit = alpha_y_mult
                        if verbose:
                            print(f"[LOAD] {mod_name}.alpha_y_prefit_mult ← extracted from posterior_samples_ntc")

            # ── alpha_y_prefit standalone file (align using names from posterior file) ──
            mod_path = os.path.join(input_dir, f'alpha_y_prefit_{mod_name}.pt')
            if os.path.exists(mod_path):
                alpha_y_to_set = _torch_load(mod_path, map_location=self.model.device)
                if isinstance(alpha_y_to_set, torch.Tensor):
                    collapse_threshold = 4 if mod.distribution == 'multinomial' else 3
                    if alpha_y_to_set.ndim >= collapse_threshold:
                        alpha_y_to_set = alpha_y_to_set.mean(dim=0)

                # Align if we have both saved and current feature names
                if (current_feature_names is not None and saved_feature_names is not None
                        and current_feature_names != saved_feature_names
                        and n_features_saved is not None):
                    dim = _detect_feature_dim(alpha_y_to_set, n_features_saved,
                                              **modality_feature_axis_kwargs(mod))
                    if dim is not None:
                        alpha_y_to_set, feat_mask = _align_tensor(
                            alpha_y_to_set, saved_feature_names, current_feature_names, dim)
                        _report_alignment(f"{mod_name} alpha_y_prefit",
                                          saved_feature_names, current_feature_names, feat_mask)
                        _check_nan_features(feat_mask, mod_name, mask_features)
                        if feat_mask is not None:
                            if not hasattr(mod, 'fitted_feature_mask'):
                                mod.fitted_feature_mask = feat_mask
                            if mask_features and not feat_mask.all():
                                alpha_y_to_set = _fill_nan_with_baseline(
                                    alpha_y_to_set, feat_mask, mod.distribution)

                mod.alpha_y_prefit = alpha_y_to_set
                if mod.distribution == 'negbinom':
                    mod.alpha_y_prefit_mult = alpha_y_to_set
                else:
                    mod.alpha_y_prefit_add = alpha_y_to_set

                loaded[f'alpha_y_prefit_{mod_name}'] = True
                mod_loaded.append('alpha_y')
                if verbose:
                    print(f"[LOAD] {mod_name}.alpha_y_prefit ← {mod_path}")

            if mod_loaded:
                loaded_summary.append(f"{mod_name}: {', '.join(mod_loaded)}")

        # ── cis gene from the primary modality's NTC fit (issue #23) ──
        # When fit_ntc() ran once for all genes (cis_gene unset) and the cis gene
        # was set before loading (at init or via add_cis_gene()), no
        # posterior_samples_ntc_cis.pt / alpha_x_prefit.pt exists: the cis gene's
        # results are a row of the primary modality's saved posterior. Find it by
        # any of the gene's identifiers and populate the cis modality from it.
        if _need_cis_fallback:
            # Primary modality not loaded in this call: read its saved file for the cis row
            self._load_cis_from_primary_ntc(
                self._read_saved_ntc(input_dir, self.model.primary_modality, lean),
                lean, loaded, loaded_summary, verbose)

        # Print summary
        print(f"[LOAD] NTC fit from {input_dir}" + (" (lean=True)" if lean else ""))
        if loaded_summary:
            print(f"[LOAD] Loaded: {'; '.join(loaded_summary)}")
        if lean:
            print("[LOAD] lean=True: posterior_samples_ntc holds point estimates "
                  "(median + 95% CI) only, not full posterior draws. Safe for "
                  "save_ntc_summary() and pipeline continuation; NOT safe for most "
                  "of bayesDREAM.plotting (will raise). Check modality.is_ntc_lean.")

        # Warn if alpha_y_prefit was not loaded for modalities that need it
        # Note: 'cis' modality doesn't need alpha_y_prefit (it uses alpha_x instead)
        modalities_missing_alpha_y = []
        for mod_name in modalities_to_load:
            # Skip 'cis' modality - it's for cis gene fitting, not trans fitting
            if mod_name == 'cis':
                continue
            mod = self.model.modalities[mod_name]
            if mod.alpha_y_prefit is None:
                modalities_missing_alpha_y.append(mod_name)

        if modalities_missing_alpha_y:
            import warnings
            warnings.warn(
                f"[WARNING] alpha_y_prefit was NOT loaded for modalities: {modalities_missing_alpha_y}. "
                f"This will cause fit_trans() to fail for these modalities. "
                f"Check that the following files exist in {input_dir}:\n"
                f"  - alpha_y_prefit.pt (legacy format for primary modality)\n"
                f"  - alpha_y_prefit_<modality>.pt (per-modality format)\n"
                f"  - posterior_samples_ntc_<modality>.pt (contains alpha_y in posterior samples)\n"
                f"If files are in a different directory, use load_ntc_fit(input_dir='path/to/saved/fit')",
                UserWarning
            )

        return loaded

    def load_cis_fit(self, input_dir: str = None, verbose: bool = False,
                     subset_cells: bool = False, lean: bool = False):
        """
        Load fitted cis parameters.

        Parameters
        ----------
        input_dir : str, optional
            Directory to load from. If None, uses self.model.output_dir.
        verbose : bool
            If True, print detailed loading information. Default False (summary only).
        lean : bool
            If True, collapse posterior_samples_cis to point estimates (median,
            plus `<key>_lower`/`<key>_upper` 2.5%/97.5% sibling keys) instead of
            keeping the full multi-sample tensors (e.g. x_true is `[n_samples,
            n_cells]` — the dominant cost for large cell counts). Safe for
            summary export (save_cis_summary) and pipeline continuation. NOT
            safe for most of bayesDREAM.plotting. See
            `bayesDREAM.io.load._reduce_posterior_samples` for details.
            If save_cis_fit() wrote a `posterior_samples_cis_lean.pt` companion
            file (automatic since it started doing so), that small file is read
            directly instead of the full multi-sample file — cutting peak
            memory/disk I/O during this call too, not just the steady-state
            footprint afterward. Falls back to loading the full file and
            reducing in-memory for fits saved before that existed.
            Default False (full load, unchanged behavior).

        Returns
        -------
        dict
            Loaded parameters (keys only, not full tensors)
        """
        if input_dir is None:
            input_dir = os.path.join(self.model.output_dir, self.model.label)

        loaded = {}
        loaded_summary = []

        # Current cell names for alignment
        current_cell_names = (self.model.meta['cell'].tolist()
                              if 'cell' in self.model.meta.columns else None)

        # Load posterior samples first so we have saved_cell_names for aligning x_true files
        saved_cell_names = None
        cis_gene = None

        posterior_path = os.path.join(input_dir, 'posterior_samples_cis.pt')

        # lean=True: prefer the small precomputed companion file (written
        # automatically by save_cis_fit), same rationale as load_ntc_fit above.
        _used_precomputed_lean = False
        if lean:
            lean_posterior_path = os.path.join(input_dir, 'posterior_samples_cis_lean.pt')
            if os.path.exists(lean_posterior_path):
                posterior_path = lean_posterior_path
                _used_precomputed_lean = True

        if os.path.exists(posterior_path):
            loaded_data = _torch_load(posterior_path, map_location=self.model.device)

            if isinstance(loaded_data, dict) and 'posterior_samples' in loaded_data:
                posterior_raw = loaded_data['posterior_samples']
                cis_gene = loaded_data.get('cis_gene')
                saved_cell_names = loaded_data.get('cell_names')

                # Align per-cell tensors in the posterior (x_true, log_x_true)
                if (current_cell_names is not None and saved_cell_names is not None
                        and current_cell_names != saved_cell_names):
                    # Pre-compute cell mask to check for missing cells
                    _saved_set = set(saved_cell_names)
                    _cell_mask_preview = torch.tensor(
                        [c in _saved_set for c in current_cell_names], dtype=torch.bool)

                    # Error or subset before doing any NaN alignment
                    _check_nan_cells(_cell_mask_preview, subset_cells)

                    if subset_cells and not _cell_mask_preview.all():
                        # Reduce model to only cells present in the saved fit
                        keep_cells = [c for c in current_cell_names if c in _saved_set]
                        _subset_model_cells_inplace(self.model, keep_cells)
                        current_cell_names = keep_cells
                        print(f"[LOAD] subset_cells=True: model reduced to "
                              f"{len(keep_cells)} cells present in saved cis fit.")

                    # Now align (if sets still differ, e.g. saved has cells not in current)
                    if current_cell_names != saved_cell_names:
                        n_cells_saved = len(saved_cell_names)
                        per_cell_keys = [k for k, v in posterior_raw.items()
                                         if isinstance(v, torch.Tensor)
                                         and v.shape[-1] == n_cells_saved]
                        cell_mask = None
                        for k in per_cell_keys:
                            posterior_raw[k], cell_mask = _align_tensor(
                                posterior_raw[k], saved_cell_names, current_cell_names,
                                dim=posterior_raw[k].ndim - 1)
                        if cell_mask is not None:
                            _report_alignment("cis posterior cells",
                                              saved_cell_names, current_cell_names, cell_mask)
                            self.model.fitted_cell_mask = cell_mask

                if lean and not _used_precomputed_lean:
                    print("[LOAD] posterior_samples_cis: no precomputed lean file found "
                          "(posterior_samples_cis_lean.pt) — this fit was saved before "
                          "automatic lean-file writing was added. Falling back to a full "
                          "load + in-memory reduction (same steady-state result, but does "
                          "not reduce peak memory/disk I/O during this load). Re-run "
                          "save_cis_fit() to write the lean file for next time.")
                    posterior_raw = _reduce_posterior_samples(posterior_raw)
                posterior_raw = _align_cis_guide_axis(
                    self.model, posterior_raw,
                    loaded_data.get('guide_axis_labels'),
                    loaded_data.get('mu_sigma_group_labels'),
                    loaded_data.get('mu_sigma_guide_groups'),
                )
                self.model.posterior_samples_cis = posterior_raw

                if loaded_data.get('feature_meta') is not None:
                    _ = pd.DataFrame(loaded_data['feature_meta'])  # available if needed

                loaded['posterior_samples_cis_metadata'] = {
                    'cis_gene': cis_gene,
                    'modality_name': loaded_data.get('modality_name'),
                }

                if loaded_data.get('loss_x') is not None:
                    self.model.loss_x = loaded_data['loss_x']
                    loaded_summary.append(f"loss_x({len(self.model.loss_x)})")

                if verbose:
                    print(f"[LOAD] posterior_samples_cis (cis_gene: {cis_gene}) ← {posterior_path}")
            else:
                # Old format without feature metadata — no alignment possible
                self.model.posterior_samples_cis = loaded_data
                if verbose:
                    print(f"[LOAD] posterior_samples_cis (old format) ← {posterior_path}")

            loaded['posterior_samples_cis'] = True
            loaded_summary.append("posterior_cis" + (f" ({cis_gene})" if cis_gene else ""))

        # Load x_true (standalone file — align by cell if names available)
        # Note: if subset_cells=True was applied above, current_cell_names is already reduced
        x_true_path = os.path.join(input_dir, 'x_true.pt')
        if os.path.exists(x_true_path):
            x_true = _torch_load(x_true_path, map_location=self.model.device)
            if isinstance(x_true, torch.Tensor) and x_true.ndim >= 2:
                # median, not mean, to match fit_cis()'s own point-estimate convention
                # (posterior_samples_x['x_true'].median(dim=0)) -- this branch only
                # fires for a legacy x_true.pt saved as the full [n_samples, n_cells]
                # posterior instead of the already-reduced 1D point estimate
                # save_cis_fit() writes today.
                x_true = x_true.median(dim=0).values
            if (current_cell_names is not None and saved_cell_names is not None
                    and current_cell_names != saved_cell_names
                    and x_true.ndim == 1 and x_true.shape[0] == len(saved_cell_names)):
                # Check only — subset was already handled above (or will raise)
                _saved_set = set(saved_cell_names)
                _mask = torch.tensor([c in _saved_set for c in current_cell_names], dtype=torch.bool)
                _check_nan_cells(_mask, subset_cells)
                x_true, cell_mask = _align_cell_tensor(x_true, saved_cell_names, current_cell_names)
                _report_alignment("x_true cells", saved_cell_names, current_cell_names, cell_mask)
                if cell_mask is not None and not hasattr(self.model, 'fitted_cell_mask'):
                    self.model.fitted_cell_mask = cell_mask
            self.model.x_true = x_true
            loaded['x_true'] = True
            loaded_summary.append('x_true')
            if verbose:
                print(f"[LOAD] x_true ← {x_true_path}")

        # Load log2_x_true (standalone file — align by cell if names available)
        log2_x_true_path = os.path.join(input_dir, 'log2_x_true.pt')
        if os.path.exists(log2_x_true_path):
            log2_x_true = _torch_load(log2_x_true_path, map_location=self.model.device)
            if isinstance(log2_x_true, torch.Tensor) and log2_x_true.ndim >= 2:
                # median, not mean -- same legacy-format fallback as x_true above
                log2_x_true = log2_x_true.median(dim=0).values
            if (current_cell_names is not None and saved_cell_names is not None
                    and current_cell_names != saved_cell_names
                    and log2_x_true.ndim == 1 and log2_x_true.shape[0] == len(saved_cell_names)):
                log2_x_true, _ = _align_cell_tensor(log2_x_true, saved_cell_names, current_cell_names)
            self.model.log2_x_true = log2_x_true
            loaded['log2_x_true'] = True
            loaded_summary.append('log2_x_true')
            if verbose:
                print(f"[LOAD] log2_x_true ← {log2_x_true_path}")

        # Extract log2_x_true from posterior_samples_cis if not already loaded
        if not hasattr(self.model, 'log2_x_true') or self.model.log2_x_true is None:
            if (hasattr(self.model, 'posterior_samples_cis')
                    and self.model.posterior_samples_cis is not None
                    and 'log_x_true' in self.model.posterior_samples_cis):
                log_x_true = self.model.posterior_samples_cis['log_x_true']
                if isinstance(log_x_true, torch.Tensor) and log_x_true.ndim >= 2:
                    # median, not mean -- same point-estimate convention as x_true above
                    log_x_true = log_x_true.median(dim=0).values
                self.model.log2_x_true = log_x_true
                loaded['log2_x_true'] = True
                if verbose:
                    print(f"[LOAD] log2_x_true ← extracted from posterior_samples_cis")
            elif hasattr(self.model, 'x_true') and self.model.x_true is not None:
                self.model.log2_x_true = torch.log2(self.model.x_true.clamp(min=1e-12))
                loaded['log2_x_true'] = True
                if verbose:
                    print(f"[LOAD] log2_x_true ← computed from x_true")

        # Print summary
        print(f"[LOAD] Cis fit from {input_dir}" + (" (lean=True)" if lean else ""))
        if loaded_summary:
            print(f"[LOAD] Loaded: {', '.join(loaded_summary)}")
        if lean:
            print("[LOAD] lean=True: posterior_samples_cis holds point estimates "
                  "(median + 95% CI) only, not full posterior draws. Safe for "
                  "save_cis_summary() and pipeline continuation; NOT safe for most "
                  "of bayesDREAM.plotting (will raise). Check model.is_cis_lean.")

        return loaded


    def load_trans_fit(self, input_dir: str = None, modalities: list = None, verbose: bool = False,
                       subset_features: bool = False, lean: bool = False):
        """
        Load fitted trans parameters.

        Parameters
        ----------
        input_dir : str, optional
            Directory to load from. If None, uses self.model.output_dir.
        modalities : list of str, optional
            List of modality names to load. If None, attempts to load all existing modalities.
            Example: ['gene', 'atac']
        verbose : bool
            If True, print detailed loading information. Default False (summary only).
        subset_features : bool
            If False (default), raise an error when the current modality contains features
            that were not present in the saved trans fit (would introduce NaN posteriors).
            If True, subset the modality in-place to only the features present in the saved
            fit so that loading proceeds without NaNs.
        lean : bool
            Not yet implemented. Unlike posterior_samples_ntc/posterior_samples_cis,
            nearly every column save_trans_summary() produces (Hill/derivative
            evaluations, inflection points, log2fc, Bayesian FDR/q-values) is
            computed by evaluating a nonlinear function of several Hill
            parameters *per posterior draw* and only taking quantiles at the
            end — collapsing alpha/Vmax/K/n/A/beta to marginal medians+CI
            first would silently give wrong CIs and wrong FDR (they depend on
            the joint per-draw correlation across parameters, not just their
            marginals). A correct lean mode here would need to precompute the
            full save_trans_summary() output at load time and keep only that
            table, which is a larger, separate piece of work. Raises
            NotImplementedError if True.

        Returns
        -------
        dict
            Loaded parameters (keys only, not full tensors)
        """
        if lean:
            raise NotImplementedError(
                "load_trans_fit(lean=True) is not implemented. Nearly all "
                "save_trans_summary() columns (Hill evaluations, derivative "
                "roots, inflection points, log2fc, Bayesian FDR/q-values) "
                "require the full joint per-draw posterior samples of alpha, "
                "beta, Vmax_a, Vmax_b, K_a, K_b, n_a, n_b, A, etc. — collapsing "
                "them to marginal medians/CI first would silently produce "
                "incorrect CIs and FDR. Use lean=False (full load) for trans."
            )

        if input_dir is None:
            input_dir = os.path.join(self.model.output_dir, self.model.label)

        loaded = {}
        loaded_summary = []

        # Determine which modalities to load
        if modalities is None:
            modalities_to_load = list(self.model.modalities.keys())
        else:
            # Validate requested modalities
            invalid = set(modalities) - set(self.model.modalities.keys())
            if invalid:
                raise ValueError(f"Unknown modalities: {invalid}. Available: {list(self.model.modalities.keys())}")
            modalities_to_load = modalities

        # Automatically load model-level parameters if primary modality is included
        should_load_model_level = self.model.primary_modality in modalities_to_load

        def _load_trans_posterior(loaded_data, label, n_features_hint=None):
            """
            Parse a trans posterior file and align features to current modality.
            Returns (posterior_dict, n_features, feat_mask, extra_meta).

            When features in the current modality are missing from the saved fit
            (would introduce NaN posteriors):
              - subset_features=False: raises ValueError
              - subset_features=True:  subsets the modality in-place to fitted features
            """
            if not (isinstance(loaded_data, dict) and 'posterior_samples' in loaded_data):
                # Old format — no alignment possible
                return loaded_data, None, None, {}

            posterior_raw = loaded_data['posterior_samples']
            n_features = loaded_data.get('n_features') or n_features_hint
            saved_names = loaded_data.get('feature_ids', loaded_data.get('feature_names'))
            mod_name_saved = loaded_data.get('modality_name')
            feat_mask = None

            # Align to current modality features if possible
            if mod_name_saved and mod_name_saved in self.model.modalities:
                mod = self.model.modalities[mod_name_saved]
                cur_names = (mod.feature_ids
                             if mod.feature_ids is not None
                             else (list(mod.feature_meta.index)
                                   if mod.feature_meta is not None else None))
                if (cur_names is not None and saved_names is not None
                        and cur_names != saved_names and n_features is not None):
                    posterior_raw, feat_mask = _align_posterior_features(
                        posterior_raw, saved_names, cur_names, n_features,
                        **modality_feature_axis_kwargs(mod))
                    _report_alignment(f"{label} features", saved_names, cur_names, feat_mask)

                    if feat_mask is not None:
                        n_missing = int((~feat_mask).sum())
                        if n_missing > 0:
                            if not subset_features:
                                raise ValueError(
                                    f"[LOAD] {mod_name_saved}: {n_missing} feature(s) in the current "
                                    f"modality were not present in the saved trans fit and would "
                                    f"receive NaN posterior values.\n"
                                    f"Options:\n"
                                    f"  • load_trans_fit(..., subset_features=True)  — subset the "
                                    f"modality to only features present in the saved fit.\n"
                                    f"  • Rerun fit_trans() on the current feature set to produce "
                                    f"a matching fit."
                                )
                            else:
                                # Subset the modality in-place to fitted features only
                                import numpy as _np
                                mask_np = feat_mask.numpy()
                                # alpha_y_prefit_mult/_add and posterior_samples_ntc were
                                # loaded earlier via load_ntc_fit() and are still sized to
                                # the FULL (pre-subset) feature count -- without this, a
                                # later fit_trans() call divides a [..., n_kept]-shaped
                                # tensor by a [..., T]-shaped alpha_y_expanded and crashes
                                # with a shape mismatch. exclude_trans_genes() already
                                # solves this exact problem via the same helper (see
                                # model.py's _trim_feature_axis_in_posteriors); this branch
                                # just never called it. Confirmed via a real
                                # "RuntimeError: The size of tensor a (89) must match the
                                # size of tensor b (91)" traceback, 2026-08-14.
                                self.model._trim_feature_axis_in_posteriors(
                                    mod, _np.where(mask_np)[0], mask_np.shape[0])
                                # Subset counts
                                if mod.counts is not None:
                                    if hasattr(mod.counts, 'toarray'):
                                        arr = mod.counts.toarray()
                                    else:
                                        arr = mod.counts
                                    if mod.cells_axis == 1:
                                        mod.counts = arr[mask_np, :]
                                    else:
                                        mod.counts = arr[:, mask_np]
                                # Subset denominator (binomial)
                                if mod.denominator is not None:
                                    denom = mod.denominator
                                    if hasattr(denom, 'toarray'):
                                        denom = denom.toarray()
                                    if mod.cells_axis == 1:
                                        mod.denominator = denom[mask_np, :]
                                    else:
                                        mod.denominator = denom[:, mask_np]
                                # Subset feature_ids
                                if mod.feature_ids is not None:
                                    mod.feature_ids = [mod.feature_ids[i]
                                                         for i, m in enumerate(mask_np) if m]
                                # Subset feature_meta
                                if mod.feature_meta is not None:
                                    mod.feature_meta = mod.feature_meta.iloc[mask_np].reset_index(drop=True)
                                # Also subset the (now-realigned) posterior NaN positions no longer exist
                                # Re-extract without NaN fill: just index the posterior keys directly
                                saved_idx = [i for i, n in enumerate(saved_names) if n in set(cur_names)]
                                n_kept = int(mask_np.sum())
                                print(f"[LOAD] {mod_name_saved}: subset_features=True — modality "
                                      f"subsetted to {n_kept} features present in saved trans fit "
                                      f"(dropped {n_missing}).")
                                # Re-align posteriors with the subsetted modality (no NaNs now)
                                new_cur_names = (mod.feature_ids
                                                 if mod.feature_ids is not None
                                                 else [cur_names[i] for i, m in enumerate(mask_np) if m])
                                posterior_raw, feat_mask = _align_posterior_features(
                                    loaded_data['posterior_samples'], saved_names, new_cur_names, n_features,
                                    **modality_feature_axis_kwargs(mod))
                                # feat_mask should now be all True
                        mod.fitted_feature_mask = feat_mask

            extra = {
                'modality_name': mod_name_saved,
                'distribution': loaded_data.get('distribution'),
                'n_features': n_features,
                'cis_gene': loaded_data.get('cis_gene'),
            }
            return posterior_raw, n_features, feat_mask, extra

        # Load model-level posterior samples (when primary modality is being loaded)
        if should_load_model_level:
            posterior_path = os.path.join(input_dir, f'posterior_samples_trans_{self.model.primary_modality}.pt')
            if not os.path.exists(posterior_path):
                posterior_path = os.path.join(input_dir, 'posterior_samples_trans.pt')

            if os.path.exists(posterior_path):
                loaded_data = _torch_load(posterior_path, map_location=self.model.device)
                if isinstance(loaded_data, dict) and 'posterior_samples' in loaded_data:
                    posterior_dict, n_features, _, extra = _load_trans_posterior(
                        loaded_data, f"trans {self.model.primary_modality}")
                    self.model._set_posterior_samples_trans(posterior_dict)
                    loaded['posterior_samples_trans'] = True
                    loaded['posterior_samples_trans_metadata'] = extra
                    if loaded_data.get('losses_trans') is not None:
                        self.model.losses_trans = loaded_data['losses_trans']
                    if loaded_data.get('trans_prior_params') is not None:
                        self.model.trans_prior_params = loaded_data['trans_prior_params']
                    if loaded_data.get('trans_x_input') is not None:
                        self.model.trans_x_input = loaded_data['trans_x_input']
                    if verbose:
                        print(f"[LOAD] posterior_samples_trans (modality: {extra.get('modality_name')}, "
                              f"{extra.get('n_features')} features) ← {posterior_path}")
                else:
                    self.model._set_posterior_samples_trans(loaded_data)
                    loaded['posterior_samples_trans'] = True
                    if verbose:
                        print(f"[LOAD] posterior_samples_trans (legacy format) ← {posterior_path}")

        # Load per-modality posterior samples
        for mod_name in modalities_to_load:
            mod_path = os.path.join(input_dir, f'posterior_samples_trans_{mod_name}.pt')
            if os.path.exists(mod_path):
                loaded_data = _torch_load(mod_path, map_location=self.model.device)
                mod_loaded = []
                n_features = None

                if isinstance(loaded_data, dict) and 'posterior_samples' in loaded_data:
                    posterior_dict, n_features, _, extra = _load_trans_posterior(
                        loaded_data, f"trans {mod_name}")
                    self.model.modalities[mod_name].posterior_samples_trans = posterior_dict
                    loaded[f'posterior_samples_trans_{mod_name}_metadata'] = extra

                    if loaded_data.get('losses_trans') is not None:
                        self.model.modalities[mod_name].losses_trans = loaded_data['losses_trans']
                        mod_loaded.append(f"loss({len(self.model.modalities[mod_name].losses_trans)})")
                    if loaded_data.get('trans_prior_params') is not None:
                        self.model.modalities[mod_name].trans_prior_params = loaded_data['trans_prior_params']
                    if loaded_data.get('trans_x_input') is not None:
                        self.model.modalities[mod_name].trans_x_input = loaded_data['trans_x_input']

                    if verbose:
                        print(f"[LOAD] {mod_name}.posterior_samples_trans "
                              f"(distribution: {extra.get('distribution')}, {n_features} features) ← {mod_path}")
                else:
                    self.model.modalities[mod_name].posterior_samples_trans = loaded_data
                    if verbose:
                        print(f"[LOAD] {mod_name}.posterior_samples_trans (legacy format) ← {mod_path}")

                loaded[f'posterior_samples_trans_{mod_name}'] = True
                mod_loaded.append(f"posterior({n_features or '?'} features)")
                loaded_summary.append(f"{mod_name}: {', '.join(mod_loaded)}")

        # Print summary
        print(f"[LOAD] Trans fit from {input_dir}")
        if loaded_summary:
            print(f"[LOAD] Loaded: {'; '.join(loaded_summary)}")

        return loaded
