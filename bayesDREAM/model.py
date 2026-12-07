"""
bayesDREAM: Bayesian Dosage Response Effects Across Modalities

Core implementation for bayesDREAM - a three-step Bayesian framework for modeling
perturbation effects across multiple molecular modalities:

1. fit_ntc() - Fit NTC cells to estimate gene-specific overdispersion and batch effects
2. fit_cis() - Model direct effects on targeted genes
3. fit_trans() - Model downstream effects as dose-response functions

The bayesDREAM class combines:
- _BayesDREAMCore: Base fitting infrastructure
- Modality mixins: Methods for adding different data types (transcripts, splicing, ATAC, custom)
"""

import functools
import warnings
from typing import Dict, Optional
import numpy as np
from .plotting.model_plots import ModelPlottingMixin as _ModelPlottingMixin
from .diagnostics import DiagnosticsMixin as _DiagnosticsMixin
import pandas as pd
import torch

from .core import _BayesDREAMCore
from .modality import Modality
from .utils import locate_feature
from .modalities import (
    TranscriptModalityMixin,
    SplicingModalityMixin,
    ATACModalityMixin,
    CustomModalityMixin,
    PlottingMixin
)
from .plotting.colors import ColorScheme

warnings.simplefilter(action="ignore", category=FutureWarning)


class bayesDREAM(
    PlottingMixin,
    TranscriptModalityMixin,
    SplicingModalityMixin,
    ATACModalityMixin,
    CustomModalityMixin,
    _BayesDREAMCore
):
    """
    bayesDREAM: Bayesian Dosage Response Effects Across Modalities

    A three-step Bayesian framework for modeling perturbation effects across
    multiple molecular modalities including genes, transcripts, splicing, and
    custom measurements.

    Supports:
    - Gene counts (negbinom) - the default/primary modality
    - Transcript counts (negbinom or multinomial for isoform usage)
    - Splice junction counts with donor/acceptor/exon skipping (multinomial/binomial)
    - ATAC-seq peaks (negbinom or binomial)
    - Custom modalities with user-specified distributions

    Attributes
    ----------
    modalities : Dict[str, Modality]
        Dictionary of all modalities. 'gene' is the primary modality.
    primary_modality : str
        Name of primary modality used for cis/trans analysis (default: 'gene')
    """

    def __init__(
        self,
        meta: pd.DataFrame,
        counts: pd.DataFrame = None,
        modality_name: str = 'gene',
        feature_meta: pd.DataFrame = None,
        feature_name_col: str = None,
        feature_names: list = None,
        cis_gene: str = None,
        cis_feature: str = None,
        guide_assignment: np.ndarray = None,
        guide_meta: pd.DataFrame = None,
        guide_target: pd.DataFrame = None,
        guide_covariates: list = None,
        guide_covariates_ntc: list = None,
        sum_factor_col: str = 'sum_factor',
        output_dir: str = "./model_out",
        label: str = None,
        device: str = None,
        random_seed: int = 2402,
        cores: int = 1,
        exclude_targets: list = None,
        exclude_guides: list = None,
        require_ntc: bool = True,
        min_count: int = 1,
        color_scheme: 'ColorScheme' = None,
        cis_only: bool = False,
    ):
        """
        Initialize bayesDREAM.

        Parameters
        ----------
        meta : pd.DataFrame
            Cell-level metadata with columns: cell, guide, sum_factor, etc. A 'target'
            column is required unless guide_target is supplied instead (see below).
        counts : pd.DataFrame, np.ndarray, or scipy.sparse matrix, optional
            Count matrix for the primary modality (features × cells). This will be used
            for trans modeling and must represent negbinom count data.

            Accepts:
            - pd.DataFrame: Features as index, cells as columns
            - np.ndarray or scipy.sparse matrix: Features as rows, cells as columns
              (requires feature_meta to map feature names)

            The modality_name parameter determines how this data is interpreted:
            - 'gene': Gene expression counts (most common)
            - 'atac': ATAC-seq peak counts
            - Custom name: User-defined count modality

            Additional modalities can be added after initialization using add_*_modality() methods.
        modality_name : str, default='gene'
            Name/type of the primary modality provided in counts parameter.

            Pre-set types:
            - 'gene': Gene expression (default, use with feature_meta for gene annotations)
            - 'atac': ATAC-seq peaks

            Custom types:
            - Any string: Creates a custom negbinom modality with that name

            The primary modality MUST be negative binomial (count data) for cis/trans modeling.
        feature_meta : pd.DataFrame, optional
            Feature-level metadata for the primary modality.

            For modality_name='gene':
            - Recommended columns: 'gene', 'gene_name', 'gene_id'
            - If not provided, minimal metadata created from counts.index

            For other modalities:
            - Should contain relevant feature annotations
            - If not provided, minimal metadata created from counts.index
        feature_name_col : str, optional
            Column of `feature_meta` to use as the authoritative per-feature
            identifier (`feature_id`) for the primary modality. Mutually
            exclusive with `feature_names` — passing both raises ValueError.
            Requires `feature_meta` to be provided. Every value in this
            column must be a non-null string and unique; violations raise
            ValueError. See `Modality.__init__`'s "Feature identity
            resolution" docstring section for the full priority used when
            neither this nor `feature_names` is given.
        feature_names : list of str, optional
            Explicit feature_id list for the primary modality, one entry per
            feature (length must match `counts`'s feature count). Mutually
            exclusive with `feature_name_col`. Every value must be a
            non-null string and unique; violations raise ValueError.
        cis_gene : str, optional
            Feature to extract as 'cis' modality. When modality_name='gene', this is
            a gene name (e.g., 'GFI1B'). For other modality types, use cis_feature instead.

            The cis feature will be:
            1. Extracted as a separate 'cis' modality (1 feature)
            2. Removed from the primary modality (which becomes trans-only)
            3. Used for cis effect modeling in fit_cis()

            May be omitted — in single-guide mode, high-MOI mode, and single-guide
            mode with a ``guide_target`` mapping alike — to defer commitment. When
            omitted: no 'cis' modality is created, no cells are subset by target,
            and ``label`` must be provided explicitly (it normally defaults to the
            gene name). Call ``fit_ntc()`` (once, shared across candidate cis genes)
            and then ``add_cis_gene(gene)`` later to commit to a specific gene,
            extract its 'cis' modality, and subset to NTC + that gene's cells before
            calling ``fit_cis()``. See ``add_cis_gene()`` for the full behavior.
        cis_feature : str, optional
            Alternative to cis_gene for non-gene modalities. Specifies which feature
            to extract as the 'cis' modality.
        guide_assignment : np.ndarray, optional
            Binary matrix (cells × guides) for high MOI mode. Each cell can have
            multiple guides. If provided, meta should NOT have 'guide' or 'target'
            columns. Must be provided together with guide_meta.
        guide_meta : pd.DataFrame, optional
            Guide metadata for high MOI mode. Required columns: 'guide', 'target'.
            Must be provided together with guide_assignment. Index should match
            guide order in guide_assignment matrix.
        guide_target : pd.DataFrame, optional
            Many-to-many guide-target mapping: rows of {'guide', 'target'}, with
            multiple rows allowed per guide (e.g. a guide with an ambiguous or
            off-target effect on more than one gene).

            High MOI mode: overrides guide_meta['target'] if both are given.

            Single-guide mode: lets meta omit the 'target' column entirely — each
            cell's target is looked up from its 'guide' column against this mapping,
            resolving to cis_gene if cis_gene is among the guide's plausible targets,
            else 'ntc' if any plausible target is an NTC variant, else 'other'
            (dropped). Because resolution depends on cis_gene, the same guide_target
            mapping can be reused across separate cis-gene fits without editing meta.
        guide_covariates : list, optional
            Covariates that split non-NTC guides into separate guide effects
            (e.g., ['cell_line', 'batch'])
        guide_covariates_ntc : list, optional
            Covariates that split NTC guides into separate guide effects. Used instead
            of guide_covariates for NTC guides (the two lists are never combined).
            Default: [] (NTC guides not split).
        sum_factor_col : str, default='sum_factor'
            Column name in meta containing size factors
        output_dir : str, default="./model_out"
            Output directory for saving results
        label : str, optional
            Run label for organizing outputs. Defaults to the gene name when
            cis_gene is given. Required (raises ValueError) when cis_gene is
            omitted, since there is then no gene name to default to.
        device : str, optional
            'cpu' or 'cuda'. If None, auto-detects.
        random_seed : int, default=2402
            Random seed for reproducibility
        cores : int, default=1
            Number of CPU cores for parallel operations
        color_scheme : ColorScheme, optional
            Color scheme for visualizations. If None, auto-built from model
            metadata via ``ColorScheme.from_model(self)`` after initialization.
            Can also be set later via ``set_color_scheme()``.
        cis_only : bool, default=False
            Allow the primary modality to end up with ZERO trans genes after
            cis-gene extraction (e.g. counts pre-subsetted upstream to just the
            one cis gene, for a cheap cis-only fit). Without this, providing
            counts containing only the cis gene raises ``ValueError: No genes
            left after filtering!`` — this flag opts in to that instead of
            treating it as an error. Sets ``self.cis_only = True``, which
            ``fit_ntc()`` checks to warn that fitting overdispersion fresh
            from a single gene's NTC expression is very unstable; prefer
            ``load_ntc_fit()`` from a fuller-panel run's saved output instead
            (this still works normally — feature-alignment when loading
            doesn't require the current and saved panels to match in size).
            The deferred cis_gene workflow (``cis_gene=None`` at construction,
            ``add_cis_gene()`` later) already tolerates this same "zero trans
            genes left" outcome without needing this flag — it has no
            equivalent raise — and ``add_cis_gene()`` sets ``self.cis_only``
            automatically when it detects the same outcome, so the fit_ntc()
            warning fires there too.

        Raises
        ------
        ValueError
            - If cis_feature is specified but counts is None
            - If cis_feature not found in counts
            - If cis_feature has zero variance
            - If primary modality would be empty after filtering

        Examples
        --------
        Basic gene expression analysis:
        >>> model = bayesDREAM(
        ...     meta=cell_metadata,
        ...     counts=gene_counts,
        ...     cis_gene='GFI1B'
        ... )

        With gene metadata:
        >>> model = bayesDREAM(
        ...     meta=cell_metadata,
        ...     counts=gene_counts,
        ...     feature_meta=gene_metadata,
        ...     cis_gene='GFI1B',
        ...     guide_covariates=['cell_line']
        ... )

        ATAC-seq analysis:
        >>> model = bayesDREAM(
        ...     meta=cell_metadata,
        ...     counts=atac_counts,
        ...     modality_name='atac',
        ...     feature_meta=peak_metadata,
        ...     cis_feature='chr9:132283881-132284881'
        ... )

        Custom modality:
        >>> model = bayesDREAM(
        ...     meta=cell_metadata,
        ...     counts=my_counts,
        ...     modality_name='my_custom_modality',
        ...     cis_feature='feature_123'
        ... )

        Deferred cis gene (fit_ntc() once, shared across candidate cis genes):
        >>> model = bayesDREAM(
        ...     meta=cell_metadata,
        ...     counts=gene_counts,
        ...     label='run1',  # required: no cis_gene to default to
        ... )
        >>> model.set_technical_groups(['cell_line'])
        >>> model.fit_ntc(sum_factor_col='sum_factor')
        >>> model.add_cis_gene('GFI1B')  # commits to a cis gene; subsets to NTC + GFI1B
        >>> model.fit_cis(sum_factor_col='sum_factor')

        Notes
        -----
        - The 'cis' modality is ONLY extracted during initialization from the primary modality
        - When you call add_*_modality() methods later, NO cis extraction occurs
        - The primary modality MUST be negbinom (count data) for cis/trans modeling
        - Additional modalities (transcripts, splicing, etc.) are added via add_*_modality() methods
        - cis_gene may be deferred (omitted here) in single-guide mode, high-MOI mode,
          and single-guide mode with a guide_target mapping — see add_cis_gene()
        """
        self.modalities = {}

        cis_feature = self._resolve_cis_feature_alias(
            cis_gene,
            cis_feature,
            modality_name,
            feature_name_col,
            feature_names,
        )
        self.min_count = min_count
        self.cis_only = cis_only
        counts_for_base = counts

        if cis_feature is not None and counts is None:
            raise ValueError("Cannot specify cis_feature without providing counts")

        cis_numeric_idx = self._extract_cis_modality_if_needed(
            counts,
            cis_feature,
            modality_name,
            feature_meta,
            meta,
            feature_name_col,
            feature_names,
        )

        self._create_primary_modality(
            counts,
            modality_name,
            cis_feature,
            cis_numeric_idx,
            feature_meta,
            meta,
            min_count,
            cis_only,
            feature_name_col,
            feature_names,
        )

        self.primary_modality = modality_name
        self._validate_primary_modality(modality_name, counts)

        primary_counts, gene_meta_for_base = self._prepare_base_counts_for_core(
            counts_for_base,
            modality_name,
            feature_meta,
        )

        super().__init__(
            meta=meta,
            counts=primary_counts,
            gene_meta=gene_meta_for_base,
            cis_gene=cis_feature,
            guide_assignment=guide_assignment,
            guide_meta=guide_meta,
            guide_target=guide_target,
            guide_covariates=guide_covariates,
            guide_covariates_ntc=guide_covariates_ntc,
            sum_factor_col=sum_factor_col,
            output_dir=output_dir,
            label=label,
            device=device,
            random_seed=random_seed,
            cores=cores,
            exclude_targets=exclude_targets,
            exclude_guides=exclude_guides,
            require_ntc=require_ntc
        )

        self._subset_modalities_to_valid_cells()
        self._log_modalities()

        self._sum_factor_col = sum_factor_col
        self._init_sum_factors(sum_factor_col)

        if color_scheme is not None:
            self.color_scheme = color_scheme
        else:
            self.color_scheme = ColorScheme.from_model(self)

    def _resolve_cis_feature_alias(
        self,
        cis_gene,
        cis_feature,
        modality_name,
        feature_name_col,
        feature_names,
    ):
        """Normalize the user-facing cis-gene/cis-feature input."""
        if feature_name_col is not None and feature_names is not None:
            raise ValueError("Provide either feature_name_col or feature_names, not both.")

        if cis_gene is not None and cis_feature is not None:
            raise ValueError("Provide either cis_gene or cis_feature, not both")
        if cis_gene is not None:
            if modality_name != 'gene':
                warnings.warn(
                    f"cis_gene parameter is intended for modality_name='gene'. "
                    f"You have modality_name='{modality_name}'. Use cis_feature instead.",
                    UserWarning
                )
            return cis_gene
        return cis_feature

    def _extract_cis_modality_if_needed(
        self,
        counts,
        cis_feature,
        modality_name,
        feature_meta,
        meta,
        feature_name_col,
        feature_names,
    ):
        """Create the cis modality if a cis feature was requested."""
        if counts is None or cis_feature is None:
            return None
        if modality_name == 'gene':
            return self._extract_cis_from_gene(
                counts, cis_feature, feature_meta, meta,
                feature_name_col=feature_name_col, feature_names=feature_names,
            )[1]
        return self._extract_cis_generic(
            counts, cis_feature, modality_name, feature_meta, meta,
            feature_name_col=feature_name_col, feature_names=feature_names,
        )[1]

    def _create_primary_modality(
        self,
        counts,
        modality_name,
        cis_feature,
        cis_numeric_idx,
        feature_meta,
        meta,
        min_count,
        cis_only,
        feature_name_col,
        feature_names,
    ):
        """Create the primary modality after resolving cis extraction."""
        if counts is None:
            return
        if modality_name == 'gene':
            self._create_gene_modality(
                counts, cis_feature, cis_numeric_idx, gene_meta=feature_meta, meta=meta,
                min_count=min_count, cis_only=cis_only,
                feature_name_col=feature_name_col, feature_names=feature_names,
            )
        else:
            self._create_negbinom_modality(
                counts, modality_name, cis_feature, cis_numeric_idx, feature_meta, meta,
                min_count=min_count,
                feature_name_col=feature_name_col, feature_names=feature_names,
            )

    def _validate_primary_modality(self, modality_name, counts):
        """Ensure the primary modality is a valid negative-binomial count modality."""
        if modality_name in self.modalities:
            primary_distribution = self.modalities[modality_name].distribution
            if primary_distribution != 'negbinom':
                raise ValueError(
                    f"Primary modality '{modality_name}' has distribution '{primary_distribution}', "
                    f"but bayesDREAM requires primary modality to be 'negbinom' for cis/trans modeling. "
                    f"The primary modality must represent count data that follows a negative binomial distribution."
                )
        elif counts is None:
            warnings.warn(
                f"No counts provided during initialization. Primary modality '{modality_name}' must be added "
                f"via add_custom_modality() with distribution='negbinom' before fitting.",
                UserWarning
            )

    def _prepare_base_counts_for_core(self, counts_for_base, modality_name, feature_meta):
        """Get the correct raw counts and base gene_meta for the core initializer."""
        if counts_for_base is None:
            if modality_name in self.modalities:
                mod = self.modalities[modality_name]
                primary_counts = mod.counts
            else:
                primary_counts = np.ones((1, 1))
        else:
            primary_counts = counts_for_base
        gene_meta_for_base = feature_meta if modality_name == 'gene' else None
        return primary_counts, gene_meta_for_base

    def _subset_modalities_to_valid_cells(self):
        """Subset each modality to the cells retained by the core initializer."""
        valid_cells = self.meta['cell'].tolist()
        for mod_name in list(self.modalities.keys()):
            mod = self.modalities[mod_name]
            if mod.cell_names is not None:
                cell_indices = [i for i, c in enumerate(mod.cell_names) if c in valid_cells]
                if len(cell_indices) < len(mod.cell_names):
                    self.modalities[mod_name] = mod.get_cell_subset(cell_indices)

    def _log_modalities(self):
        """Print the initialized modality summary."""
        print(f"bayesDREAM: label={self.label}, device={self.device}, {len(self.modalities)} modalities")
        for name, mod in self.modalities.items():
            print(f"  - {name}: {mod}")

    def set_color_scheme(self, color_scheme: 'ColorScheme'):
        """
        Replace the model's color scheme.

        Parameters
        ----------
        color_scheme : ColorScheme
            New color scheme to use for all visualizations.
        """
        self.color_scheme = color_scheme

    # ------------------------------------------------------------------
    # Deferred cis-gene specification
    # ------------------------------------------------------------------

    def add_cis_gene(self, cis_gene: str, allow_ntc_only: bool = False) -> None:
        """
        Specify the cis gene after initialization and prepare the model for cis/trans fitting.

        Intended for workflows where fit_ntc() (and optionally adjust_ntc_sum_factor())
        should be run once before the cis gene is committed, avoiding a separate technical-fit
        run per gene.

        The method:
        1. Finds and extracts the cis gene from the primary modality, creating the 'cis' modality.
        2. In high-MOI mode, or single-guide mode with a ``guide_target`` mapping supplied at
           init: reclassifies any cell whose guide(s) target ``cis_gene`` from 'ntc'/'other' to
           ``cis_gene`` (excluded cells are never reclassified). In high-MOI mode this also
           prunes guide_assignment/guide_meta/guide_targets_dict down to NTC + cis-gene guides.
        3. Subsets cells to NTC + cis-targeting cells only. Rebuilding each modality on the
           retained cells drops features that became zero-count or zero-variance there; if
           fit_ntc() has already been run, the stored NTC results (posterior_samples_ntc,
           alpha_y_prefit_*) are trimmed to the surviving features by feature id. Raises if
           the cis gene itself is zero-count or constant across the retained cells.
        4. (see 3)
        5. If fit_ntc() has already been run, extracts the cis gene's overdispersion parameters
           from the primary modality posteriors into the 'cis' modality (equivalent to having
           set cis_gene at init time).
        6. Recomputes guide_code for compact indexing over the retained cells (single-guide mode
           only — stays -1 in high-MOI mode, matching eager-init behavior).
        7. Reinitialises sum_factors on the (now-final) cell set.

        Supported in both single-guide and high-MOI mode. In high-MOI mode, ``fit_ntc()`` should
        typically be run before this call (with cis_gene left unset, ``fit_ntc()`` defaults to
        using all cells — see its ``use_all_cells`` parameter). Single-guide mode with a
        ``guide_target`` mapping behaves the same way for deferred-cis-gene reclassification.

        Parameters
        ----------
        cis_gene : str
            Name of the cis gene (must exist in the primary modality's feature_meta). Its
            cells are found via the guide mapping (high-MOI, or single-guide with a
            ``guide_target`` mapping), else via ``meta['target']``. In both cases, if
            ``cis_gene`` itself does not appear, the gene's other identifiers (feature id
            and the values in its feature_meta row, e.g. gene_id vs gene_name) are tried,
            and the match is relabelled to ``cis_gene``.
        allow_ntc_only : bool, default False
            Allow committing to a cis gene that no cell targets (an NTC-only fit).
            By default this raises, since it usually means the targets use a different
            naming convention than ``cis_gene``. A guide mapping in which no guide
            targets the gene always raises.

        Raises
        ------
        ValueError
            If cis_gene is already set, if the gene is not found, if no guide targets it
            (when a guide mapping is in use), if no cell targets it (unless
            ``allow_ntc_only=True``), if several of its identifiers appear among the
            targets, or if the gene has zero counts or zero variance across NTC + cis
            cells. All of these except the last are checked before the model is modified.
        """
        if self.cis_gene is not None:
            raise ValueError(
                f"cis_gene is already set to '{self.cis_gene}'. Cannot call add_cis_gene() again."
            )
        if 'cis' in self.modalities:
            raise ValueError("'cis' modality already exists.")

        primary_mod = self.modalities[self.primary_modality]
        n_total_features = primary_mod.dims['n_features']

        # ----------------------------------------------------------------
        # Step 1: locate the cis gene in the primary modality feature_meta, using the same
        # source priority as feature_id resolution (see locate_feature()'s docstring).
        # primary_mod.counts is a raw ndarray by this point (not a DataFrame), so this
        # effectively checks feature_meta's own (already-resolved) feature_id index, then
        # its columns — 'feature_id' first, so an exact identifier match wins outright.
        # ----------------------------------------------------------------
        cis_feat_iloc = locate_feature(
            cis_gene, counts=primary_mod.counts, feature_meta=primary_mod.feature_meta,
            cells_axis=primary_mod.cells_axis, is_gene_identity=True, context="add_cis_gene",
        )

        print(f"[INFO] add_cis_gene: found '{cis_gene}' at feature iloc {cis_feat_iloc} "
              f"in primary modality (of {n_total_features} features)")

        # Every identifier this gene is known by (feature id + string-valued cells
        # of its feature_meta row), for matching meta['target'] in step 5a'.
        cis_aliases = []
        if primary_mod.feature_ids is not None:
            cis_aliases.append(str(primary_mod.feature_ids[cis_feat_iloc]))
        for _v in primary_mod.feature_meta.iloc[cis_feat_iloc].tolist():
            if isinstance(_v, str) and _v.strip() and _v not in cis_aliases:
                cis_aliases.append(_v)

        # Resolve cis_gene against the targets (issue #22) BEFORE modifying
        # anything, so a failure leaves the model untouched and add_cis_gene()
        # can be retried. Exactly one of these applies, depending on whether
        # targets come from a guide mapping or from meta['target'].
        self._resolve_cis_target_in_guide_map(cis_gene, cis_aliases, allow_ntc_only)
        self._resolve_cis_target_in_meta(cis_gene, cis_aliases, allow_ntc_only)

        # ----------------------------------------------------------------
        # Step 2: extract cis gene counts from primary modality
        # ----------------------------------------------------------------
        if primary_mod.cells_axis == 1:
            cis_counts = primary_mod.counts[[cis_feat_iloc], :]
        else:
            cis_counts = primary_mod.counts[:, [cis_feat_iloc]]

        cis_feature_meta = primary_mod.feature_meta.iloc[[cis_feat_iloc]].copy()
        cis_feature_meta.index = [0]
        if 'gene' not in cis_feature_meta.columns:
            cis_feature_meta['gene'] = cis_gene
        if 'gene_name' not in cis_feature_meta.columns:
            cis_feature_meta['gene_name'] = cis_gene

        self.modalities['cis'] = Modality(
            name='cis',
            counts=cis_counts,
            feature_meta=cis_feature_meta,
            cell_names=primary_mod.cell_names,
            distribution='negbinom',
            cells_axis=primary_mod.cells_axis,
            min_count=self.min_count,
            is_gene_identity=True,
        )

        # ----------------------------------------------------------------
        # Step 3: if fit_ntc already ran, extract cis posteriors from primary
        #         BEFORE we remove the cis feature row (while indices still align)
        # ----------------------------------------------------------------
        ntc_ran = primary_mod.posterior_samples_ntc is not None

        if ntc_ran:
            self._extract_cis_alpha_from_ntc_posteriors(cis_gene, cis_feat_iloc, n_total_features)

        # ----------------------------------------------------------------
        # Step 4: remove cis gene from primary modality
        # ----------------------------------------------------------------
        trans_idx = list(range(cis_feat_iloc)) + list(range(cis_feat_iloc + 1, n_total_features))

        if primary_mod.cells_axis == 1:
            trans_counts = primary_mod.counts[trans_idx, :]
        else:
            trans_counts = primary_mod.counts[:, trans_idx]

        trans_feature_meta = primary_mod.feature_meta.iloc[trans_idx].copy()
        trans_feature_meta.index = range(len(trans_idx))

        trans_feature_names = (
            [primary_mod.feature_ids[i] for i in trans_idx]
            if primary_mod.feature_ids is not None else None
        )

        new_primary_mod = Modality(
            name=self.primary_modality,
            counts=trans_counts,
            feature_meta=trans_feature_meta,
            distribution=primary_mod.distribution,
            cells_axis=primary_mod.cells_axis,
            feature_names=trans_feature_names,
            is_gene_identity=primary_mod.is_gene_identity,
            cell_names=primary_mod.cell_names,
            min_count=primary_mod.min_count,
        )

        # Transfer already cis-trimmed fitting results to the new primary modality
        # object. Constructing a Modality can itself drop features (zero-count /
        # zero-variance filter), so align by feature id rather than assuming the
        # feature set is unchanged.
        # (_extract_cis_alpha_from_ntc_posteriors already removed the cis gene from
        # the results, so they are indexed by the trans features.)
        self._transfer_ntc_results(primary_mod, new_primary_mod,
                                   results_feature_ids=trans_feature_names)

        self.modalities[self.primary_modality] = new_primary_mod
        self.cis_gene = cis_gene

        # See bayesDREAM.__init__'s cis_only docstring entry: the deferred
        # workflow has no equivalent "no genes left" raise (a 1-gene starting
        # panel is fine here), but should still be flagged the same way the
        # eager cis_only=True path is, so fit_ntc()'s instability warning
        # fires regardless of which path arrived at zero trans genes.
        if new_primary_mod.dims['n_features'] == 0:
            self.cis_only = True

        # ----------------------------------------------------------------
        # Step 5a (high-MOI only): reclassify cells carrying a cis_gene guide.
        # At init (with cis_gene deferred), cells were classified only as
        # 'excluded' / 'ntc' / 'other' (cis-target identity unknown). Now that
        # cis_gene is known, promote any 'ntc'/'other' cell carrying a cis guide
        # to target=cis_gene — mirroring the excluded > cis > ntc > other priority
        # used at init. 'excluded' cells are never reclassified.
        # ----------------------------------------------------------------
        if self.is_high_moi:
            cis_guide_indices = np.array([
                pos_idx for pos_idx, (_, guide_row) in enumerate(self.guide_meta.iterrows())
                if cis_gene in self.guide_targets_dict.get(guide_row['guide'], [])
            ])
            # (non-empty: checked up front by _resolve_cis_target_in_guide_map)
            has_cis_guide = self.guide_assignment[:, cis_guide_indices].sum(axis=1) > 0
            new_targets = self.meta['target'].tolist()
            for i, has_cis in enumerate(has_cis_guide):
                if has_cis and new_targets[i] != 'excluded':
                    new_targets[i] = cis_gene
            self.meta['target'] = new_targets
        elif self.guide_targets_dict is not None:
            # Single-guide mode with a guide_target mapping: mirrors step 5a above.
            # At init (with cis_gene deferred), each cell's guide could not resolve
            # to cis_gene yet (unknown), so it landed in 'ntc'/'other'. Now that
            # cis_gene is known, reclassify any cell whose guide's plausible targets
            # include cis_gene.
            has_cis_guide = self.meta['guide'].map(
                lambda g: cis_gene in self.guide_targets_dict.get(g, [])
            ).values
            new_targets = self.meta['target'].tolist()
            for i, has_cis in enumerate(has_cis_guide):
                if has_cis:
                    new_targets[i] = cis_gene
            self.meta['target'] = new_targets

        # ----------------------------------------------------------------
        # Step 5b: subset cells to NTC + cis
        # ----------------------------------------------------------------
        # (zero cis cells is only possible here with allow_ntc_only=True; checked
        # up front by the _resolve_cis_target_in_* helpers)
        valid_cells = set(self.meta[self.meta['target'].isin(['ntc', cis_gene])]['cell'].unique())
        n_before = len(self.meta)
        keep_mask = self.meta['cell'].isin(valid_cells).values
        if self.is_high_moi:
            # guide_assignment rows are aligned 1:1 with self.meta rows at this point
            self.guide_assignment = self.guide_assignment[keep_mask, :]
        self.meta = self.meta[keep_mask].copy()
        n_after = len(self.meta)
        if n_after < n_before:
            print(f"[INFO] add_cis_gene: cells {n_before} → {n_after} (kept NTC + {cis_gene} only)")

        for mod_name in list(self.modalities.keys()):
            mod = self.modalities[mod_name]
            if mod.cell_names is not None:
                cell_idx = [i for i, c in enumerate(mod.cell_names) if c in valid_cells]
                if len(cell_idx) < len(mod.cell_names):
                    # get_cell_subset() builds a new Modality, whose __init__ drops
                    # features that became zero-count or zero-variance across the
                    # retained cells; _transfer_ntc_results trims the fit_ntc
                    # results to the surviving features by id (issue #24).
                    new_mod = mod.get_cell_subset(cell_idx)
                    if mod_name == 'cis' and new_mod.dims['n_features'] == 0:
                        raise ValueError(
                            f"Cis gene '{cis_gene}' has zero counts or zero variance across "
                            f"the retained NTC + {cis_gene} cells ({len(cell_idx)} cells), "
                            f"so it cannot be modelled."
                        )
                    self._transfer_ntc_results(mod, new_mod)
                    self.modalities[mod_name] = new_mod

        # ----------------------------------------------------------------
        # Step 5c (high-MOI only): prune guide_assignment/guide_meta/guide_targets_dict
        # down to NTC + cis-gene guides, and rebuild guide_assignment_tensor.
        # Mirrors the guide-column pruning done at init when cis_gene is provided eagerly.
        # ----------------------------------------------------------------
        if self.is_high_moi:
            def _is_ntc_target(target_name):
                ntc_variants = {'ntc', 'NTC', 'non-targeting', 'non-targeting-control', 'Non-Targeting'}
                return target_name in ntc_variants

            keep_guide_indices = np.array([
                pos_idx for pos_idx, (_, guide_row) in enumerate(self.guide_meta.iterrows())
                if any(_is_ntc_target(t) for t in self.guide_targets_dict.get(guide_row['guide'], []))
                or cis_gene in self.guide_targets_dict.get(guide_row['guide'], [])
            ])
            n_guides_before = self.guide_assignment.shape[1]
            self.guide_assignment = self.guide_assignment[:, keep_guide_indices]
            self.guide_meta = self.guide_meta.iloc[keep_guide_indices].copy()
            self.guide_meta['guide_code'] = range(len(self.guide_meta))
            kept_guide_names = set(self.guide_meta['guide'].values)
            self.guide_targets_dict = {
                guide: targets
                for guide, targets in self.guide_targets_dict.items()
                if guide in kept_guide_names
            }
            print(f"[INFO] add_cis_gene: subsetted guides {n_guides_before} → {len(keep_guide_indices)} "
                  f"(keeping NTC + {cis_gene} guides only)")

            self.guide_assignment_tensor = torch.tensor(
                self.guide_assignment, dtype=torch.float32, device=self.device
            )

        # ----------------------------------------------------------------
        # Step 6: (features that became zero-count/zero-variance after cell
        # subsetting were already dropped by get_cell_subset() in step 5b, with
        # NTC results trimmed to match by _transfer_ntc_results)
        # ----------------------------------------------------------------

        # ----------------------------------------------------------------
        # Step 7: recompute guide_code for compact indices over retained cells
        # (single-guide mode only; stays -1 in high-MOI mode, per init behavior)
        # ----------------------------------------------------------------
        if not self.is_high_moi:
            self.meta['guide_code'] = pd.Categorical(self.meta['guide_used']).codes

        # ----------------------------------------------------------------
        # Step 8: reinitialise sum_factors on the final cell set
        # ----------------------------------------------------------------
        self._init_sum_factors(self._sum_factor_col)

        # ----------------------------------------------------------------
        # Step 9: rebuild color scheme
        # ----------------------------------------------------------------
        self.color_scheme = ColorScheme.from_model(self)

        print(f"[INFO] add_cis_gene('{cis_gene}') complete: {n_after} cells, "
              f"{self.modalities[self.primary_modality].dims['n_features']} trans features, "
              f"{'NTC posteriors transferred' if ntc_ran else 'fit_ntc() not yet run'}.")

    # meta['target'] labels that are never identifiers of a gene
    _NON_GENE_TARGET_LABELS = frozenset({
        'ntc', 'NTC', 'non-targeting', 'non-targeting-control', 'Non-Targeting',
        'other', 'excluded',
    })

    def _resolve_cis_target_in_guide_map(self, cis_gene: str, cis_aliases: list,
                                         allow_ntc_only: bool) -> None:
        """
        Guide-mapping counterpart of _resolve_cis_target_in_meta (issue #22):
        make sure ``cis_gene`` appears in ``guide_targets_dict`` and that some
        cell carries a guide targeting it. Called by add_cis_gene() before it
        modifies anything, so a failure leaves the model untouched.

        Applies in high-MOI mode and in single-guide mode with a ``guide_target``
        mapping; a no-op otherwise.

        - If no guide targets ``cis_gene``, try the gene's other identifiers
          (``cis_aliases``). If exactly one appears in the mapping, relabel it to
          ``cis_gene`` in ``guide_targets_dict`` (and in ``guide_meta['target']``
          if present). If several appear, or none, raise.
        - If no (non-excluded) cell carries a guide targeting the gene, raise
          unless ``allow_ntc_only=True``.
        """
        if not (self.is_high_moi or self.guide_targets_dict is not None):
            return

        mapped = {t for targets in self.guide_targets_dict.values() for t in targets}
        label = cis_gene
        if cis_gene not in mapped:
            candidates = [a for a in cis_aliases
                          if a != cis_gene and a not in self._NON_GENE_TARGET_LABELS]
            matched = [a for a in candidates if a in mapped]
            if len(matched) > 1:
                raise ValueError(
                    f"add_cis_gene('{cis_gene}'): no guide targets '{cis_gene}', and several "
                    f"other identifiers of this feature appear in the guide mapping: {matched}. "
                    f"Use one identifier per gene in guide_target, then retry."
                )
            if not matched:
                example = sorted(t for t in mapped if t not in self._NON_GENE_TARGET_LABELS)[:10]
                raise ValueError(
                    f"add_cis_gene('{cis_gene}'): No guide in guide_target maps to "
                    f"'{cis_gene}' or any other identifier of this feature "
                    f"({candidates or 'none'}). Check that guide_target uses the same naming "
                    f"as the feature (example targets: {example})."
                )
            label = matched[0]

        # Cells carrying a guide that targets the gene (excluded cells never count)
        if self.is_high_moi:
            guide_idx = [
                pos for pos, g in enumerate(self.guide_meta['guide'])
                if label in self.guide_targets_dict.get(g, [])
            ]
            has_guide = np.asarray(self.guide_assignment[:, guide_idx].sum(axis=1)).ravel() > 0
            n_cells = int((has_guide & (self.meta['target'].values != 'excluded')).sum())
        else:
            n_cells = int(self.meta['guide'].map(
                lambda g: label in self.guide_targets_dict.get(g, [])).sum())
        if n_cells == 0 and not allow_ntc_only:
            raise ValueError(
                f"add_cis_gene('{cis_gene}'): guides targeting '{label}' exist in the mapping, "
                f"but no retained cell carries one. Pass allow_ntc_only=True to fit NTC cells only."
            )

        if label != cis_gene:
            self.guide_targets_dict = {
                g: [cis_gene if t == label else t for t in targets]
                for g, targets in self.guide_targets_dict.items()
            }
            if self.is_high_moi and 'target' in self.guide_meta.columns:
                self.guide_meta['target'] = self.guide_meta['target'].replace(label, cis_gene)
            print(f"[INFO] add_cis_gene: no guide targets '{cis_gene}', but guides target "
                  f"'{label}', another identifier of the same feature; relabelled it to "
                  f"'{cis_gene}' in the guide mapping.")

    def _resolve_cis_target_in_meta(self, cis_gene: str, cis_aliases: list,
                                    allow_ntc_only: bool) -> None:
        """
        Make sure the cells targeting cis_gene are labelled ``cis_gene`` in
        ``meta['target']`` (issue #22). Called by add_cis_gene() before it
        modifies anything.

        Only applies when targets come from ``meta['target']`` directly; in
        high-MOI mode or with a ``guide_target`` mapping, add_cis_gene()
        reclassifies cells from the guide mapping instead (see
        _resolve_cis_target_in_guide_map).

        - Cells with ``target == cis_gene``: nothing to do.
        - Otherwise, try the gene's other identifiers (``cis_aliases``: its
          feature id and the string values of its feature_meta row). If exactly
          one distinct target value matches, relabel those cells to cis_gene. If
          several match, raise (ambiguous).
        - If nothing matches: raise, unless ``allow_ntc_only=True``.
        """
        if self.is_high_moi or self.guide_targets_dict is not None:
            return

        targets = self.meta['target']
        if (targets == cis_gene).any():
            return

        candidates = [a for a in cis_aliases
                      if a != cis_gene and a not in self._NON_GENE_TARGET_LABELS]
        present = set(targets.unique())
        matched = [a for a in candidates if a in present]

        if len(matched) == 1:
            alias = matched[0]
            mask = targets == alias
            self.meta.loc[mask, 'target'] = cis_gene
            print(f"[INFO] add_cis_gene: no cells have target '{cis_gene}', but {int(mask.sum())} "
                  f"have target '{alias}', another identifier of the same feature; relabelled "
                  f"them to '{cis_gene}'.")
            return

        if len(matched) > 1:
            raise ValueError(
                f"add_cis_gene('{cis_gene}'): no cells have target '{cis_gene}', and several "
                f"other identifiers of this feature appear in meta['target']: {matched}. "
                f"Relabel meta['target'] so the cis cells use one identifier, then retry."
            )

        if allow_ntc_only:
            print(f"[INFO] add_cis_gene: no cells target '{cis_gene}' (or any of its "
                  f"identifiers); continuing with NTC cells only (allow_ntc_only=True).")
            return

        example = [t for t in present if t not in self._NON_GENE_TARGET_LABELS][:10]
        raise ValueError(
            f"add_cis_gene('{cis_gene}'): no cells in meta['target'] match '{cis_gene}' or any "
            f"other identifier of this feature ({candidates or 'none'}), so the fit would use "
            f"NTC cells only. Check that meta['target'] uses the same naming as the feature "
            f"(example targets: {example}). Pass allow_ntc_only=True if an NTC-only fit is intended."
        )

    def _extract_cis_alpha_from_ntc_posteriors(
        self, cis_gene: str, cis_feat_iloc: int, n_total_features: int
    ) -> None:
        """
        Extract cis gene overdispersion from primary modality NTC posteriors,
        populate the 'cis' modality's posterior_samples_ntc, and trim the cis
        gene's entry from the primary modality posteriors in-place.

        Called by add_cis_gene() when fit_ntc() has already been run.
        """
        primary_mod = self.modalities[self.primary_modality]
        ps = primary_mod.posterior_samples_ntc  # mutated in-place

        T = n_total_features
        trans_idx = list(range(cis_feat_iloc)) + list(range(cis_feat_iloc + 1, T))

        full_alpha_y_mult = ps.get('alpha_y_mult')
        full_alpha_y_add  = ps.get('alpha_y_add')

        # cis gene: posteriors for the cis modality + alpha_x_prefit [C]
        from .fitting.ntc import extract_cis_ntc_posterior
        cis_posterior, alpha_x = extract_cis_ntc_posterior(ps, cis_feat_iloc, T)
        if alpha_x is not None:
            self._set_alpha_x_prefit(alpha_x)

        # alpha_y_prefit for primary modality (trans genes only)
        if primary_mod.distribution == 'negbinom':
            if full_alpha_y_mult is not None and full_alpha_y_mult.shape[-1] == T:
                primary_mod.alpha_y_prefit_mult = full_alpha_y_mult[..., trans_idx].median(dim=0).values
        else:
            if full_alpha_y_add is not None and full_alpha_y_add.shape[-1] == T:
                primary_mod.alpha_y_prefit_add = full_alpha_y_add[..., trans_idx].median(dim=0).values
        # Trim any other alpha_y_prefit_* still covering the cis gene (e.g.
        # load_ntc_fit() sets alpha_y_prefit_add for negbinom too); feature axis is dim 1.
        for _name in ('alpha_y_prefit_mult', 'alpha_y_prefit_add'):
            _a = getattr(primary_mod, _name, None)
            if isinstance(_a, torch.Tensor) and _a.ndim >= 2 and _a.shape[1] == T:
                setattr(primary_mod, _name, _a[:, trans_idx])

        cis_modality = self.modalities['cis']
        cis_modality.posterior_samples_ntc = cis_posterior
        print(f"[INFO] Extracted '{cis_gene}' posteriors from primary modality NTC fit")

        # File the cis gene's recorded fit_ntc prior parameters under 'cis' too
        # (the primary modality's table is keyed by feature id, so it needs no trimming)
        _pp = (getattr(self, 'ntc_prior_params', None) or {}).get(self.primary_modality)
        if _pp is not None:
            _ids = (primary_mod.feature_ids if primary_mod.feature_ids is not None
                    else list(primary_mod.feature_meta.index))
            self.ntc_prior_params['cis'] = _pp.reindex([str(_ids[cis_feat_iloc])])

        # Trim cis gene row from primary modality posteriors in-place
        if full_alpha_y_mult is not None and full_alpha_y_mult.shape[-1] == T:
            ps['alpha_y_mult'] = full_alpha_y_mult[..., trans_idx]
            ps['alpha_y']      = ps['alpha_y_mult']
        if full_alpha_y_add is not None and full_alpha_y_add.shape[-1] == T:
            ps['alpha_y_add'] = full_alpha_y_add[..., trans_idx]
            if full_alpha_y_mult is None:
                ps['alpha_y'] = ps['alpha_y_add']

        for key in ['log2_alpha_y', 'alpha_y_mul', 'delta_y_add', 'o_y', 'mu_ntc']:
            if key in ps and isinstance(ps[key], torch.Tensor):
                v = ps[key]
                if v.shape[-1] == T:
                    ps[key] = v[..., trans_idx]

        print(f"[INFO] Trimmed '{cis_gene}' from primary modality posteriors "
              f"(T {T} → {len(trans_idx)})")

    @staticmethod
    def _transfer_ntc_results(old_mod: 'Modality', new_mod: 'Modality',
                              results_feature_ids: Optional[list] = None) -> None:
        """
        Attach old_mod's fit_ntc results to new_mod (a rebuilt copy of the same
        modality), aligned to new_mod's features by feature id.

        Building a Modality (directly, or via get_cell_subset()/get_feature_subset())
        runs its zero-count/zero-variance feature filter, so new_mod may hold
        fewer features than old_mod. Copying posterior_samples_ntc /
        alpha_y_prefit_* across unchanged would leave them longer than the
        modality's feature axis (issue #24). Every feature-axis tensor is instead
        reindexed by name (io.load._align_posterior_features, which also handles
        the multinomial [..., T, K] layout).

        Parameters
        ----------
        old_mod, new_mod : Modality
        results_feature_ids : list, optional
            Feature ids that old_mod's fit_ntc results are indexed by. Defaults to
            old_mod.feature_ids; pass it when the results were already trimmed
            separately (e.g. the cis gene removed from the primary posteriors).

        Raises if new_mod has a feature the results do not cover, or if the
        alpha_y_prefit arrays do not have one entry per results feature.
        """
        from .io.load import _align_posterior_features

        has_results = (old_mod.posterior_samples_ntc is not None
                       or old_mod.alpha_y_prefit_mult is not None
                       or old_mod.alpha_y_prefit_add is not None)
        if hasattr(old_mod, 'loss_ntc'):
            new_mod.loss_ntc = old_mod.loss_ntc
        if not has_results:
            return

        if results_feature_ids is None:
            results_feature_ids = old_mod.feature_ids
        old_ids = list(results_feature_ids) if results_feature_ids is not None else None
        new_ids = list(new_mod.feature_ids) if new_mod.feature_ids is not None else None
        if old_ids is None or new_ids is None:
            raise ValueError(
                f"Cannot carry fit_ntc results for modality '{old_mod.name}' across a rebuild "
                f"without feature ids on both the old and the new modality."
            )
        unknown = [f for f in new_ids if f not in set(old_ids)]
        if unknown:
            raise ValueError(
                f"Internal error: rebuilt modality '{new_mod.name}' has feature(s) not in the "
                f"fit_ntc results: {unknown[:5]}"
            )
        # alpha_y_prefit_* are [C, T] / [C, T, K]: the feature axis is dim 1.
        for _name in ('alpha_y_prefit_mult', 'alpha_y_prefit_add'):
            _a = getattr(old_mod, _name)
            if _a is not None and (_a.ndim < 2 or _a.shape[1] != len(old_ids)):
                raise ValueError(
                    f"Internal error: {old_mod.name}.{_name} has shape {tuple(_a.shape)}, "
                    f"expected {len(old_ids)} features on dim 1."
                )

        if old_ids == new_ids:
            new_mod.posterior_samples_ntc = old_mod.posterior_samples_ntc
            new_mod.alpha_y_prefit_mult = old_mod.alpha_y_prefit_mult
            new_mod.alpha_y_prefit_add = old_mod.alpha_y_prefit_add
            return

        from .utils import modality_feature_axis_kwargs
        axis_kwargs = modality_feature_axis_kwargs(old_mod)
        n_old = len(old_ids)
        if old_mod.posterior_samples_ntc is not None:
            new_mod.posterior_samples_ntc, _ = _align_posterior_features(
                old_mod.posterior_samples_ntc, old_ids, new_ids, n_old, **axis_kwargs)
        alphas, _ = _align_posterior_features(
            {'mult': old_mod.alpha_y_prefit_mult, 'add': old_mod.alpha_y_prefit_add},
            old_ids, new_ids, n_old, **axis_kwargs)
        new_mod.alpha_y_prefit_mult = alphas['mult']
        new_mod.alpha_y_prefit_add = alphas['add']

        print(f"[INFO] Trimmed fit_ntc results for modality '{new_mod.name}' to its "
              f"{len(new_ids)} remaining features ({n_old - len(new_ids)} dropped)")

    @staticmethod
    def _trim_feature_axis_in_posteriors(
        mod: 'Modality', keep_idx: np.ndarray, T: int
    ) -> None:
        """
        Trim the feature axis of every tensor in mod.posterior_samples_ntc and
        of the alpha_y_prefit arrays to the surviving feature indices.

        The feature axis comes from utils.feature_axis: last for most
        distributions, second-to-last for multinomial [..., T, K] tensors (and
        last for multinomial per-feature scalars [..., T]). alpha_y_prefit_* are
        always [C, T] / [C, T, K], so their feature axis is dim 1.

        Mutates mod in-place; called before get_feature_subset() so the counts
        array still has T features.
        """
        from .utils import feature_axis, modality_feature_axis_kwargs
        idx = torch.as_tensor(np.asarray(keep_idx), dtype=torch.long)
        axis_kwargs = modality_feature_axis_kwargs(mod)

        ps = mod.posterior_samples_ntc
        if ps is not None:
            for key in list(ps.keys()):
                v = ps[key]
                dim = feature_axis(v, T, **axis_kwargs)
                if dim is not None:
                    ps[key] = v.index_select(dim, idx.to(v.device))

        for name in ('alpha_y_prefit_mult', 'alpha_y_prefit_add'):
            a = getattr(mod, name)
            if a is None:
                continue
            if a.ndim < 2 or a.shape[1] != T:
                raise ValueError(
                    f"{mod.name}.{name} has shape {tuple(a.shape)}; expected {T} features on dim 1."
                )
            setattr(mod, name, a.index_select(1, idx.to(a.device)))

    def exclude_trans_genes(
        self,
        genes: list = None,
        feature_query: str = None,
        min_log2_mu_ntc: float = None,
        modality_name: str = None,
    ) -> None:
        """
        Permanently drop features from a modality before fit_trans().

        Three exclusion criteria can be given, alone or combined (a feature is
        dropped if it matches ANY of them):

        1. ``genes``: explicit feature name(s), matched against
           ``modality.feature_ids``.
        2. ``feature_query``: a boolean expression evaluated against
           ``modality.feature_meta`` (``DataFrame.eval()`` syntax); rows where
           it evaluates ``True`` are dropped, e.g.
           ``"protein_coding == False"`` or ``"chrom == 'chrY'"``.
        3. ``min_log2_mu_ntc``: drop features whose log2 NTC mean expression
           (the ``mu_ntc`` posterior from ``fit_ntc()``) is below this value,
           e.g. ``min_log2_mu_ntc=-4`` drops genes with ``log2(mu_ntc) < -4``.
           Requires ``fit_ntc()`` to already have been run on the modality;
           if it hasn't, this criterion is skipped with a warning (so it can
           still be combined with the other two before fit_ntc()).

        Any per-feature results already stored on the modality
        (``alpha_y_prefit_mult``/``add``, ``posterior_samples_ntc``) are
        trimmed to match, so a subsequent ``fit_ntc()``/``fit_trans()`` call
        sees a consistent, reduced feature set. Call this **before**
        ``fit_trans()`` — if the modality already has
        ``posterior_samples_trans`` from a previous fit, it is dropped (now
        mismatched with the reduced feature set) with a warning.

        Parameters
        ----------
        genes : str or list of str, optional
            Feature name(s) to exclude outright.
        feature_query : str, optional
            Boolean expression over ``modality.feature_meta`` columns
            (pandas ``DataFrame.eval()`` syntax). Matching rows are excluded.
        min_log2_mu_ntc : float, optional
            Lower bound on log2 NTC mean expression; features below it are
            excluded.
        modality_name : str, optional
            Modality to filter. Defaults to the primary modality.

        Examples
        --------
        >>> model.exclude_trans_genes(genes=['MALAT1', 'XIST'])
        >>> model.exclude_trans_genes(feature_query='protein_coding == False')
        >>> model.exclude_trans_genes(min_log2_mu_ntc=-4)  # requires fit_ntc() first
        """
        if genes is None and feature_query is None and min_log2_mu_ntc is None:
            raise ValueError(
                "Provide at least one of: genes, feature_query, min_log2_mu_ntc."
            )
        if isinstance(genes, str):
            genes = [genes]

        if modality_name is None:
            modality_name = self.primary_modality
        mod = self.get_modality(modality_name)

        n_features = mod.dims['n_features']
        exclude_mask = np.zeros(n_features, dtype=bool)

        if genes is not None:
            if mod.feature_ids is None:
                raise ValueError(
                    f"Modality '{modality_name}' has no feature_ids; cannot exclude by name."
                )
            name_to_idx = {}
            for i, n in enumerate(mod.feature_ids):
                name_to_idx.setdefault(n, []).append(i)
            not_found = []
            for g in genes:
                idxs = name_to_idx.get(g)
                if idxs is None:
                    not_found.append(g)
                else:
                    exclude_mask[idxs] = True
            if not_found:
                warnings.warn(
                    f"exclude_trans_genes: {len(not_found)} gene(s) not found in "
                    f"modality '{modality_name}' and were skipped: {not_found}",
                    UserWarning,
                )
            print(f"[INFO] exclude_trans_genes: {int(exclude_mask.sum())} feature(s) "
                  f"matched by name")

        if feature_query is not None:
            try:
                query_mask = mod.feature_meta.eval(feature_query, engine='python').to_numpy(dtype=bool)
            except Exception as e:
                raise ValueError(
                    f"exclude_trans_genes: failed to evaluate feature_query={feature_query!r} "
                    f"against modality '{modality_name}' feature_meta "
                    f"(columns: {list(mod.feature_meta.columns)}): {e}"
                )
            if query_mask.shape[0] != n_features:
                raise ValueError(
                    f"feature_query evaluated to {query_mask.shape[0]} values but modality "
                    f"'{modality_name}' has {n_features} features."
                )
            print(f"[INFO] exclude_trans_genes: {int(query_mask.sum())} feature(s) "
                  f"matched feature_query={feature_query!r}")
            exclude_mask |= query_mask

        if min_log2_mu_ntc is not None:
            ps = mod.posterior_samples_ntc
            if ps is None or 'mu_ntc' not in ps:
                warnings.warn(
                    f"exclude_trans_genes: min_log2_mu_ntc requires fit_ntc() to have been "
                    f"run on modality '{modality_name}' first; this criterion was skipped.",
                    UserWarning,
                )
            else:
                mu_ntc = ps['mu_ntc']
                # Median matches the point-estimate convention elsewhere; a no-op
                # on a lean-loaded (1-sample) posterior_samples_ntc.
                mu_ntc_median = torch.quantile(mu_ntc.float(), 0.5, dim=0) if mu_ntc.dim() > 1 else mu_ntc
                mu_ntc_np = mu_ntc_median.detach().cpu().numpy().flatten()
                if mu_ntc_np.shape[0] != n_features:
                    warnings.warn(
                        f"exclude_trans_genes: mu_ntc has {mu_ntc_np.shape[0]} entries but "
                        f"modality '{modality_name}' has {n_features} features; "
                        f"min_log2_mu_ntc criterion was skipped.",
                        UserWarning,
                    )
                else:
                    with np.errstate(divide='ignore', invalid='ignore'):
                        log2_mu_ntc = np.log2(mu_ntc_np)
                    low_expr_mask = log2_mu_ntc < min_log2_mu_ntc
                    print(f"[INFO] exclude_trans_genes: {int(low_expr_mask.sum())} feature(s) "
                          f"matched log2(mu_ntc) < {min_log2_mu_ntc}")
                    exclude_mask |= low_expr_mask

        n_excluded = int(exclude_mask.sum())
        if n_excluded == 0:
            print(f"[INFO] exclude_trans_genes: no features matched any exclusion criterion "
                  f"for modality '{modality_name}'.")
            return

        keep_idx = np.where(~exclude_mask)[0]
        if len(keep_idx) == 0:
            raise ValueError(
                f"exclude_trans_genes: all {n_features} features in modality "
                f"'{modality_name}' were excluded. Loosen the exclusion criteria."
            )

        if mod.posterior_samples_trans is not None:
            warnings.warn(
                f"exclude_trans_genes: modality '{modality_name}' already has "
                f"posterior_samples_trans from a previous fit_trans() call; discarding it "
                f"since it no longer matches the reduced feature set. Re-run fit_trans().",
                UserWarning,
            )

        # Trim stored NTC posteriors and alpha_y_prefit before creating the feature subset
        self._trim_feature_axis_in_posteriors(mod, keep_idx, n_features)

        new_mod = mod.get_feature_subset(keep_idx.tolist())
        new_mod.posterior_samples_ntc = mod.posterior_samples_ntc  # already trimmed
        new_mod.alpha_y_prefit_mult   = mod.alpha_y_prefit_mult
        new_mod.alpha_y_prefit_add    = mod.alpha_y_prefit_add
        new_mod.sum_factors           = mod.sum_factors
        if hasattr(mod, 'loss_ntc'):
            new_mod.loss_ntc = mod.loss_ntc

        self.modalities[modality_name] = new_mod

        print(f"[INFO] exclude_trans_genes: dropped {n_excluded}/{n_features} feature(s) "
              f"from modality '{modality_name}' ({len(keep_idx)} remaining)")

    def _init_sum_factors(self, sum_factor_col: str = 'sum_factor'):
        """
        Initialise sum_factors DataFrame on negbinom modalities from self.meta.

        Copies every column whose name contains 'sum_factor' into a cell-indexed
        DataFrame stored on each negbinom modality.  The 'cis' modality (when
        present) receives a reference to the *same* DataFrame as the primary
        modality — not a copy — so that writes made via adjust_ntc_sum_factor()
        or refit_sumfactor() are immediately visible to both.

        Called once at the end of __init__, after super().__init__() and cell
        subsetting so self.meta is in its final, filtered state.
        """
        if self.primary_modality not in self.modalities:
            return

        primary_mod = self.modalities[self.primary_modality]
        if primary_mod.distribution != 'negbinom':
            return

        # Collect all sum-factor columns present in meta
        sf_cols = [c for c in self.meta.columns if 'sum_factor' in c.lower()]
        if sum_factor_col not in sf_cols and sum_factor_col in self.meta.columns:
            sf_cols.append(sum_factor_col)

        if not sf_cols:
            primary_mod.sum_factors = pd.DataFrame(index=self.meta['cell'].values)
        else:
            sf_df = self.meta.set_index('cell')[sf_cols].copy()
            primary_mod.sum_factors = sf_df

        # The 'cis' modality is a view of the primary — share the same DataFrame.
        if 'cis' in self.modalities:
            self.modalities['cis'].sum_factors = primary_mod.sum_factors

        print(f"[INIT] sum_factors initialised on '{self.primary_modality}' "
              f"with columns: {list(primary_mod.sum_factors.columns)}")

    def _compute_ntc_log2_exprs_from_fit(self):
        """
        Per-gene log2 NTC expression using fit_ntc() posteriors.

        fit_ntc() appends the cis gene as the last row of the counts matrix,
        fits it together with all trans genes, and stores the result in
        cis_modality.posterior_samples_ntc.  Both trans and cis mu_ntc
        values are therefore available here — no raw-count computation needed.

        Requires fit_ntc() to have been run (populates posterior_samples_ntc
        on both the primary and cis modalities).

        Returns
        -------
        dict with keys: all_log2_expr, cis_log2_expr, trans_log2_expr,
        cis_ntc_counts (raw counts for plot annotation only), n_ntc_cells.
        Or None on failure (warnings emitted).
        """
        import torch as _torch

        primary_mod = self.modalities.get(self.primary_modality)
        cis_mod     = self.modalities.get('cis')

        if primary_mod is None:
            warnings.warn(f"Primary modality '{self.primary_modality}' not found.", UserWarning)
            return None

        ps_primary = primary_mod.posterior_samples_ntc
        if ps_primary is None or 'mu_ntc' not in ps_primary:
            raise ValueError(
                "fit_ntc() must be run before checking cis expression. "
                "Call model.fit_ntc() first."
            )

        if cis_mod is None:
            warnings.warn("No 'cis' modality found.", UserWarning)
            return None

        ps_cis = cis_mod.posterior_samples_ntc
        if ps_cis is None or 'mu_ntc' not in ps_cis:
            raise ValueError(
                "fit_ntc() did not produce mu_ntc for the cis modality. "
                "Ensure fit_ntc() completed successfully."
            )

        def _to_numpy(t):
            # Median matches the point-estimate convention elsewhere; a no-op
            # on a lean-loaded (1-sample) posterior_samples_ntc.
            # No features (e.g. a cis-only subset, where the primary modality
            # holds no trans genes): nothing to summarise, and
            # torch.quantile raises on an empty tensor.
            size = t.numel() if isinstance(t, _torch.Tensor) else np.asarray(t).size
            if size == 0:
                return np.array([], dtype=float)
            if isinstance(t, _torch.Tensor):
                return _torch.quantile(t.float(), 0.5, dim=0).detach().cpu().numpy().flatten()
            return np.median(np.asarray(t), axis=0).flatten()

        # Trans genes — NaN where features were excluded from fitting (zero NTC counts, etc.)
        log2_trans = np.log2(_to_numpy(ps_primary['mu_ntc']))

        # Cis gene (shape [S, 1] → scalar after mean+flatten)
        cis_mu_ntc = float(_to_numpy(ps_cis['mu_ntc'])[0])
        cis_log2_expr = float(np.log2(cis_mu_ntc))

        if not np.isfinite(cis_log2_expr):
            warnings.warn(
                f"Cis gene '{self.cis_gene}' has non-finite log2 NTC expression "
                f"(mu_ntc={cis_mu_ntc:.4g}). GMM check skipped.",
                UserWarning,
            )
            return None

        # Drop non-finite trans values (NaN-filled excluded features, any -inf from mu=0)
        n_raw = len(log2_trans)
        log2_trans = log2_trans[np.isfinite(log2_trans)]
        n_dropped = n_raw - len(log2_trans)
        if n_dropped > 0:
            warnings.warn(
                f"{n_dropped} trans gene(s) excluded from GMM (non-finite log2 NTC expression, "
                f"likely zero-count features skipped during fit_ntc).",
                UserWarning,
            )

        all_log2_expr = np.concatenate([log2_trans, [cis_log2_expr]])

        # Raw NTC counts — used only for the plot title annotation, not for the GMM
        ntc_meta  = self.meta[self.meta.get('target', pd.Series()).eq('ntc')] \
                    if 'target' in self.meta.columns else self.meta.iloc[:0]
        ntc_cells = ntc_meta['cell'].values
        cell_to_col_cis = {c: i for i, c in enumerate(cis_mod.cell_names or [])}
        ntc_idx_cis = np.array([cell_to_col_cis[c] for c in ntc_cells if c in cell_to_col_cis], dtype=int)
        if len(ntc_idx_cis) > 0:
            cis_raw = cis_mod.counts
            if hasattr(cis_raw, 'toarray'):
                cis_ntc = np.asarray(cis_raw[0, ntc_idx_cis].toarray()).flatten().astype(float)
            elif isinstance(cis_raw, pd.DataFrame):
                cis_ntc = cis_raw.iloc[0, ntc_idx_cis].values.astype(float)
            else:
                cis_ntc = np.asarray(cis_raw)[0, ntc_idx_cis].astype(float)
        else:
            cis_ntc = np.array([])

        return {
            'all_log2_expr':   all_log2_expr,
            'cis_log2_expr':   cis_log2_expr,
            'trans_log2_expr': log2_trans,
            'cis_ntc_counts':  cis_ntc,
            'n_ntc_cells':     len(ntc_idx_cis),
        }

    def plot_ntc_expression(
        self,
        figsize: tuple = (7, 4),
        n_bins: int = 80,
        threshold: float = -1.0,
    ):
        """
        Histogram of per-gene log2 NTC expression with the cis gene marked.

        Requires fit_ntc() to have been run first.  Useful for judging whether
        the cis gene is sufficiently expressed in NTC cells before running
        fit_cis().  fit_cis() raises a ValueError if the cis gene's log2 NTC
        expression is below ``threshold`` (default -1); this plot shows exactly
        where the gene falls relative to that cutoff.

        Parameters
        ----------
        figsize : tuple, default (7, 4)
        n_bins : int, default 80
        threshold : float, default -1.0
            The log2 expression cutoff used by fit_cis() to flag unexpressed
            genes.  Drawn as a vertical dotted line for reference.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt

        data = self._compute_ntc_log2_exprs_from_fit()
        if data is None:
            raise ValueError("Ensure fit_ntc() has been run before plotting.")

        all_expr  = data['all_log2_expr']
        cis_val   = data['cis_log2_expr']
        n_genes   = len(all_expr)

        fig, ax = plt.subplots(figsize=figsize)
        ax.hist(all_expr, bins=n_bins, color='steelblue', alpha=0.6, edgecolor='none')
        ax.axvline(cis_val, color='red', lw=2, ls='--',
                   label=f'{self.cis_gene}  (log$_2$ = {cis_val:.2f})')
        ax.axvline(threshold, color='grey', lw=1.5, ls=':',
                   label=f'fit_cis threshold ({threshold})')
        ax.set_xlabel('log$_2$(NTC mean expression) from technical fit', fontsize=10)
        ax.set_ylabel('Number of genes', fontsize=10)
        ax.set_title(
            f'NTC expression — {self.cis_gene}  '
            f'({"BELOW" if cis_val < threshold else "above"} threshold)\n'
            f'{n_genes} genes, {data["n_ntc_cells"]} NTC cells',
            fontsize=9
        )
        ax.legend(fontsize=9)
        fig.tight_layout()
        return fig

    def plot_ntc_overdispersion(
        self,
        modality_name: str = None,
        ax=None,
        figsize: tuple = (6, 5),
    ):
        """
        Scatter plot of log2(mu_ntc) vs log2(o_y) from the technical fit.

        Highlights the cis gene in red.  Useful for diagnosing whether the
        cis gene falls in an unusual region of the mu_ntc–o_y relationship.

        Requires fit_ntc() to have been run first.

        Parameters
        ----------
        modality_name : str, optional
            Modality to plot (default: primary modality).
        ax : matplotlib.axes.Axes, optional
            Axes to draw on.  Creates a new figure if None.
        figsize : tuple, default=(6, 5)
            Figure size (width, height) in inches.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt

        if modality_name is None:
            modality_name = self.primary_modality

        modality = self.get_modality(modality_name)
        ps = modality.posterior_samples_ntc
        if ps is None or 'mu_ntc' not in ps or 'o_y' not in ps:
            raise ValueError(
                f"No technical fit found for modality '{modality_name}'. "
                "Run fit_ntc() first."
            )

        # Extract posterior medians — tensors may be [S, T] or [S, C, T].
        # torch.quantile(.., 0.5, dim=0) is a no-op on a lean-loaded (1-sample)
        # posterior_samples_ntc, so this works unchanged on lean or full data.
        mu_ntc_raw = torch.quantile(ps['mu_ntc'].float(), 0.5, dim=0).detach().numpy()
        o_y_raw    = torch.quantile(ps['o_y'].float(), 0.5, dim=0).detach().numpy()

        # Flatten multi-group tensors to 1D (take first group = NTC reference)
        mu_ntc = mu_ntc_raw.reshape(-1) if mu_ntc_raw.ndim == 1 else mu_ntc_raw[0]
        o_y    = o_y_raw.reshape(-1)    if o_y_raw.ndim == 1    else o_y_raw[0]

        log2_mu = np.log2(np.clip(mu_ntc, 1e-8, None))
        log2_oy = np.log2(np.clip(o_y,    1e-8, None))

        new_fig = ax is None
        if new_fig:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.get_figure()

        ax.scatter(log2_mu, log2_oy, alpha=0.25, s=4, c='steelblue', rasterized=True,
                   label='trans genes')

        # Highlight cis gene if available
        if 'cis' in self.modalities:
            cis_ps = self.modalities['cis'].posterior_samples_ntc
            if cis_ps is not None and 'mu_ntc' in cis_ps and 'o_x' in cis_ps:
                cis_mu = float(torch.quantile(cis_ps['mu_ntc'].float().flatten(), 0.5).item())
                cis_ox = float(torch.quantile(cis_ps['o_x'].float().flatten(), 0.5).item())
                ax.scatter(
                    np.log2(max(cis_mu, 1e-8)),
                    np.log2(max(cis_ox, 1e-8)),
                    s=120, c='red', zorder=10, marker='*',
                    label=f'{self.cis_gene}'
                )

        ax.set_xlabel('log$_2$(mu_ntc)', fontsize=11)
        ax.set_ylabel('log$_2$(o_y)', fontsize=11)
        ax.set_title('Technical fit: NTC mean expression vs overdispersion', fontsize=11)
        ax.axhline(0, color='gray', lw=0.5, ls='--')
        ax.legend(fontsize=9, markerscale=1.5)

        if new_fig:
            fig.tight_layout()

        return fig

    def _filter_features(self, counts, feature_meta, features_to_keep):
        """
        Filter features (rows) from counts matrix and feature_meta.

        Works uniformly with DataFrame, numpy array, sparse matrix.
        Returns filtered counts and feature_meta with reset numeric indices.

        Parameters
        ----------
        counts : pd.DataFrame, np.ndarray, or scipy.sparse matrix
            Count matrix (features × cells)
        feature_meta : pd.DataFrame
            Feature metadata (must have same number of rows as counts)
        features_to_keep : array-like of int
            Integer positions (iloc) of features to keep

        Returns
        -------
        counts_filtered : same type as input
            Filtered counts matrix
        feature_meta_filtered : pd.DataFrame
            Filtered feature_meta with index reset to range(n_kept_features)
        """
        if isinstance(counts, pd.DataFrame):
            # DataFrame: use iloc. Deliberately do NOT reset the index here — a genuine
            # string index (gene/feature names) must survive into Modality.__init__'s
            # feature identity resolution (resolve_feature_ids), which looks at counts'
            # own index as one of its candidate sources.
            counts_filtered = counts.iloc[features_to_keep].copy()
        else:
            # Array or sparse matrix: use numpy indexing
            if hasattr(counts, 'toarray'):
                # Sparse matrix
                counts_filtered = counts[features_to_keep, :]
            else:
                # Dense array
                counts_filtered = counts[features_to_keep, :]

        # Filter feature_meta, preserving its index (see note above) for the same reason.
        feature_meta_filtered = feature_meta.iloc[features_to_keep].copy()

        return counts_filtered, feature_meta_filtered

    def _counts_to_dataframe(self, counts, feature_meta: Optional[pd.DataFrame] = None, cell_names=None, keep_sparse=False):
        """
        Convert counts (DataFrame, array, or sparse matrix) to DataFrame.

        WARNING: This method densifies sparse matrices by default. Use keep_sparse=True to
        return a dict with sparse matrix + metadata instead.

        Parameters
        ----------
        counts : pd.DataFrame, np.ndarray, or scipy.sparse matrix
            Count matrix (features × cells)
        feature_meta : pd.DataFrame, optional
            Feature metadata to use as index. If None, uses integer indices.
        cell_names : list, optional
            Cell names to use as columns. If None, uses integer indices.
        keep_sparse : bool, default=False
            If True and counts is sparse, returns dict with keys:
            {'counts': sparse_matrix, 'gene_names': list, 'cell_names': list}
            instead of densifying to DataFrame.

        Returns
        -------
        pd.DataFrame or dict
            If keep_sparse=False: Counts as DataFrame
            If keep_sparse=True and input is sparse: dict with sparse data + metadata
        """
        if isinstance(counts, pd.DataFrame):
            if keep_sparse:
                # Already dense DataFrame, return as-is (no conversion to dict)
                return counts
            else:
                return counts

        # Check if sparse
        from scipy import sparse
        is_sparse = sparse.issparse(counts)

        if is_sparse and keep_sparse:
            # Return sparse matrix with metadata (do NOT densify)
            # Get feature names from feature_meta
            if feature_meta is not None:
                feature_names = feature_meta.index.tolist()
            else:
                feature_names = list(range(counts.shape[0]))

            # Get cell names
            if cell_names is None:
                cell_names = list(range(counts.shape[1]))

            return {
                'counts': counts,  # Keep sparse!
                'gene_names': feature_names,
                'cell_names': cell_names,
                'is_sparse': True
            }

        # Convert to dense array if sparse (legacy behavior)
        if is_sparse:
            print(f"[WARNING] Densifying sparse matrix of shape {counts.shape} - this may use significant memory!")
            counts_array = counts.toarray()
        else:
            counts_array = counts

        # Get cell names
        if cell_names is None:
            cell_names = list(range(counts_array.shape[1]))

        # Use numeric index for features (not feature_meta.index)
        # This enables compatibility when Ensembl IDs or gene names have duplicates
        # Row i in DataFrame corresponds to row i in feature_meta
        feature_index = list(range(counts_array.shape[0]))

        return pd.DataFrame(counts_array, index=feature_index, columns=cell_names)

    def _extract_cis_from_gene(
        self, counts, cis_gene: str, feature_meta: Optional[pd.DataFrame] = None,
        meta: Optional[pd.DataFrame] = None,
        feature_name_col: Optional[str] = None, feature_names: Optional[list] = None,
    ) -> tuple:
        """
        Extract 'cis' modality from gene counts.

        Parameters
        ----------
        counts : pd.DataFrame, np.ndarray, or scipy.sparse matrix
            Gene counts (genes × cells)
        cis_gene : str
            Gene name to extract as cis modality
        feature_meta : pd.DataFrame, optional
            Feature metadata with gene names. Required if counts is not a DataFrame.
        meta : pd.DataFrame, optional
            Cell metadata with 'cell' column. Required if counts is not a DataFrame
            (used to get cell names for proper subsetting later).
        feature_name_col : str, optional
            Passed through to the 'cis' Modality's feature identity resolution
            (see `Modality.__init__`). Mutually exclusive with `feature_names`.
        feature_names : list of str, optional
            Full-panel feature_id list (same length/order as `counts`'s
            features); only the entry for `cis_gene` is used. Passed through
            to the 'cis' Modality's feature identity resolution.

        Returns
        -------
        tuple (str, int)
            (original_gene_name, numeric_row_index)
            Returns the original gene name and the numeric row position
        """
        # Locate cis_gene's row position using the same source priority as feature_id
        # resolution (resolve_feature_ids) — see locate_feature()'s docstring. Unlike
        # feature_id resolution, a source doesn't need to be a globally clean/unique
        # identifier column to be searched; only cis_gene itself repeating within a
        # given source is an error (ambiguous), not unrelated duplicates elsewhere in it.
        numeric_idx = locate_feature(
            cis_gene, counts=counts, feature_meta=feature_meta,
            feature_name_col=feature_name_col, feature_names=feature_names,
            cells_axis=1, is_gene_identity=True, context="_extract_cis_from_gene",
        )

        # True only when cis_gene was located via counts' own string index (no explicit
        # feature_name_col/feature_names) — in that case the primary 'gene' modality will
        # resolve every gene's feature_id from that same index (resolve_feature_ids step
        # 2), so the 'cis' modality must be pinned to the identical string rather than
        # independently re-deriving it from feature_meta columns (which could pick a
        # different column, e.g. Ensembl gene_id).
        resolved_via_counts_index = (
            feature_name_col is None and feature_names is None
            and isinstance(counts, pd.DataFrame)
            and not pd.api.types.is_integer_dtype(counts.index)
            and cis_gene in counts.index
        )

        if isinstance(counts, pd.DataFrame):
            cis_counts = counts.iloc[[numeric_idx]].values
        elif hasattr(counts, 'toarray'):
            # Sparse matrix
            cis_counts = counts[numeric_idx, :].toarray()
        else:
            # Dense matrix or numpy array
            cis_counts = counts[numeric_idx:numeric_idx+1, :]

        # Check if cis gene has zero variance (critical for cis modeling)
        cis_gene_std = np.std(cis_counts)
        if cis_gene_std == 0:
            raise ValueError(
                f"Cis gene '{cis_gene}' has zero standard deviation across all cells. "
                f"Cannot model cis effects for a gene with constant expression."
            )

        print(f"[INFO] Extracting 'cis' modality: {cis_gene}")

        # Build cis_feature_meta: copy all columns from feature_meta row if available
        if feature_meta is not None:
            cis_feature_meta = feature_meta.iloc[[numeric_idx]].copy()
            cis_feature_meta.index = [numeric_idx]
            if 'gene' not in cis_feature_meta.columns:
                cis_feature_meta['gene'] = cis_gene
            if 'gene_name' not in cis_feature_meta.columns:
                cis_feature_meta['gene_name'] = cis_gene
        else:
            cis_feature_meta = pd.DataFrame({
                'gene': [cis_gene],
                'gene_name': [cis_gene],
            }, index=[numeric_idx])

        # Extract cell names from counts or meta
        if isinstance(counts, pd.DataFrame):
            cell_names = counts.columns.tolist()
        elif meta is not None and 'cell' in meta.columns:
            # Array or sparse matrix - get cell names from meta
            # Ensure correct number of cells
            if len(meta) != counts.shape[1]:
                raise ValueError(
                    f"Cell count mismatch: meta has {len(meta)} cells but counts has {counts.shape[1]} cells"
                )
            cell_names = meta['cell'].tolist()
        else:
            # No meta provided - will be None and subsetting will be skipped
            # This should not happen in normal usage
            warnings.warn(
                "Creating cis modality without cell_names. Modality will not be subsetted to match filtered cells.",
                UserWarning
            )
            cell_names = None

        # An explicit full-panel feature_names list is sliced down to this one gene's
        # entry; feature_name_col names a column already present in cis_feature_meta,
        # so it can be passed straight through. Otherwise, if cis_gene was located via
        # counts' own string index, pin the 'cis' modality to that exact string so it
        # matches how the primary 'gene' modality (built from the same counts) resolves
        # every other gene's identity.
        if feature_names is not None:
            cis_feature_name_single = [feature_names[numeric_idx]]
        elif feature_name_col is None and resolved_via_counts_index:
            cis_feature_name_single = [cis_gene]
        else:
            cis_feature_name_single = None

        self.modalities['cis'] = Modality(
            name='cis',
            counts=cis_counts,
            feature_meta=cis_feature_meta,
            cell_names=cell_names,
            distribution='negbinom',
            cells_axis=1,
            min_count=self.min_count,
            feature_name_col=feature_name_col,
            feature_names=cis_feature_name_single,
            is_gene_identity=True,
        )

        return cis_gene, numeric_idx

    def _extract_cis_generic(
        self, counts, cis_feature: str, modality_name: str,
        feature_meta: Optional[pd.DataFrame] = None, meta: Optional[pd.DataFrame] = None,
        feature_name_col: Optional[str] = None, feature_names: Optional[list] = None,
    ) -> tuple:
        """
        Extract 'cis' modality from a generic negbinom modality.

        Parameters
        ----------
        counts : pd.DataFrame, np.ndarray, or scipy.sparse matrix
            Feature counts (features × cells)
        cis_feature : str
            Feature name to extract as cis modality
        modality_name : str
            Name of the modality type (for error messages)
        feature_meta : pd.DataFrame, optional
            Feature metadata. Required if counts is not a DataFrame.
        meta : pd.DataFrame, optional
            Cell metadata with 'cell' column. Required if counts is not a DataFrame
            (used to get cell names for proper subsetting later).

        Returns
        -------
        tuple (str, int)
            (original_feature_name, numeric_row_index)
            Returns the original feature name and the numeric row position
        """
        # Locate cis_feature's row position using the same source priority as feature_id
        # resolution — see locate_feature()'s docstring and the identical call in
        # _extract_cis_from_gene. is_gene_identity=False: this is a generic (non-gene)
        # modality, so 'ens_id'/'gene_id'/'gene'/'gene_name'/'gene_symbol' aren't given
        # priority boost — they're still reachable via the final "any remaining column"
        # fallback, just at lower priority than 'feature_id'/'feature'/'feature_name'.
        numeric_idx = locate_feature(
            cis_feature, counts=counts, feature_meta=feature_meta,
            feature_name_col=feature_name_col, feature_names=feature_names,
            cells_axis=1, is_gene_identity=False, context="_extract_cis_generic",
        )

        # See the identical flag in _extract_cis_from_gene: True only when cis_feature was
        # located via counts' own string index, so the 'cis' modality can be pinned to that
        # exact string rather than independently re-deriving it from feature_meta columns.
        resolved_via_counts_index = (
            feature_name_col is None and feature_names is None
            and isinstance(counts, pd.DataFrame)
            and not pd.api.types.is_integer_dtype(counts.index)
            and cis_feature in counts.index
        )

        if isinstance(counts, pd.DataFrame):
            cis_counts = counts.iloc[[numeric_idx]].values
        elif hasattr(counts, 'toarray'):
            # Sparse matrix
            cis_counts = counts[numeric_idx, :].toarray()
        else:
            # Dense matrix or numpy array
            cis_counts = counts[numeric_idx:numeric_idx+1, :]

        # Check if cis feature has zero variance (critical for cis modeling)
        cis_feature_std = np.std(cis_counts)
        if cis_feature_std == 0:
            raise ValueError(
                f"Cis feature '{cis_feature}' has zero standard deviation across all cells. "
                f"Cannot model cis effects for a feature with constant values."
            )

        print(f"[INFO] Extracting 'cis' modality: {cis_feature} (from '{modality_name}')")

        # Use numeric index and keep original feature name. Copy the full feature_meta
        # row (if available) rather than a minimal frame, so feature_name_col — if it
        # names a column other than 'feature' — is still present to resolve against.
        if feature_meta is not None:
            cis_feature_meta = feature_meta.iloc[[numeric_idx]].copy()
            cis_feature_meta.index = [numeric_idx]
        else:
            cis_feature_meta = pd.DataFrame(index=[numeric_idx])
        if 'feature' not in cis_feature_meta.columns:
            cis_feature_meta['feature'] = cis_feature
        cis_feature_meta['modality_type'] = modality_name

        # Extract cell names from counts or meta
        if isinstance(counts, pd.DataFrame):
            cell_names = counts.columns.tolist()
        elif meta is not None and 'cell' in meta.columns:
            # Array or sparse matrix - get cell names from meta
            if len(meta) != counts.shape[1]:
                raise ValueError(
                    f"Cell count mismatch: meta has {len(meta)} cells but counts has {counts.shape[1]} cells"
                )
            cell_names = meta['cell'].tolist()
        else:
            warnings.warn(
                "Creating cis modality without cell_names. Modality will not be subsetted to match filtered cells.",
                UserWarning
            )
            cell_names = None

        if feature_names is not None:
            cis_feature_name_single = [feature_names[numeric_idx]]
        elif feature_name_col is None and resolved_via_counts_index:
            cis_feature_name_single = [cis_feature]
        else:
            cis_feature_name_single = None

        self.modalities['cis'] = Modality(
            name='cis',
            counts=cis_counts,
            feature_meta=cis_feature_meta,
            cell_names=cell_names,
            distribution='negbinom',
            cells_axis=1,
            min_count=self.min_count,
            feature_name_col=feature_name_col,
            feature_names=cis_feature_name_single,
            is_gene_identity=False,
        )

        return cis_feature, numeric_idx

    def _create_negbinom_modality(
        self,
        counts,
        modality_name: str,
        cis_feature: Optional[str] = None,
        cis_feature_idx: Optional[int] = None,
        feature_meta: Optional[pd.DataFrame] = None,
        meta: Optional[pd.DataFrame] = None,
        min_count: int = 1,
        feature_name_col: Optional[str] = None,
        feature_names: Optional[list] = None,
    ):
        """
        Create a generic negbinom modality (excluding cis feature if specified).

        Parameters
        ----------
        counts : pd.DataFrame, np.ndarray, or scipy.sparse matrix
            Feature counts (features × cells)
        modality_name : str
            Name for this modality
        cis_feature : str, optional
            If provided, this feature will be excluded from the modality
        cis_feature_idx : int, optional
            Numeric row index of cis feature (for exclusion when counts has numeric index)
        feature_meta : pd.DataFrame, optional
            Feature metadata. If None, creates minimal metadata from counts.index
        meta : pd.DataFrame, optional
            Cell metadata with 'cell' column. Used to get cell names if counts is not a DataFrame.
        feature_name_col : str, optional
            Column of `feature_meta` to use as the feature_id (see
            `Modality.__init__`'s "Feature identity resolution"). Mutually
            exclusive with `feature_names`.
        feature_names : list of str, optional
            Full-panel feature_id list, same length/order as the original
            (pre cis-exclusion/filtering) `counts`. Sliced down to the
            features actually kept in this modality before being passed on.
        """
        if modality_name in self.modalities:
            warnings.warn(f"Modality '{modality_name}' already exists. Overwriting.")

        # Prepare feature metadata
        if feature_meta is None:
            # Auto-create from DataFrame index if available, else require it for arrays.
            # Actual feature_id resolution (including using counts.index directly) is
            # handled by Modality.__init__ / resolve_feature_ids — this just guarantees
            # a non-None feature_meta of the right row count for row-positional filtering.
            if isinstance(counts, pd.DataFrame):
                if pd.api.types.is_integer_dtype(counts.index):
                    # Numeric index - no feature names available
                    raise ValueError(
                        "counts has numeric index but no feature_meta provided. "
                        "Either:\n"
                        "  1. Provide feature_meta with feature names/IDs, OR\n"
                        "  2. Set feature names as counts.index before initialization"
                    )
                feature_meta = pd.DataFrame(index=range(len(counts.index)))
            else:
                # Array or sparse matrix - feature_meta is REQUIRED
                raise ValueError(
                    "When counts is not a DataFrame, feature_meta must be provided. "
                    "feature_meta should contain feature names/IDs to enable plotting and analysis."
                )
        else:
            # feature_meta provided
            if len(feature_meta) != counts.shape[0]:
                raise ValueError(
                    f"feature_meta has {len(feature_meta)} rows but counts has {counts.shape[0]} rows. "
                    f"They must match (row i in counts = row i in feature_meta)."
                )
            feature_meta = feature_meta.copy()
            # NOTE: feature_meta's own index is intentionally left as-is (not reset to a
            # numeric range) — cis_feature_idx and the loop below are purely positional
            # (0..N-1 via `range`/`i`), and any genuine string index on feature_meta
            # should survive to Modality.__init__'s feature identity resolution.

        # Build list of features to keep
        features_to_keep = []

        for i in range(len(feature_meta)):
            # Skip cis feature
            if i == cis_feature_idx:
                continue

            # Check for zero std
            if isinstance(counts, pd.DataFrame):
                feature_std = counts.iloc[i].std()
            else:
                # Array or sparse matrix
                if hasattr(counts, 'toarray'):
                    feature_std = np.std(counts[i, :].toarray())
                else:
                    feature_std = np.std(counts[i, :])

            if feature_std == 0:
                continue  # Skip zero-std features

            features_to_keep.append(i)

        if len(features_to_keep) == 0:
            raise ValueError(f"No features left in '{modality_name}' after filtering!")

        # Filter counts and metadata
        counts_trans, mod_feature_meta = self._filter_features(counts, feature_meta, features_to_keep)

        # Extract cell names from counts or meta
        if isinstance(counts, pd.DataFrame):
            cell_names = counts.columns.tolist()
        elif meta is not None and 'cell' in meta.columns:
            if len(meta) != counts.shape[1]:
                raise ValueError(
                    f"Cell count mismatch: meta has {len(meta)} cells but counts has {counts.shape[1]} cells"
                )
            cell_names = meta['cell'].tolist()
        else:
            warnings.warn(
                f"Creating '{modality_name}' modality without cell_names. Modality will not be subsetted to match filtered cells.",
                UserWarning
            )
            cell_names = None

        # An explicit full-panel feature_names list is sliced down to the features kept
        # here; identity resolution itself (including the feature_name_col/column-cascade
        # fallback) is handled by Modality.__init__ / resolve_feature_ids.
        feature_names_for_modality = (
            [feature_names[i] for i in features_to_keep] if feature_names is not None else None
        )

        self.modalities[modality_name] = Modality(
            name=modality_name,
            counts=counts_trans,
            feature_meta=mod_feature_meta,
            cell_names=cell_names,
            distribution='negbinom',
            cells_axis=1,
            feature_name_col=feature_name_col,
            feature_names=feature_names_for_modality,
            is_gene_identity=False,
            min_count=min_count,
        )

    def _create_gene_modality(
        self,
        counts,
        cis_gene: Optional[str] = None,
        cis_gene_idx: Optional[int] = None,
        gene_meta: Optional[pd.DataFrame] = None,
        meta: Optional[pd.DataFrame] = None,
        min_count: int = 1,
        cis_only: bool = False,
        feature_name_col: Optional[str] = None,
        feature_names: Optional[list] = None,
    ):
        """
        Create 'gene' modality from gene counts (excluding cis gene if specified).

        Parameters
        ----------
        counts : pd.DataFrame, np.ndarray, or scipy.sparse matrix
            Gene counts (genes × cells)
        cis_gene : str, optional
            If provided, this gene will be excluded from the gene modality
        cis_gene_idx : int, optional
            Numeric row index of cis gene (for exclusion when counts has numeric index)
        gene_meta : pd.DataFrame, optional
            Gene metadata. If None, creates minimal metadata from counts.index
        meta : pd.DataFrame, optional
            Cell metadata with 'cell' column. Used to get cell names if counts is not a DataFrame.
        feature_name_col : str, optional
            Column of `gene_meta` to use as the feature_id (see
            `Modality.__init__`'s "Feature identity resolution"). Mutually
            exclusive with `feature_names`.
        feature_names : list of str, optional
            Full-panel feature_id list, same length/order as the original
            (pre cis-exclusion/filtering) `counts`. Sliced down to the genes
            actually kept in this modality before being passed on.
        """
        if 'gene' in self.modalities:
            warnings.warn("Gene modality already exists. Overwriting.")

        # Prepare gene metadata
        if gene_meta is None:
            # Auto-create from DataFrame index if available, else require it for arrays.
            # Actual feature_id resolution (including using counts.index directly) is
            # handled by Modality.__init__ / resolve_feature_ids — this just guarantees
            # a non-None gene_meta of the right row count for row-positional filtering.
            if isinstance(counts, pd.DataFrame):
                if pd.api.types.is_integer_dtype(counts.index):
                    # Numeric index - no gene names available
                    raise ValueError(
                        "counts has numeric index but no gene_meta provided. "
                        "Either:\n"
                        "  1. Provide gene_meta with gene names/IDs, OR\n"
                        "  2. Set gene names as counts.index before initialization"
                    )
                gene_meta = pd.DataFrame(index=range(len(counts.index)))
            else:
                # Array or sparse matrix - gene_meta is REQUIRED
                raise ValueError(
                    "When counts is not a DataFrame, gene_meta must be provided. "
                    "gene_meta should contain gene names/IDs to enable plotting and analysis."
                )
        else:
            # gene_meta provided
            if len(gene_meta) != counts.shape[0]:
                raise ValueError(
                    f"gene_meta has {len(gene_meta)} rows but counts has {counts.shape[0]} rows. "
                    f"They must match (row i in counts = row i in gene_meta)."
                )
            gene_meta = gene_meta.copy()
            # NOTE: gene_meta's own index is intentionally left as-is (not reset to a
            # numeric range) — cis_gene_idx and the loop below are purely positional
            # (0..N-1 via `range`/`i`), and any genuine string index on gene_meta
            # should survive to Modality.__init__'s feature identity resolution.

        # Pre-compute row standard deviations for all formats (dense, scipy sparse, pandas sparse).
        # Vectorised: avoids 31K per-row conversions in the loop below.
        if isinstance(counts, pd.DataFrame):
            if isinstance(counts.dtypes.iloc[0], pd.SparseDtype):
                # Pandas sparse DataFrame — convert to scipy sparse for vectorised std
                _sp = counts.sparse.to_coo().tocsr().astype(float)
                _mean = np.array(_sp.mean(axis=1)).flatten()
                _sp2 = _sp.copy()
                _sp2.data **= 2
                _sq_mean = np.array(_sp2.mean(axis=1)).flatten()
                row_stds = np.sqrt(np.maximum(_sq_mean - _mean ** 2, 0))
            else:
                # Regular dense DataFrame
                row_stds = counts.std(axis=1).values
        elif hasattr(counts, 'toarray'):
            # Scipy sparse matrix
            _sp = counts.astype(float)
            _mean = np.array(_sp.mean(axis=1)).flatten()
            _sp2 = _sp.copy()
            _sp2.data **= 2
            _sq_mean = np.array(_sp2.mean(axis=1)).flatten()
            row_stds = np.sqrt(np.maximum(_sq_mean - _mean ** 2, 0))
        else:
            # Dense numpy array
            row_stds = counts.std(axis=1)

        # Build list of features to keep
        features_to_keep = []

        for i in range(len(gene_meta)):
            # Skip cis gene
            if i == cis_gene_idx:
                continue

            # Skip zero-std genes
            if row_stds[i] == 0:
                continue

            features_to_keep.append(i)

        if len(features_to_keep) == 0 and not cis_only:
            raise ValueError(
                "No genes left after filtering! (Pass cis_only=True to bayesDREAM's "
                "constructor if this is intentional -- e.g. counts pre-subsetted "
                "upstream to just the cis gene for a cheap cis-only fit.)"
            )

        # Filter counts and metadata
        counts_trans, gene_feature_meta = self._filter_features(counts, gene_meta, features_to_keep)

        # Extract cell names from counts or meta
        if isinstance(counts, pd.DataFrame):
            cell_names = counts.columns.tolist()
        elif meta is not None and 'cell' in meta.columns:
            if len(meta) != counts.shape[1]:
                raise ValueError(
                    f"Cell count mismatch: meta has {len(meta)} cells but counts has {counts.shape[1]} cells"
                )
            cell_names = meta['cell'].tolist()
        else:
            warnings.warn(
                "Creating 'gene' modality without cell_names. Modality will not be subsetted to match filtered cells.",
                UserWarning
            )
            cell_names = None

        # An explicit full-panel feature_names list is sliced down to the genes kept here;
        # identity resolution itself (including the feature_name_col/column-cascade
        # fallback, with gene-identity bonus columns) is handled by Modality.__init__ /
        # resolve_feature_ids.
        gene_names_for_modality = (
            [feature_names[i] for i in features_to_keep] if feature_names is not None else None
        )

        self.modalities['gene'] = Modality(
            name='gene',
            counts=counts_trans,
            feature_meta=gene_feature_meta,
            cell_names=cell_names,
            distribution='negbinom',
            cells_axis=1,
            feature_name_col=feature_name_col,
            feature_names=gene_names_for_modality,
            is_gene_identity=True,
            min_count=min_count,
        )
        # Backfill conventional 'gene'/'gene_name' columns (from the resolved feature_id)
        # when neither existed already — many downstream consumers (plotting, summary
        # export, older analysis scripts) look these up by name rather than 'feature_id'.
        _gm = self.modalities['gene'].feature_meta
        for _col in ('gene', 'gene_name'):
            if _col not in _gm.columns:
                _gm[_col] = self.modalities['gene'].feature_ids

    def add_modality(
        self,
        name: str,
        modality: Modality,
        overwrite: bool = False
    ):
        """
        Add a pre-constructed Modality object to the model.

        Parameters
        ----------
        name : str
            Modality name (e.g., ``'my_data'``). Must be unique unless
            ``overwrite=True``.
        modality : Modality
            A fully constructed :class:`Modality` object.
        overwrite : bool, default False
            If True, replace an existing modality with the same name.

        Warns
        -----
        UserWarning
            If a ``negbinom`` modality is added without ``sum_factors`` set.
            You must assign ``modality.sum_factors`` (a cell-indexed DataFrame)
            before calling :meth:`fit_trans` on that modality.

        Raises
        ------
        ValueError
            If ``name`` already exists and ``overwrite=False``.
        """
        if name in self.modalities and not overwrite:
            raise ValueError(f"Modality '{name}' already exists. Use overwrite=True to replace it.")

        # Negbinom modalities require their own sum_factors for normalisation.
        # Primary and cis share the same DataFrame (handled by _init_sum_factors),
        # but all other negbinom modalities must have sum_factors set explicitly
        # by the caller before fit_trans() is called on them.
        if (modality.distribution == 'negbinom'
                and modality.sum_factors is None
                and name not in (self.primary_modality, 'cis')):
            import warnings
            warnings.warn(
                f"Negbinom modality '{name}' has no sum_factors set. "
                f"You must assign modality.sum_factors (a cell-indexed DataFrame) "
                f"before calling fit_trans() on this modality.",
                UserWarning,
                stacklevel=2,
            )

        self.modalities[name] = modality
        print(f"[INFO] Added modality '{name}': {modality}")

    def get_modality(self, name: str) -> Modality:
        """Get a modality by name."""
        if name not in self.modalities:
            raise KeyError(f"Modality '{name}' not found. Available: {list(self.modalities.keys())}")
        return self.modalities[name]

    def list_modalities(self) -> pd.DataFrame:
        """
        List all modalities with fitting status.

        Returns
        -------
        pd.DataFrame
            Summary of modalities with columns:
            - name: Modality name
            - distribution: Distribution type
            - n_features: Number of features
            - n_cells: Number of cells
            - fit_ntc: ✓ if fitted, ✗ if not fitted, - if not configured
            - fit_cis: ✓ if fitted, ✗ if not fitted, - if not applicable
            - fit_trans: ✓ if fitted, ✗ if not fitted

        Notes
        -----
        fit_ntc shows:
        - '-' if technical_group_code not set (no technical covariates configured)
        - '✗' if technical_group_code set but fit_ntc() not run
        - '✓' if fit_ntc() completed
        """
        if not self.modalities:
            return pd.DataFrame(columns=['name', 'distribution', 'n_features', 'n_cells',
                                        'fit_ntc', 'fit_cis', 'fit_trans'])

        # Check if technical groups are configured
        has_technical_groups = 'technical_group_code' in self.meta.columns

        rows = []
        for name, mod in self.modalities.items():
            # Check fitting status for technical fit
            # Only show as needed (✓/✗) if technical groups are configured
            if not has_technical_groups:
                has_technical = '-'  # Not configured/not needed
            else:
                # For 'cis' modality: check primary modality's technical fit status
                # (cis gene was included in primary modality's technical fit)
                if name == 'cis' and self.primary_modality in self.modalities:
                    primary_mod = self.modalities[self.primary_modality]
                    has_technical = '✓' if primary_mod.alpha_y_prefit is not None else '✗'
                else:
                    has_technical = '✓' if mod.alpha_y_prefit is not None else '✗'

            # fit_cis only applies to 'cis' modality
            if name == 'cis':
                # x_true is stored on the main model, not on the modality
                has_cis = '✓' if getattr(self, 'x_true', None) is not None else '✗'
            else:
                has_cis = '-'  # Not applicable

            # fit_trans only applies to trans modalities, not to 'cis'
            if name == 'cis':
                has_trans = '-'  # Not applicable - cis is the predictor, not a trans response
            else:
                has_trans = '✓' if mod.posterior_samples_trans is not None else '✗'

            rows.append({
                'name': name,
                'distribution': mod.distribution,
                'n_features': mod.dims['n_features'],
                'n_cells': mod.dims['n_cells'],
                'fit_ntc': has_technical,
                'fit_cis': has_cis,
                'fit_trans': has_trans
            })
        return pd.DataFrame(rows)

    # -----------------------------------------------------------------------
    # Re-expose core methods at class level so pdoc renders them here.
    # Docstrings flow from the implementation classes via functools.wraps in
    # _BayesDREAMCore; no documentation lives in this block.
    # -----------------------------------------------------------------------

    @functools.wraps(_BayesDREAMCore.set_technical_groups)
    def set_technical_groups(self, *args, **kwargs):
        return super().set_technical_groups(*args, **kwargs)

    @functools.wraps(_BayesDREAMCore.fit_ntc)
    def fit_ntc(self, *args, **kwargs):
        return super().fit_ntc(*args, **kwargs)

    @functools.wraps(_BayesDREAMCore.fit_cis)
    def fit_cis(self, *args, **kwargs):
        return super().fit_cis(*args, **kwargs)

    @functools.wraps(_BayesDREAMCore.fit_trans)
    def fit_trans(self, *args, **kwargs):
        return super().fit_trans(*args, **kwargs)

    @functools.wraps(_BayesDREAMCore.set_alpha_x)
    def set_alpha_x(self, *args, **kwargs):
        return super().set_alpha_x(*args, **kwargs)

    @functools.wraps(_BayesDREAMCore.set_alpha_y)
    def set_alpha_y(self, *args, **kwargs):
        return super().set_alpha_y(*args, **kwargs)

    @functools.wraps(_BayesDREAMCore.set_x_true)
    def set_x_true(self, *args, **kwargs):
        return super().set_x_true(*args, **kwargs)

    @functools.wraps(_BayesDREAMCore.adjust_ntc_sum_factor)
    def adjust_ntc_sum_factor(self, *args, **kwargs):
        return super().adjust_ntc_sum_factor(*args, **kwargs)

    @functools.wraps(_BayesDREAMCore.refit_sumfactor)
    def refit_sumfactor(self, *args, **kwargs):
        return super().refit_sumfactor(*args, **kwargs)

    @functools.wraps(_BayesDREAMCore.subset_cells)
    def subset_cells(self, *args, **kwargs):
        return super().subset_cells(*args, **kwargs)

    @functools.wraps(_BayesDREAMCore.permute_x_true)
    def permute_x_true(self, *args, **kwargs):
        return super().permute_x_true(*args, **kwargs)

    @functools.wraps(_BayesDREAMCore.save_ntc_fit)
    def save_ntc_fit(self, *args, **kwargs):
        return super().save_ntc_fit(*args, **kwargs)

    @functools.wraps(_BayesDREAMCore.save_cis_fit)
    def save_cis_fit(self, *args, **kwargs):
        return super().save_cis_fit(*args, **kwargs)

    @functools.wraps(_BayesDREAMCore.save_trans_fit)
    def save_trans_fit(self, *args, **kwargs):
        return super().save_trans_fit(*args, **kwargs)

    @functools.wraps(_BayesDREAMCore.load_ntc_fit)
    def load_ntc_fit(self, *args, **kwargs):
        return super().load_ntc_fit(*args, **kwargs)

    @functools.wraps(_BayesDREAMCore.load_cis_fit)
    def load_cis_fit(self, *args, **kwargs):
        return super().load_cis_fit(*args, **kwargs)

    @functools.wraps(_BayesDREAMCore.load_trans_fit)
    def load_trans_fit(self, *args, **kwargs):
        return super().load_trans_fit(*args, **kwargs)

    @functools.wraps(_BayesDREAMCore.save_ntc_summary)
    def save_ntc_summary(self, *args, **kwargs):
        return super().save_ntc_summary(*args, **kwargs)

    @functools.wraps(_BayesDREAMCore.save_cis_summary)
    def save_cis_summary(self, *args, **kwargs):
        return super().save_cis_summary(*args, **kwargs)

    @functools.wraps(_BayesDREAMCore.save_trans_summary)
    def save_trans_summary(self, *args, **kwargs):
        return super().save_trans_summary(*args, **kwargs)

    @functools.wraps(_BayesDREAMCore.add_y_at_x_log2fc)
    def add_y_at_x_log2fc(self, *args, **kwargs):
        return super().add_y_at_x_log2fc(*args, **kwargs)

    @functools.wraps(_BayesDREAMCore.classify_second_deriv_roots)
    def classify_second_deriv_roots(self, *args, **kwargs):
        return super().classify_second_deriv_roots(*args, **kwargs)

    def plot_technical_fit(self, *args, **kwargs):
        return super().plot_technical_fit(*args, **kwargs)

    def plot_cis_fit(self, *args, **kwargs):
        return super().plot_cis_fit(*args, **kwargs)

    def plot_trans_fit(self, *args, **kwargs):
        return super().plot_trans_fit(*args, **kwargs)

    def plot_xy_data(self, *args, **kwargs):
        return super().plot_xy_data(*args, **kwargs)

    def plot_trans_functions(self, *args, **kwargs):
        return super().plot_trans_functions(*args, **kwargs)

    def plot_parameter_ci_panel(self, *args, **kwargs):
        return super().plot_parameter_ci_panel(*args, **kwargs)

    def extract_posterior_dataframe(self, *args, **kwargs):
        return super().extract_posterior_dataframe(*args, **kwargs)

    def check_systematic_shift(self, *args, **kwargs):
        return super().check_systematic_shift(*args, **kwargs)

    def get_shift_window_cells(self, *args, **kwargs):
        return super().get_shift_window_cells(*args, **kwargs)

    def __repr__(self) -> str:
        """String representation."""
        n_cells = len(self.meta)
        n_modalities = len(self.modalities)
        modality_names = ', '.join(self.modalities.keys())
        lean_mods = [name for name, mod in self.modalities.items() if mod.is_ntc_lean]
        lean_line = ""
        if lean_mods or self.is_cis_lean:
            parts = []
            if lean_mods:
                parts.append(f"ntc=[{', '.join(lean_mods)}]")
            if self.is_cis_lean:
                parts.append("cis=True")
            lean_line = f"  LEAN-LOADED ({', '.join(parts)}) — point estimates only, see is_ntc_lean/is_cis_lean,\n"

        return (
            f"bayesDREAM(\n"
            f"  cis_gene='{self.cis_gene}',\n"
            f"  n_cells={n_cells},\n"
            f"  n_modalities={n_modalities},\n"
            f"  modalities=[{modality_names}],\n"
            f"  primary_modality='{self.primary_modality}',\n"
            f"  device={self.device}\n"
            f"{lean_line}"
            f")"
        )


# Copy docstrings from ModelPlottingMixin / DiagnosticsMixin to the forwarding
# stubs above. We don't use functools.wraps because that copies __qualname__,
# which would cause pdoc to attribute the methods to the mixin's own (hidden
# via __pdoc__) page rather than showing them on bayesDREAM.
for _plot_method in [
    "plot_technical_fit", "plot_cis_fit", "plot_trans_fit",
    "plot_xy_data", "plot_trans_functions",
    "plot_parameter_ci_panel", "extract_posterior_dataframe",
]:
    _src = getattr(_ModelPlottingMixin, _plot_method, None)
    if _src and _src.__doc__:
        bayesDREAM.__dict__[_plot_method].__doc__ = _src.__doc__

for _diag_method in ["check_systematic_shift", "get_shift_window_cells"]:
    _src = getattr(_DiagnosticsMixin, _diag_method, None)
    if _src and _src.__doc__:
        bayesDREAM.__dict__[_diag_method].__doc__ = _src.__doc__
