"""Deterministic screening rankers for small catalyst datasets."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from pipeline.search.design_space import encode_population

TREE_ENSEMBLE_SIZE = 256  # Extra-Trees ensemble size balancing variance stability and scan throughput
MIN_TRAINING_ROWS = 20  # Minimum valid observations required before fitting a tree ranker
MIN_RANK_CORRELATION = 0.20  # Minimum held-out group Spearman rho to authorize model-guided ranking
CLASS_BIAS_WEIGHT = 0.25  # Damping factor applied to empirical-Bayes class residual offsets
CLASS_BIAS_PRIOR_ROWS = 5  # Conjugate shrinkage pseudocount n_0 in w = n / (n + n_0)
INVALIDITY_PENALTY = 0.75  # Acquisition penalty (eV or V) per unit probability of failed relaxation
ORR_UNCERTAINTY_BONUS = 0.25  # Upper-confidence-bound exploration bonus multiplier on ensemble std (V)
CLASS_SUCCESS_WEIGHT = 0.75  # Branch-scheduling priority bonus per unit class hit probability
CLASS_SUCCESS_PRIOR_ROWS = 5  # Beta-Binomial pseudocount n_0 for smoothing class hit rates
CENSORED_E_ACT_PENALTY_EV = 5.0  # Ceiling barrier (eV) assigned to right-censored BEP observations


APPLICATION_OUTCOMES = {
    "turquoise_hydrogen": "E_act",
    "fuel_cell_orr": "orr_overpotential_V",
}


def _application_outcome(application: str) -> str:
    """Return the minimized outcome column for an application."""
    outcome = APPLICATION_OUTCOMES.get(application)
    if outcome is None:
        raise ValueError(f"unknown application {application}")
    return outcome


def _metric_eligibility(frame, application: str, pyrolysis_gates: dict) -> np.ndarray:
    """Valid, finite outcome rows that also pass the pyrolysis gate columns.

    Missing outcome, validity or gate columns fail closed (all False).
    """
    outcome = _application_outcome(application)
    if outcome not in frame.columns or "valid" not in frame.columns:
        return np.zeros(len(frame), dtype=bool)
    values = pd.to_numeric(frame[outcome], errors="coerce").to_numpy(dtype=float)
    eligible = frame["valid"].eq(True).to_numpy() & np.isfinite(values)
    if application == "turquoise_hydrogen":
        if not set(pyrolysis_gates).issubset(frame.columns):
            return np.zeros(len(frame), dtype=bool)
        for column, required in pyrolysis_gates.items():
            eligible &= frame[column].eq(required).to_numpy()
    return eligible


def screening_metric_eligibility(frame, application: str) -> np.ndarray:
    """Return rows whose metric may guide discovery or count as a hit.

    Pyrolysis values clipped at the model floor are censored observations, not
    evidence of a low barrier.  Non-viable pyrolysis structures likewise must
    not train or reward the search policy.  Missing gate columns fail closed.

    Args:
        frame: Screening records containing validity and application metrics.
        application: ``turquoise_hydrogen`` or ``fuel_cell_orr``.

    Returns:
        Boolean eligibility mask aligned with ``frame``.
    """
    return _metric_eligibility(
        frame, application, {"E_act_censored": False, "pyrolysis_viable": True})


def training_metric_eligibility(frame, application: str) -> np.ndarray:
    """Return rows permitted to train the continuous metric ranker.

    Censored pyrolysis barriers remain useful negative evidence: they identify
    the over-binding region, but their numerical floor is not a measured target.
    Non-viable phases remain excluded because selection cannot act on them.

    Args:
        frame: Screening records containing validity and application metrics.
        application: ``turquoise_hydrogen`` or ``fuel_cell_orr``.

    Returns:
        Boolean training mask aligned with ``frame``.
    """
    return _metric_eligibility(frame, application, {"pyrolysis_viable": True})


@dataclass(frozen=True)
class RankerDiagnostics:
    """Out-of-fold evidence deciding whether predictions may rank candidates."""

    sample_count: int
    held_out_group_count: int
    validation_strategy: str
    spearman_correlation: float
    model_mae: float
    baseline_mae: float
    ranking_validated: bool

    @property
    def acquisition_mode(self) -> str:
        """Return the acquisition behavior authorized by this evidence.

        Returns:
            ``validated_quality`` or conservative catalyst-quality ranking.
        """
        if self.ranking_validated:
            return "validated_quality"
        return "catalyst_quality"


def valid_training_row_count(frame, application: str) -> int:
    """Count rows that can actually train the requested ranker.

    Args:
        frame: Tabular candidate or result records.
        application: Scientific objective, such as pyrolysis or ORR.

    Returns:
        Computed `int` value in the units documented above.
    """
    eligible = training_metric_eligibility(frame, application)
    count = 0
    for position, (_, row) in enumerate(frame.iterrows()):
        if not eligible[position]:
            continue
        try:
            (
                ast.literal_eval(row["genome"])
                if isinstance(row["genome"], str)
                else tuple(row["genome"])
            )
            count += 1
        except (ValueError, TypeError, SyntaxError, KeyError):
            continue
    return count


def merge_compatible_evidence(current, ledger, protocol_id: str):
    """Merge prior same-protocol observations without inventing compatibility.

    Args:
        current: Current used by this operation.
        ledger: Ledger used by this operation.
        protocol_id: Protocol id used by this operation.

    Returns:
        Computed result described above.
    """
    import pandas as pd

    frames = [current]
    if ledger is not None and len(ledger) and 'screening_protocol' in ledger.columns:
        compatible = ledger[ledger['screening_protocol'] == protocol_id]
        if len(compatible):
            frames.insert(0, compatible)
    merged = pd.concat(frames, ignore_index=True)
    if 'genome' in merged.columns:
        merged = merged.drop_duplicates('genome', keep='last').reset_index(drop=True)
    return merged


@dataclass
class TreeRanker:
    """Wrap a fitted small-data ranker and its uncertainty ensemble.

    Attributes:
        application: Configured application value.
        model: Configured model value.
        target_columns: Configured target columns value.
        diagnostics: Out-of-fold validation diagnostics for the primary target.
        class_bias: Within-class residual calibration offsets.
        secondary_models: Optional ensemble regressors keyed by objective name.
        secondary_class_bias: Optional per-class bias maps for secondary models.
        secondary_diagnostics: Optional validation diagnostics for secondary models.
    """

    application: str
    model: object
    target_columns: tuple[str, ...]
    diagnostics: RankerDiagnostics
    class_bias: dict[str, float]
    secondary_models: dict[str, object] = field(default_factory=dict)
    secondary_class_bias: dict[str, dict[str, float]] = field(default_factory=dict)
    secondary_diagnostics: dict[str, RankerDiagnostics] = field(default_factory=dict)
    region_bias: dict[str, float] = field(default_factory=dict)

    def _primary(self, raw) -> np.ndarray:
        return _primary_target(raw, self.application)

    def _genome_bias(self, genome: tuple) -> float:
        if self.region_bias:
            from pipeline.search.discovery import discovery_region

            region_key = "|".join(discovery_region(genome))
            if region_key in self.region_bias:
                return float(self.region_bias[region_key])
        return float(self.class_bias.get(str(genome[0]), 0.0))

    def predict(
        self, genomes, *, uncertainty: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        # sklearn validates and converts X on every individual DecisionTree
        # call.  The encoder already guarantees a finite dense matrix, so do
        # that conversion once instead of hundreds of times per scan batch.
        """Predict outputs and uncertainty for one feature vector.

        Args:
            genomes: Encoded catalyst candidates to score.
            uncertainty: Whether prediction uncertainty should be returned.

        Returns:
            Predicted outputs paired with model uncertainty.
        """
        x = np.asarray(encode_population(genomes), dtype=np.float32, order="C")
        total = np.zeros(len(x), dtype=float)
        total_sq = np.zeros(len(x), dtype=float) if uncertainty else None
        for tree in self.model.estimators_:
            member = self._primary(tree.predict(x, check_input=False))
            total += member
            if total_sq is not None:
                total_sq += member * member
        count = len(self.model.estimators_)
        mean = total / count
        if total_sq is None:
            uncertainty_values = np.zeros(len(x), dtype=float)
        else:
            variance = np.maximum(0.0, total_sq / count - mean * mean)
            uncertainty_values = np.sqrt(variance)
        if self.region_bias:
            offsets = [self._genome_bias(genome) for genome in genomes]
        else:
            offsets = [self.class_bias.get(str(genome[0]), 0.0) for genome in genomes]
        mean += CLASS_BIAS_WEIGHT * np.asarray(offsets, dtype=float)
        # Class calibration shifts every tree equally and therefore cannot
        # change ensemble variance. Streaming moments avoid a batch-by-tree
        # allocation in every shard.
        return mean, uncertainty_values

    def apply_validation_calibration(self, database: str) -> dict[str, float]:
        """Update class and regional bias offsets using validation residuals.

        Args:
            database: SQLite validation database path containing observations.

        Returns:
            Updated mapping of material class to calibrated residual bias.
        """
        from pathlib import Path
        from pipeline.search.adaptive_validation import (
            class_calibration,
            regional_calibration,
        )

        if not database or not Path(database).exists():
            return dict(self.class_bias)
        calibration = class_calibration(str(database), self.application)
        for material_class, stats in calibration.items():
            n = int(stats.get("n", 0))
            bias = float(stats.get("bias", 0.0))
            if n > 0 and np.isfinite(bias):
                weight = n / (n + CLASS_BIAS_PRIOR_ROWS)
                current = self.class_bias.get(str(material_class), 0.0)
                self.class_bias[str(material_class)] = float(
                    current + weight * bias
                )
        regions = regional_calibration(str(database), self.application)
        for region, stats in regions.items():
            n = int(stats.get("n", 0))
            bias = float(stats.get("bias", 0.0))
            if n > 0 and np.isfinite(bias):
                material_class = str(region).split("|", 1)[0]
                base = self.class_bias.get(material_class, 0.0)
                weight = n / (n + CLASS_BIAS_PRIOR_ROWS)
                self.region_bias[str(region)] = float(base + weight * bias)
        return dict(self.class_bias)

    def apply_calibration_artifact(
        self, calibration_path: str | None, *, database: str | None = None
    ) -> dict[str, float]:
        """Apply persisted DFT active-learning calibration from JSON.

        Args:
            calibration_path: Path to the active-learning calibration JSON file.
            database: Optional SQLite path for validation_observations replay.

        Returns:
            Updated class_bias mapping after applying empirical-Bayes calibration.
        """
        import json
        from pathlib import Path
        from pipeline.search.adaptive_validation import (
            class_calibration,
            seed_validation_from_artifact,
        )

        if not calibration_path or not Path(calibration_path).is_file():
            if database:
                return self.apply_validation_calibration(str(database))
            return dict(self.class_bias)
        path = Path(calibration_path)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            if database:
                return self.apply_validation_calibration(str(database))
            return dict(self.class_bias)
        if not isinstance(payload, dict):
            if database:
                return self.apply_validation_calibration(str(database))
            return dict(self.class_bias)
        if database:
            seed_validation_from_artifact(str(database), self.application, path)
            self.apply_validation_calibration(str(database))
            calibrated_classes = set(
                class_calibration(str(database), self.application)
            )
        else:
            calibrated_classes = set()
        app_payload = payload
        apps_map = payload.get("applications")
        if isinstance(apps_map, dict) and isinstance(
            apps_map.get(self.application), dict
        ):
            app_payload = apps_map[self.application]
        delta_map = app_payload.get("class_bias_delta_eV")
        if isinstance(delta_map, dict):
            for material_class, delta in delta_map.items():
                if str(material_class) in calibrated_classes:
                    continue
                try:
                    val = float(delta)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(val):
                    current = self.class_bias.get(str(material_class), 0.0)
                    self.class_bias[str(material_class)] = float(current + val)
                    calibrated_classes.add(str(material_class))
        bias_map = app_payload.get("class_bias_eV")
        if isinstance(bias_map, dict):
            for material_class, target_bias in bias_map.items():
                if str(material_class) in calibrated_classes:
                    continue
                try:
                    val = float(target_bias)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(val):
                    self.class_bias[str(material_class)] = val
        region_map = app_payload.get("region_bias_eV")
        if isinstance(region_map, dict):
            for region, target_bias in region_map.items():
                if str(region) in self.region_bias:
                    continue
                try:
                    val = float(target_bias)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(val):
                    self.region_bias[str(region)] = val
        return dict(self.class_bias)


def _extract_secondary_targets(
    row, application: str
) -> dict[str, float]:
    """Extract finite secondary objective targets from a training row when present."""
    targets: dict[str, float] = {}
    if application == "turquoise_hydrogen":
        coking_val = np.nan
        c_disp = np.nan
        if "c_height_above_surface_A" in row:
            try:
                raw_ch = float(row["c_height_above_surface_A"])
                if np.isfinite(raw_ch):
                    c_disp = abs(raw_ch)
            except (TypeError, ValueError):
                c_disp = np.nan
        if "coking_index" in row:
            try:
                candidate_val = float(row["coking_index"])
            except (TypeError, ValueError):
                candidate_val = np.nan
            if np.isfinite(candidate_val):
                # Negate coking_index = dE_C - 2*dE_H (Nikolla et al. 2008) so higher values
                # indicate stronger carbon binding relative to H*, plus interfacial C displacement.
                coking_val = -candidate_val + (c_disp if np.isfinite(c_disp) else 0.0)
        if not np.isfinite(coking_val) and np.isfinite(c_disp):
            # For MoltenMetal (where coking_index is NaN / out_of_scope), use the
            # externally validated interfacial carbon displacement |c_height_above_surface_A|.
            coking_val = float(c_disp)
        if not np.isfinite(coking_val) and "coking_index_raw_slab" in row:
            try:
                raw_slab = float(row["coking_index_raw_slab"])
                if np.isfinite(raw_slab):
                    coking_val = -raw_slab
            except (TypeError, ValueError):
                pass
        try:
            de_h = float(row["dE_H"]) if "dE_H" in row else np.nan
            de_c = float(row["dE_C"]) if "dE_C" in row else np.nan
        except (TypeError, ValueError):
            de_h, de_c = np.nan, np.nan
        if not np.isfinite(coking_val) and np.isfinite(de_h) and np.isfinite(de_c):
            coking_val = float(2.0 * de_h - de_c)
        if np.isfinite(coking_val):
            targets["coking_susceptibility_eV"] = float(coking_val)
        if np.isfinite(de_h) and np.isfinite(de_c):
            from pipeline.evidence.pyrolysis_benchmark import _row_h2_mu_eV

            # Endothermic product-release barrier from the catalytic cycle span:
            # 2 H* -> H2(g) costs (-2*dE_H + mu_H2), and C* removal relative to
            # gas-phase H2 chemical potential mu_H2(T, P) costs -(dE_C + 2*mu_H2).
            h2_mu = _row_h2_mu_eV(row if isinstance(row, dict) else dict(row))
            dg_c = de_c + 2.0 * h2_mu
            targets["desorption_overbinding_penalty_eV"] = float(
                max(-2.0 * de_h + h2_mu, -dg_c, 0.0)
            )
    elif application == "fuel_cell_orr":
        binding = np.nan
        if "binding_strength" in row:
            try:
                binding = float(row["binding_strength"])
            except (TypeError, ValueError):
                binding = np.nan
        if not np.isfinite(binding) and "dG_OH_eV" in row and "dG_O_eV" in row:
            try:
                dg_oh = float(row["dG_OH_eV"])
                dg_o = float(row["dG_O_eV"])
                if np.isfinite(dg_oh) and np.isfinite(dg_o):
                    binding = float(abs(dg_oh) + abs(dg_o))
            except (TypeError, ValueError):
                binding = np.nan
        if np.isfinite(binding):
            targets["oxide_overbinding_penalty_eV"] = float(binding)
    return targets


def _fit_secondary_objectives(
    raw_rows: list,
    encoded: np.ndarray,
    groups: np.ndarray,
    application: str,
    random_state: int,
) -> tuple[dict[str, object], dict[str, dict[str, float]], dict[str, RankerDiagnostics]]:
    """Fit auxiliary tree ensembles for secondary physical objectives when present."""
    from scipy.stats import spearmanr
    from sklearn.ensemble import ExtraTreesRegressor

    by_name: dict[str, list[tuple[int, float]]] = {}
    for idx, row in enumerate(raw_rows):
        for name, val in _extract_secondary_targets(row, application).items():
            by_name.setdefault(name, []).append((idx, val))

    models: dict[str, object] = {}
    biases: dict[str, dict[str, float]] = {}
    diagnostics_map: dict[str, RankerDiagnostics] = {}

    for offset, (name, pairs) in enumerate(sorted(by_name.items()), start=1):
        if len(pairs) < MIN_TRAINING_ROWS:
            continue
        indices = np.asarray([p[0] for p in pairs], dtype=int)
        y_sec = np.asarray([p[1] for p in pairs], dtype=float)
        if np.ptp(y_sec) <= 1e-12:
            continue
        x_sec = encoded[indices]
        g_sec = groups[indices]
        unique_groups = np.unique(g_sec)
        sec_group_count = len(unique_groups)
        sec_model = ExtraTreesRegressor(
            n_estimators=64,
            min_samples_leaf=1,
            max_features=1.0,
            random_state=random_state + offset,
            n_jobs=-1,
        )
        # Leave-one-material-class-out cross-validation for genuine out-of-fold diagnostics
        oof_preds = np.empty_like(y_sec, dtype=float)
        if sec_group_count >= 2:
            for mc in unique_groups:
                val_mask = g_sec == mc
                train_mask = ~val_mask
                fold_model = ExtraTreesRegressor(
                    n_estimators=min(128, max(32, int(train_mask.sum()) * 8)),
                    min_samples_leaf=1,
                    random_state=random_state + offset,
                )
                fold_model.fit(x_sec[train_mask], y_sec[train_mask])
                oof_preds[val_mask] = fold_model.predict(x_sec[val_mask])
        else:
            oof_preds = np.full_like(y_sec, float(np.median(y_sec)), dtype=float)
        sec_model.fit(x_sec, y_sec)
        in_sample = sec_model.predict(x_sec)
        residual = y_sec - in_sample
        global_bias = float(np.mean(residual))
        sec_bias = {}
        for material_class in unique_groups:
            mask = g_sec == material_class
            sec_bias[str(material_class)] = float(
                (residual[mask].sum() + CLASS_BIAS_PRIOR_ROWS * global_bias)
                / (mask.sum() + CLASS_BIAS_PRIOR_ROWS)
            )
        corr = float(spearmanr(y_sec, oof_preds).statistic)
        if not np.isfinite(corr):
            corr = 0.0
        mae = float(np.mean(np.abs(y_sec - oof_preds)))
        base_mae = float(np.mean(np.abs(y_sec - np.median(y_sec))))
        models[name] = sec_model
        biases[name] = sec_bias
        diagnostics_map[name] = RankerDiagnostics(
            sample_count=len(y_sec),
            held_out_group_count=sec_group_count,
            validation_strategy="held_out_material_class_cv",
            spearman_correlation=corr,
            model_mae=mae,
            baseline_mae=base_mae,
            ranking_validated=bool(
                sec_group_count >= 2
                and corr >= MIN_RANK_CORRELATION
                and mae <= base_mae
            ),
        )
    return models, biases, diagnostics_map


def fit_tree_ranker(
    frame,
    application: str,
    random_state: int = 20260721,
    *,
    validation_database: str | None = None,
    calibration_artifact: str | None = None,
) -> TreeRanker:
    """Fit the application-specific form validated by prospective pilots.

    Args:
        frame: Tabular candidate or result records.
        application: Scientific objective, such as pyrolysis or ORR.
        random_state: Random state used by this operation.
        validation_database: Optional SQLite validation database for residual feedback.
        calibration_artifact: Optional JSON path with persisted DFT calibration.

    Returns:
        Computed `TreeRanker` result.
    """
    from scipy.stats import spearmanr
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.model_selection import GroupKFold, KFold

    if application == "turquoise_hydrogen":
        columns = ("E_act",)
    elif application == "fuel_cell_orr":
        columns = ("orr_overpotential_V",)
    else:
        raise ValueError(f"unknown application {application}")
    rows, genomes, raw_rows = [], [], []
    eligible = training_metric_eligibility(frame, application)
    for position, (_, row) in enumerate(frame.iterrows()):
        if not eligible[position]:
            continue
        try:
            values = [float(row[column]) for column in columns]
            if (
                application == "turquoise_hydrogen"
                and row.get("E_act_censored", False) == True
            ):
                values[0] = CENSORED_E_ACT_PENALTY_EV
            genome = (
                ast.literal_eval(row["genome"])
                if isinstance(row["genome"], str)
                else tuple(row["genome"])
            )
            rows.append(values)
            genomes.append(genome)
            raw_rows.append(row)
        except (ValueError, TypeError, SyntaxError, KeyError):
            continue
    if len(rows) < MIN_TRAINING_ROWS:
        raise ValueError(
            f"tree ranker requires at least {MIN_TRAINING_ROWS} valid rows; got {len(rows)}"
        )
    y = np.asarray(rows, float)
    y = y[:, 0]
    encoded = encode_population(genomes)
    observed_primary = _primary_target(y, application)
    # Hold out whole material classes. Fine-grained discovery regions are often
    # unique in a small calibration set and would therefore provide no stronger
    # separation than ordinary row-wise folds.
    groups = np.asarray([str(genome[0]) for genome in genomes])
    group_count = len(np.unique(groups))
    out_of_fold = np.empty_like(y)
    baseline_predictions = np.empty(len(observed_primary), dtype=float)
    if group_count >= 2:
        folds = GroupKFold(n_splits=min(5, group_count))
        for train, test in folds.split(encoded, y, groups):
            validation_model = ExtraTreesRegressor(
                n_estimators=TREE_ENSEMBLE_SIZE,
                min_samples_leaf=1,
                max_features=1.0,
                random_state=random_state,
                n_jobs=-1,
            )
            validation_model.fit(encoded[train], y[train])
            out_of_fold[test] = validation_model.predict(encoded[test])
            baseline_predictions[test] = np.median(observed_primary[train])
        predicted_primary = _primary_target(out_of_fold, application)
    else:
        predicted_primary = np.full(len(observed_primary), np.median(observed_primary))
        baseline_predictions.fill(np.median(observed_primary))
    correlation = float(spearmanr(observed_primary, predicted_primary).statistic)
    if not np.isfinite(correlation):
        correlation = 0.0
    model_mae = float(np.mean(np.abs(observed_primary - predicted_primary)))
    baseline_mae = float(np.mean(np.abs(observed_primary - baseline_predictions)))
    diagnostics = RankerDiagnostics(
        sample_count=len(rows),
        held_out_group_count=group_count,
        validation_strategy="held_out_material_class_cv",
        spearman_correlation=correlation,
        model_mae=model_mae,
        baseline_mae=baseline_mae,
        ranking_validated=(
            group_count >= 2
            and correlation >= MIN_RANK_CORRELATION
            and model_mae < baseline_mae
        ),
    )
    # Correct only persistent within-class residuals. Five pseudo-observations
    # at the global residual shrink sparse classes toward no correction.
    calibration_predictions = np.empty_like(y)
    calibration_folds = KFold(n_splits=5, shuffle=True, random_state=77)
    for train, test in calibration_folds.split(encoded):
        calibration_model = ExtraTreesRegressor(
            n_estimators=64,
            min_samples_leaf=2,
            max_features=1.0,
            random_state=21,
            n_jobs=-1,
        )
        calibration_model.fit(encoded[train], y[train])
        calibration_predictions[test] = calibration_model.predict(encoded[test])
    residual = observed_primary - _primary_target(
        calibration_predictions, application
    )
    global_bias = float(np.mean(residual))
    class_bias = {}
    for material_class in np.unique(groups):
        mask = groups == material_class
        class_bias[str(material_class)] = float(
            (residual[mask].sum() + CLASS_BIAS_PRIOR_ROWS * global_bias)
            / (mask.sum() + CLASS_BIAS_PRIOR_ROWS)
        )
    # With tens to hundreds of calibration rows, 1024 trees add repeated
    # inference work without useful independent evidence.  The fixed 256-tree
    # ensemble retains deterministic uncertainty and ranking while keeping a
    # production-scale indexed scan tractable.
    model = ExtraTreesRegressor(
        n_estimators=TREE_ENSEMBLE_SIZE,
        min_samples_leaf=1,
        max_features=1.0,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(encoded, y)
    sec_models, sec_biases, sec_diagnostics = _fit_secondary_objectives(
        raw_rows, encoded, groups, application, random_state
    )
    ranker = TreeRanker(
        application,
        model,
        columns,
        diagnostics,
        class_bias,
        secondary_models=sec_models,
        secondary_class_bias=sec_biases,
        secondary_diagnostics=sec_diagnostics,
    )
    if calibration_artifact is not None:
        ranker.apply_calibration_artifact(
            calibration_artifact, database=validation_database
        )
    elif validation_database is not None:
        ranker.apply_validation_calibration(validation_database)
    return ranker


def _primary_target(raw, application: str) -> np.ndarray:
    """Convert fitted targets to the scalar quantity used for candidate ranking."""
    values = np.asarray(raw, float)
    if values.ndim == 1 or values.shape[1] == 1:
        return values.reshape(-1)
    d_oh, d_o, d_ooh = values.T
    # Keep the continuous CHE value: clipping destroys rank information.
    return 1.23 + np.maximum.reduce([d_ooh - 4.92, d_o - d_ooh, d_oh - d_o, -d_oh])


def _build_tree_objectives(
    genomes,
    ranker: TreeRanker,
    builder_fn,
    *,
    kappa: float = 0.0,
    return_uncertainty: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Compute robust objective matrix (and optional uncertainty) from an objective builder."""
    from pipeline.screening.objectives import robust_objective_matrix

    need_std = return_uncertainty or kappa > 0.0
    means, stds = builder_fn(genomes, ranker, uncertainty=need_std)
    scores = robust_objective_matrix(means, stds, kappa=kappa)
    return (scores, stds) if return_uncertainty else scores


def turquoise_tree_objectives(
    genomes,
    ranker: TreeRanker,
    *,
    kappa: float = 0.0,
    return_uncertainty: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Extract turquoise-hydrogen ranking targets from a screening frame.

    Args:
        genomes: Encoded catalyst candidates to score.
        ranker: Fitted tree ranker used for objective prediction.
        kappa: Non-negative lower-confidence-bound uncertainty multiplier.
        return_uncertainty: Whether to return ``(objectives, stds)``.

    Returns:
        ``(N, 4)`` objective array, or ``(objectives, stds)`` when requested.
    """
    from pipeline.screening.objectives import build_turquoise_objectives

    return _build_tree_objectives(
        genomes,
        ranker,
        build_turquoise_objectives,
        kappa=kappa,
        return_uncertainty=return_uncertainty,
    )


def orr_tree_objectives(
    genomes,
    ranker: TreeRanker,
    *,
    kappa: float = 0.0,
    return_uncertainty: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Extract ORR ranking targets from a screening frame.

    Args:
        genomes: Encoded catalyst candidates to score.
        ranker: Fitted tree ranker used for objective prediction.
        kappa: Non-negative lower-confidence-bound uncertainty multiplier.
        return_uncertainty: Whether to return ``(objectives, stds)``.

    Returns:
        ``(N, 4)`` objective array, or ``(objectives, stds)`` when requested.
    """
    from pipeline.screening.objectives import build_orr_objectives

    return _build_tree_objectives(
        genomes,
        ranker,
        build_orr_objectives,
        kappa=kappa,
        return_uncertainty=return_uncertainty,
    )


def orr_catalyst_acquisition(
    predicted_overpotential: np.ndarray,
    uncertainty: np.ndarray,
    validity_probability: np.ndarray,
) -> np.ndarray:
    """Score ORR candidates by quality, validity, and bounded exploration.

    Higher values are preferred. Coefficients are fixed in volts and preserve
    every historical v2-v8 hit count while improving the first unified batch.

    Args:
        predicted_overpotential: Predicted ORR overpotential in volts.
        uncertainty: Ensemble standard deviation in volts.
        validity_probability: Probability that screening will produce a valid result.

    Returns:
        One finite acquisition score per candidate; higher values rank first.
    """
    predicted = np.asarray(predicted_overpotential, dtype=float)
    spread = np.asarray(uncertainty, dtype=float)
    validity = np.asarray(validity_probability, dtype=float)
    if predicted.shape != spread.shape or predicted.shape != validity.shape:
        raise ValueError("ORR acquisition inputs must have identical shapes")
    if np.any(~np.isfinite(predicted)) or np.any(~np.isfinite(spread)):
        raise ValueError("ORR acquisition inputs must be finite")
    if np.any((validity < 0.0) | (validity > 1.0)):
        raise ValueError("ORR validity probabilities must be in [0, 1]")
    return (
        -predicted
        - INVALIDITY_PENALTY * (1.0 - validity)
        + ORR_UNCERTAINTY_BONUS * spread
    )


def turquoise_catalyst_acquisition(
    predicted_activation_energy: np.ndarray,
    validity_probability: np.ndarray,
) -> np.ndarray:
    """Score low-barrier candidates while penalizing failed evaluations.

    Args:
        predicted_activation_energy: Predicted activation energy in electronvolts.
        validity_probability: Probability that screening produces a valid result.

    Returns:
        One finite acquisition score per candidate; higher values rank first.
    """
    predicted = np.asarray(predicted_activation_energy, dtype=float)
    validity = np.asarray(validity_probability, dtype=float)
    if predicted.shape != validity.shape:
        raise ValueError("turquoise acquisition inputs must have identical shapes")
    if np.any(~np.isfinite(predicted)):
        raise ValueError("turquoise activation predictions must be finite")
    if np.any((validity < 0.0) | (validity > 1.0)):
        raise ValueError("turquoise validity probabilities must be in [0, 1]")
    return -predicted - INVALIDITY_PENALTY * (1.0 - validity)


def class_success_probability(
    frame, genomes, application: str
) -> np.ndarray:
    """Estimate smoothed catalyst-hit probability for each material class.

    Args:
        frame: Completed screening records available before selection.
        genomes: Candidate genomes receiving class feedback.
        application: ``turquoise_hydrogen`` or ``fuel_cell_orr``.

    Returns:
        One probability per candidate, estimated only from completed outcomes.
    """
    outcome = _application_outcome(application)
    if (
        application == "turquoise_hydrogen"
        and {"full_simulation_score", "full_simulation_status"}.issubset(frame.columns)
    ):
        full_values = pd.to_numeric(frame["full_simulation_score"], errors="coerce")
        full_valid = frame["full_simulation_status"].eq("complete") & full_values.notna()
        if full_valid.any():
            values = full_values.to_numpy(float)
            valid = full_valid.to_numpy(bool)
        else:
            values = np.asarray(frame[outcome], dtype=float)
            valid = screening_metric_eligibility(frame, application)
    else:
        values = np.asarray(frame[outcome], dtype=float)
        valid = screening_metric_eligibility(frame, application)
    if not np.any(valid):
        raise ValueError("class success feedback requires valid outcomes")
    # Define a catalyst "hit" as falling in the best 20% quintile of valid outcomes.
    threshold = float(np.quantile(values[valid], 0.20))
    hits = valid & (np.nan_to_num(values, nan=np.inf) <= threshold)
    classes = np.asarray(
        [
            str(ast.literal_eval(raw)[0]) if isinstance(raw, str) else str(raw[0])
            for raw in frame["genome"]
        ]
    )
    # Beta(2, 8) Laplace-smoothed global rate (2 / (2 * 5) = 0.20 prior matching the
    # 20% quintile), followed by Beta-Binomial shrinkage with pseudocount n_0 = 5.
    global_rate = float(
        (hits.sum() + 2.0) / (len(hits) + 2 * CLASS_SUCCESS_PRIOR_ROWS)
    )
    rates = {}
    for material_class in np.unique(classes):
        mask = classes == material_class
        rates[material_class] = float(
            (hits[mask].sum() + CLASS_SUCCESS_PRIOR_ROWS * global_rate)
            / (mask.sum() + CLASS_SUCCESS_PRIOR_ROWS)
        )
    return np.asarray(
        [rates.get(str(genome[0]), global_rate) for genome in genomes], dtype=float
    )


def guide_branch_objectives(
    objectives: np.ndarray, frame, genomes, application: str
) -> np.ndarray:
    """Apply completed-candidate class feedback to branch scheduling only.

    Args:
        objectives: Physical candidate objectives with lower primary values preferred.
        frame: Completed screening records available before branch scheduling.
        genomes: Candidate genomes represented by the objective rows.
        application: ``turquoise_hydrogen`` or ``fuel_cell_orr``.

    Returns:
        A copied objective matrix whose primary column includes branch feedback.
    """
    guided = np.asarray(objectives, dtype=float).copy()
    if guided.ndim != 2 or len(guided) != len(genomes) or guided.shape[1] == 0:
        raise ValueError("branch objectives must have shape (N, M) with M >= 1")
    guided[:, 0] -= CLASS_SUCCESS_WEIGHT * class_success_probability(
        frame, genomes, application
    )
    return guided
