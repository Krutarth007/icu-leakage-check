"""Pipeline forensics: preprocessing, feature selection, resampling and evaluation reuse.

Several of these practices leave a trace that can be verified when the right
artefact is supplied:

* fitted scikit-learn transformers and selectors store statistics that can be
  recomputed on the training rows and on all rows (``preprocessing_fit``);
* a feature-selection specification can be replayed on the training rows and
  on all rows (``feature_selection``);
* a tuning log with validation and test scores shows which one the chosen
  configuration maximised (``model_selection``);
* scores and a threshold show whether the threshold is the test-set optimum
  (``threshold_selection``).

Only when none of these artefacts exists does a practice rest on the
analyst's declaration (``declarations``), which the audit records but cannot
verify.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..findings import Basis, Finding, Severity, Status
from ..metrics import auroc, youden_threshold
from ..splits import TEST, TRAIN, VALID
from .base import Check, fraction, need, register

_FAMILY = "Pipeline and evaluation"


# ------------------------------------------------------------ preprocessing
def _to_frame(X, columns=None) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X.reset_index(drop=True)
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = np.asarray(X)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    cols = list(columns) if columns is not None and len(columns) == X.shape[1] else [f"x{i}" for i in range(X.shape[1])]
    return pd.DataFrame(X, columns=cols)


def _select(X: pd.DataFrame, cols) -> pd.DataFrame:
    if callable(cols):
        cols = cols(X)
    if isinstance(cols, str):
        return X[[cols]]
    if isinstance(cols, slice):
        return X.iloc[:, cols]
    cols = list(cols)
    if len(cols) and isinstance(cols[0], (bool, np.bool_)):
        return X.loc[:, np.asarray(cols, dtype=bool)]
    if len(cols) and isinstance(cols[0], (int, np.integer)):
        return X.iloc[:, cols]
    return X[cols]


def _walk(est, X: pd.DataFrame, path: str) -> Iterator[Tuple[str, Any, pd.DataFrame]]:
    try:
        from sklearn.compose import ColumnTransformer
        from sklearn.pipeline import FeatureUnion, Pipeline
    except ImportError:  # pragma: no cover
        yield path, est, X
        return
    if isinstance(est, Pipeline):
        cur = X
        for name, step in est.steps:
            if step is None or step == "passthrough":
                continue
            yield from _walk(step, cur, f"{path}/{name}" if path else name)
            if not hasattr(step, "transform"):
                break
            try:
                inp = cur if hasattr(step, "feature_names_in_") else cur.to_numpy()
                out = step.transform(inp)
                names = step.get_feature_names_out() if hasattr(step, "get_feature_names_out") else None
            except Exception:
                break
            cur = _to_frame(out, names)
        return
    if isinstance(est, ColumnTransformer):
        for name, trans, cols in est.transformers_:
            if trans in ("drop", "passthrough") or trans is None:
                continue
            try:
                sub = _select(X, cols)
            except Exception:
                continue
            yield from _walk(trans, sub, f"{path}/{name}" if path else name)
        return
    if isinstance(est, FeatureUnion):
        for name, trans in est.transformer_list:
            if trans in ("drop", None):
                continue
            yield from _walk(trans, X, f"{path}/{name}" if path else name)
        return
    yield path or type(est).__name__, est, X


def _numeric(X: pd.DataFrame) -> np.ndarray:
    return X.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)


_SELECTORS = ("SelectKBest", "SelectPercentile", "SelectFpr", "SelectFdr", "SelectFwe", "GenericUnivariateSelect")


def _stat_functions(est, y: Optional[np.ndarray]) -> List[Tuple[str, np.ndarray, Callable[[np.ndarray, np.ndarray], np.ndarray]]]:
    """(attribute, fitted values, function of (rows X, rows y)) for each recomputable statistic."""
    name = type(est).__name__
    out = []
    with np.errstate(all="ignore"):
        if name == "StandardScaler":
            if getattr(est, "with_mean", True) and getattr(est, "mean_", None) is not None:
                out.append(("mean_", np.asarray(est.mean_, float), lambda a, yy: np.nanmean(a, axis=0)))
            if getattr(est, "with_std", True) and getattr(est, "var_", None) is not None:
                out.append(("var_", np.asarray(est.var_, float), lambda a, yy: np.nanvar(a, axis=0)))
        elif name == "MinMaxScaler":
            out.append(("data_min_", np.asarray(est.data_min_, float), lambda a, yy: np.nanmin(a, axis=0)))
            out.append(("data_max_", np.asarray(est.data_max_, float), lambda a, yy: np.nanmax(a, axis=0)))
        elif name == "MaxAbsScaler":
            out.append(("max_abs_", np.asarray(est.max_abs_, float), lambda a, yy: np.nanmax(np.abs(a), axis=0)))
        elif name == "RobustScaler":
            if getattr(est, "with_centering", True) and getattr(est, "center_", None) is not None:
                out.append(("center_", np.asarray(est.center_, float), lambda a, yy: np.nanmedian(a, axis=0)))
        elif name == "SimpleImputer":
            strat = getattr(est, "strategy", "mean")
            stats = getattr(est, "statistics_", None)
            if stats is not None:
                try:
                    stats = np.asarray(stats, float)
                except (TypeError, ValueError):
                    stats = None
            if stats is not None and strat == "mean":
                out.append(("statistics_", stats, lambda a, yy: np.nanmean(a, axis=0)))
            elif stats is not None and strat == "median":
                out.append(("statistics_", stats, lambda a, yy: np.nanmedian(a, axis=0)))
        elif name == "VarianceThreshold" and getattr(est, "variances_", None) is not None:
            out.append(("variances_", np.asarray(est.variances_, float), lambda a, yy: np.nanvar(a, axis=0)))
        elif name in _SELECTORS and y is not None and getattr(est, "scores_", None) is not None:
            func = getattr(est, "score_func", None)
            fname = getattr(func, "__name__", "")
            if func is not None and "mutual_info" not in fname:
                def _score(a, yy, _f=func):
                    ok = ~np.isnan(a).any(axis=1) & ~np.isnan(yy)
                    res = _f(a[ok], yy[ok])
                    return np.asarray(res[0] if isinstance(res, tuple) else res, float)
                out.append(("scores_", np.asarray(est.scores_, float), _score))
    return out


def _compare(fitted, candidates: Dict[str, np.ndarray], rtol=1e-5, atol=1e-8):
    """Which candidate statistic the fitted values match, on distinguishable entries."""
    keys = list(candidates)
    base = candidates[keys[0]]
    if fitted.shape != base.shape:
        return None, 0
    distinguish = np.zeros_like(base, dtype=bool)
    for k in keys[1:]:
        distinguish |= ~np.isclose(base, candidates[k], rtol=rtol, atol=atol, equal_nan=True)
    if not distinguish.any():
        return None, 0
    matches = []
    for k in keys:
        if np.allclose(fitted[distinguish], candidates[k][distinguish], rtol=rtol, atol=atol, equal_nan=True):
            matches.append(k)
    return (matches[0] if matches else "unknown"), int(distinguish.sum())


def _row_masks(ctx):
    split = ctx.split.reset_index(drop=True)
    masks = {"training rows": (split == TRAIN).to_numpy()}
    if VALID in ctx.split_names():
        masks["training and validation rows"] = split.isin([TRAIN, VALID]).to_numpy()
    masks["all rows"] = split.notna().to_numpy()
    return masks


@register
class PreprocessingFitCheck(Check):
    check_id = "preprocessing_fit"
    leakage_type = "PREPROCESSING_FIT"
    title = "Learned preprocessing fitted on evaluation data"
    description = (
        "Recomputes the statistics stored in fitted scalers, imputers, variance filters and univariate "
        "feature selectors on the training rows and on all rows, and reports which one the fitted object "
        "matches."
    )
    family = _FAMILY
    covers = ("PREPROCESSING_FIT",)
    basis = Basis.PROVENANCE
    inputs = ("preprocessor (a fitted scikit-learn transformer or Pipeline)", "split with a training part")

    def missing_inputs(self, ctx):
        out: List[str] = []
        need(ctx.preprocessor is not None, "preprocessor (a fitted scikit-learn transformer or Pipeline)", out)
        need(ctx.has_split and TRAIN in ctx.split_names(), "split with a training part", out)
        need(len(ctx.evaluation_splits()) > 0, "an evaluation split", out)
        return out

    def run(self, ctx):
        pre = ctx.preprocessor
        cols = ctx.preprocessor_columns
        if cols is None and hasattr(pre, "feature_names_in_"):
            cols = [c for c in pre.feature_names_in_]
        if cols is None:
            cols = ctx.feature_columns
        X = ctx.data[list(cols)].reset_index(drop=True)
        y = ctx.label_values().to_numpy(dtype=float) if ctx.label else None
        masks = _row_masks(ctx)
        rtol, atol = float(self.opt(ctx, "rtol")), float(self.opt(ctx, "atol"))
        results = []
        for path, est, Xin in _walk(pre, X, ""):
            funcs = _stat_functions(est, y)
            if not funcs:
                continue
            A = _numeric(Xin)
            for attr, fitted, fn in funcs:
                try:
                    cands = {k: fn(A[m], y[m] if y is not None else None) for k, m in masks.items()}
                except Exception:
                    continue
                match, n_dist = _compare(fitted, cands, rtol=rtol, atol=atol)
                results.append({
                    "step": path, "transformer": type(est).__name__, "attribute": attr,
                    "matches": match if match else "indistinguishable", "distinguishable_columns": n_dist,
                })
        if not results:
            return [self.skipped(["no supported fitted transformer found (StandardScaler, MinMaxScaler, MaxAbsScaler, "
                                  "RobustScaler, SimpleImputer, VarianceThreshold, univariate selectors)"])]
        bad = [r for r in results if r["matches"] == "all rows"]
        unknown = [r for r in results if r["matches"] == "unknown"]
        ev = {"steps": results, "affected_kind": "step"}
        findings: List[Finding] = []
        if bad:
            findings.append(self.finding(
                Status.FAIL, Severity.CRITICAL,
                f"{len(bad)} learned statistic(s) match all rows, including evaluation rows, rather than the training rows: "
                + ", ".join(f"{r['step']}.{r['attribute']}" for r in bad[:6]),
                evidence=ev, affected=[f"{r['step']}.{r['attribute']}" for r in bad],
            ))
        if unknown:
            findings.append(self.finding(
                Status.WARN, Severity.LOW,
                f"{len(unknown)} learned statistic(s) match neither the training rows nor all rows; "
                "they may have been fitted on other data or a resampled training set.",
                evidence=ev, affected=[f"{r['step']}.{r['attribute']}" for r in unknown],
                recommendation="Confirm which rows each transformer was fitted on.",
            ))
        if not findings:
            distinguishable = sum(1 for r in results if r["matches"] != "indistinguishable")
            msg = "Every checked statistic matches the training rows"
            if distinguishable < len(results):
                msg += f" ({len(results) - distinguishable} of {len(results)} could not be distinguished from all-row statistics)"
            ev["partially_verified"] = distinguishable == 0
            findings.append(self.passed(msg + ".", ev))
        return findings


# --------------------------------------------------------- feature selection
def _univariate_scores(X: pd.DataFrame, y: np.ndarray, statistic) -> pd.Series:
    out = {}
    for c in X.columns:
        x = pd.to_numeric(X[c], errors="coerce").to_numpy(float)
        ok = ~np.isnan(x) & ~np.isnan(y)
        if ok.sum() < 3 or len(np.unique(y[ok])) < 2:
            out[c] = np.nan
            continue
        if callable(statistic):
            out[c] = float(statistic(x[ok], y[ok]))
        elif statistic == "auroc":
            a = auroc(y[ok], x[ok])
            out[c] = max(a, 1 - a) if not np.isnan(a) else np.nan
        elif statistic == "abs_corr":
            with np.errstate(all="ignore"):
                out[c] = abs(float(np.corrcoef(x[ok], y[ok])[0, 1]))
        else:
            raise ValueError("statistic must be 'auroc', 'abs_corr' or a callable(x, y) -> score")
    return pd.Series(out)


def _top_k(scores: pd.Series, k: int) -> set:
    s = scores.dropna().sort_values(ascending=False, kind="mergesort")
    return set(s.index[:k])


@register
class FeatureSelectionCheck(Check):
    check_id = "feature_selection"
    leakage_type = "PREPROCESSING_FIT"
    title = "Feature selection fitted on evaluation data"
    description = (
        "Replays a univariate feature selection (the top k features by a statistic) on the training rows "
        "and on all rows, and reports which one reproduces the features the model uses."
    )
    family = _FAMILY
    covers = ("PREPROCESSING_FIT",)
    basis = Basis.PROVENANCE
    inputs = ("feature_selection {'selected': [...], 'statistic': 'auroc', 'candidates': [...]}", "binary label", "split")

    def missing_inputs(self, ctx):
        out: List[str] = []
        need(bool(ctx.feature_selection) and bool(ctx.feature_selection.get("selected")), "feature_selection with 'selected'", out)
        need(ctx.is_binary_label(), "binary 0/1 label", out)
        need(ctx.has_split and TRAIN in ctx.split_names(), "split with a training part", out)
        return out

    def run(self, ctx):
        spec = ctx.feature_selection
        selected = [str(f) for f in spec["selected"]]
        candidates = [str(c) for c in spec.get("candidates", ctx.feature_columns)]
        missing = [c for c in candidates if c not in ctx.data.columns]
        if missing:
            return [self.skipped([f"candidate features not in data: {missing[:5]}"])]
        k = int(spec.get("k", len(selected)))
        statistic = spec.get("statistic", "auroc")
        y = ctx.label_values().to_numpy(dtype=float)
        X = ctx.data[candidates].reset_index(drop=True)
        masks = _row_masks(ctx)
        sets = {name: _top_k(_univariate_scores(X.loc[m], y[m], statistic), k) for name, m in masks.items()}
        sel = set(selected)
        overlap = {name: len(sel & s) for name, s in sets.items()}
        exact = [name for name, s in sets.items() if s == sel]
        distinct = len({frozenset(s) for s in sets.values()}) > 1
        ev = {"k": k, "statistic": statistic if isinstance(statistic, str) else getattr(statistic, "__name__", "custom"),
              "overlap_with_selected": overlap, "candidates": len(candidates), "affected_kind": "feature"}
        gain = int(self.opt(ctx, "min_overlap_gain"))
        if not distinct:
            ev["partially_verified"] = True
            return [self.passed(
                f"The top {k} features are the same whether selected on the training rows or on all rows, so selection "
                "on all rows cannot be distinguished here (and could not change performance).", ev)]
        leaked = [n for n in exact if n != "training rows"]
        if exact and "training rows" in exact:
            return [self.passed("The selected features are the ones chosen on the training rows.", ev)]
        if leaked:
            extra = sorted(sel - sets["training rows"])
            return [self.finding(
                Status.FAIL, Severity.HIGH,
                f"The selected features match a selection on {leaked[0]}, not on the training rows; "
                f"{len(extra)} feature(s) would not have been chosen from training data alone.",
                evidence=dict(ev, features_not_chosen_on_training=extra[:30]), affected=extra,
                title="Feature selection used evaluation rows",
            )]
        best = max(overlap, key=overlap.get)
        if best != "training rows" and overlap[best] - overlap["training rows"] >= gain:
            return [self.finding(
                Status.WARN, Severity.MEDIUM,
                f"The selected features overlap more with a selection on {best} ({overlap[best]} of {k}) than on the "
                f"training rows ({overlap['training rows']} of {k}).",
                evidence=ev, recommendation="Confirm the rows and statistic used for feature selection.",
            )]
        return [self.passed("The selected features are closest to a selection on the training rows.", dict(ev, partially_verified=True))]


# ----------------------------------------------------------- model selection
@register
class ModelSelectionCheck(Check):
    check_id = "model_selection"
    leakage_type = "EVALUATION_REUSE"
    title = "Hyperparameters or final model chosen on the test split"
    description = (
        "Reads a tuning log (one row per candidate configuration with its validation and test scores and a "
        "flag for the chosen one) and reports whether the chosen configuration is the best on the test split "
        "rather than on validation."
    )
    family = _FAMILY
    covers = ("EVALUATION_REUSE",)
    basis = Basis.PROVENANCE
    inputs = ("tuning_log with columns valid_score, test_score, selected",)

    def missing_inputs(self, ctx):
        out: List[str] = []
        need(ctx.tuning_log is not None, "tuning_log", out)
        return out

    def run(self, ctx):
        log = ctx.tuning_log.copy()
        vcol = self.opt(ctx, "valid_column", "valid_score")
        tcol = self.opt(ctx, "test_column", "test_score")
        scol = self.opt(ctx, "selected_column", "selected")
        higher = bool(self.opt(ctx, "higher_is_better", True))
        tol = float(self.opt(ctx, "tolerance"))
        for c in (tcol, scol):
            if c not in log.columns:
                return [self.skipped([f"tuning_log column '{c}'"])]
        chosen = log.index[log[scol].astype(bool)]
        if len(chosen) != 1:
            return [self.skipped([f"exactly one selected row in tuning_log (found {len(chosen)})"])]
        sign = 1.0 if higher else -1.0
        t = sign * pd.to_numeric(log[tcol], errors="coerce")
        best_test = set(log.index[(t >= t.max() - tol)])
        ev = {"candidates": int(len(log)), "chosen": str(chosen[0]), "chosen_test_score": float(log.loc[chosen[0], tcol])}
        if vcol in log.columns and pd.to_numeric(log[vcol], errors="coerce").notna().any():
            v = sign * pd.to_numeric(log[vcol], errors="coerce")
            best_valid = set(log.index[(v >= v.max() - tol)])
            ev.update({"best_on_validation": [str(i) for i in best_valid], "best_on_test": [str(i) for i in best_test]})
            if chosen[0] in best_valid:
                return [self.passed("The chosen configuration is the best on the validation scores.", ev)]
            if chosen[0] in best_test:
                return [self.finding(
                    Status.FAIL, Severity.HIGH,
                    "The chosen configuration is the best on the test split but not on validation, so the test split "
                    "was used for model selection.",
                    evidence=ev,
                )]
            return [self.finding(
                Status.WARN, Severity.LOW,
                "The chosen configuration is the best on neither the validation nor the test scores.",
                evidence=ev, recommendation="Record the selection rule and the scores it used.",
            )]
        if chosen[0] in best_test and len(log) > 1:
            return [self.finding(
                Status.WARN, Severity.MEDIUM,
                "The chosen configuration is the best on the test split and no validation scores were logged.",
                evidence=ev, recommendation="Log validation or cross-validation scores and select on them.",
            )]
        return [self.passed("The chosen configuration is not the test-set optimum.", ev)]


# ----------------------------------------------------------------- resampling
def _is_integer_valued(values: np.ndarray) -> np.ndarray:
    return np.isclose(values, np.round(values), atol=1e-9)


def _segment_membership(Q: np.ndarray, pool: np.ndarray, k: int = 15, rtol: float = 1e-6, min_dims: int = 2) -> np.ndarray:
    """1.0 for query rows lying exactly on a segment between two pool rows, else 0.0.

    Interpolating oversamplers create ``x = a + lam * (b - a)`` with ``0 < lam < 1``
    for neighbouring minority rows ``a`` and ``b``; real measurements essentially
    never satisfy this in two or more continuous dimensions.
    """
    from sklearn.neighbors import NearestNeighbors

    kk = min(k + 1, len(pool))
    nn = NearestNeighbors(n_neighbors=kk).fit(pool)
    dist, ind = nn.kneighbors(Q)
    out = np.zeros(len(Q), dtype=float)
    for qi in range(len(Q)):
        x = Q[qi]
        neigh = pool[ind[qi][dist[qi] > 1e-12]]
        if len(neigh) < 2:
            continue
        found = False
        for a in neigh:
            B = neigh - a
            dx = x - a
            nz = np.abs(B) > 1e-12
            with np.errstate(divide="ignore", invalid="ignore"):
                lam = np.where(nz, dx[None, :] / B, np.nan)
            zero_ok = np.all(np.where(~nz, np.abs(dx)[None, :] <= 1e-9, True), axis=1)
            n_valid = nz.sum(axis=1)
            lam_min = np.nanmin(np.where(nz, lam, np.inf), axis=1)
            lam_max = np.nanmax(np.where(nz, lam, -np.inf), axis=1)
            consistent = (lam_max - lam_min) <= rtol * (1 + np.abs(lam_max))
            ok = zero_ok & (n_valid >= min_dims) & consistent & (lam_min > 0) & (lam_max < 1)
            if ok.any():
                found = True
                break
        out[qi] = 1.0 if found else 0.0
    return out


@register
class SyntheticSampleCheck(Check):
    check_id = "synthetic_samples"
    leakage_type = "SYNTHETIC_IN_EVALUATION"
    title = "Synthetic minority records in evaluation data"
    description = (
        "Interpolating oversamplers such as SMOTE create minority-class rows with fractional values in "
        "columns that are otherwise whole numbers (flags, counts, scores), or rows lying exactly between two "
        "minority neighbours. Finding such rows in an evaluation split shows the oversampling happened "
        "before the split."
    )
    family = _FAMILY
    covers = ("SYNTHETIC_IN_EVALUATION",)
    basis = Basis.DATA
    inputs = ("binary label", "split", "numeric feature columns")

    def missing_inputs(self, ctx):
        out: List[str] = []
        need(ctx.label is not None and ctx.is_binary_label(), "binary 0/1 label", out)
        need(ctx.has_split, "split", out)
        need(len(ctx.feature_columns) > 0, "feature columns", out)
        return out

    def run(self, ctx):
        min_rows = int(self.opt(ctx, "min_rows_per_column"))
        purity = float(self.opt(ctx, "integer_purity"))
        min_fraction = float(self.opt(ctx, "min_fraction"))
        max_queries = int(self.opt(ctx, "max_queries"))
        seed = int(self.opt(ctx, "random_state"))
        # Rule set 2.1 settings of the segment test; absent in 2.0, which reproduces the 2.0 behaviour.
        seg_contrast = bool(self.opt(ctx, "segment_class_contrast", False))
        seg_max_tie = self.opt(ctx, "segment_max_tie_fraction", None)
        y = ctx.label_values()
        num_cols = [c for c in ctx.feature_columns if pd.api.types.is_numeric_dtype(ctx.data[c]) and not pd.api.types.is_bool_dtype(ctx.data[c])]
        if not num_cols:
            return [self.skipped(["numeric feature columns"])]
        X = ctx.data[num_cols].to_numpy(dtype=float)
        splits = ctx.split.to_numpy()
        counts = y.value_counts()
        # Oversampling can leave the classes exactly balanced, so the resampled class
        # cannot be told from the counts. Each class is tested against the other as
        # the reference; the smaller class (the positive class on a tie) is reported
        # when neither shows the signature.
        order = sorted(counts.index, key=lambda c: (counts[c], -float(c)))
        results = {}
        for cls in order:
            cls_rows = (y == cls).to_numpy()
            ref_rows = ~cls_rows & y.notna().to_numpy()
            discrete, continuous = [], []
            for j in range(len(num_cols)):
                v = X[ref_rows, j]
                v = v[~np.isnan(v)]
                if len(v) < min_rows:
                    continue
                if _is_integer_valued(v).mean() >= purity:
                    discrete.append(j)
                elif len(np.unique(v)) > 10 and not np.isnan(X[cls_rows, j]).any():
                    continuous.append(j)
            tied = []
            if seg_max_tie is not None and len(continuous) > 1:
                # Summaries of one variable (last and max, say) are equal in many rows and put those rows on one
                # line; count such a group of columns once.
                kept = []
                for j in continuous:
                    xj = X[cls_rows, j]
                    if any(float(np.mean(xj == X[cls_rows, k])) > float(seg_max_tie) for k in kept):
                        tied.append(j)
                    else:
                        kept.append(j)
                continuous = kept
            if not discrete and len(continuous) < 2:
                continue
            frac_any = np.zeros(len(X), dtype=bool)
            if discrete:
                D = X[:, discrete]
                frac_any = np.any(~np.isnan(D) & ~_is_integer_valued(np.nan_to_num(D)), axis=1)
            seg_member = None
            seg_member_ref = None
            if len(continuous) >= 2:
                C = X[:, continuous]
                sd = np.nanstd(C, axis=0)
                sd[sd == 0] = 1.0
                C = (C - np.nanmean(C, axis=0)) / sd
                dims = min(3, C.shape[1])
                rng = np.random.default_rng(seed)
                complete = ~np.isnan(C).any(axis=1)
                pools = [np.where(cls_rows & complete)[0]]
                if seg_contrast:
                    # Same columns for both classes, and pools of equal size: chance alignment of rounded values
                    # grows with the density of points, so the larger class is subsampled to the smaller one.
                    pools.append(np.where(ref_rows & complete)[0])
                    m_pool = min(len(pools[0]), len(pools[1]))
                    pools = [np.sort(rng.choice(pi, m_pool, replace=False)) if len(pi) > m_pool else pi for pi in pools]
                members = []
                for pool_idx in pools:
                    sm = np.zeros(len(X), dtype=float) * np.nan
                    if len(pool_idx) >= 3:
                        for s in ctx.split_names():
                            q = pool_idx[splits[pool_idx] == s]
                            if len(q) > max_queries:
                                q = rng.choice(q, max_queries, replace=False)
                            if len(q):
                                sm[q] = _segment_membership(C[q], C[pool_idx], min_dims=dims)
                    members.append(sm)
                seg_member = members[0]
                seg_member_ref = members[1] if seg_contrast else None
            per_split, flagged_eval, flagged_train = {}, [], False
            for s in ctx.split_names():
                m = splits == s
                mi = m & cls_rows
                ma = m & ref_rows
                f_cls = float(frac_any[mi].mean()) if mi.any() else 0.0
                f_ref = float(frac_any[ma].mean()) if ma.any() else 0.0
                seg = seg_ref = None
                if seg_member is not None and mi.any():
                    vals = seg_member[mi]
                    vals = vals[~np.isnan(vals)]
                    seg = float(vals.mean()) if len(vals) else None
                if seg_member_ref is not None and ma.any():
                    vals = seg_member_ref[ma]
                    vals = vals[~np.isnan(vals)]
                    seg_ref = float(vals.mean()) if len(vals) else None
                per_split[s] = {
                    "tested_class_rows": int(mi.sum()),
                    "tested_class_fractional_in_integer_columns": round(f_cls, 4),
                    "reference_class_fractional_in_integer_columns": round(f_ref, 4),
                    "tested_class_on_segment_between_neighbours": None if seg is None else round(seg, 4),
                    "reference_class_on_segment_between_neighbours": None if seg_ref is None else round(seg_ref, 4),
                    "prevalence": round(float(y[m].mean()), 4) if m.any() else None,
                }
                sig_int = f_cls >= min_fraction and f_cls > 5 * f_ref + 0.01
                sig_seg = seg is not None and seg >= min_fraction
                if sig_seg and seg_contrast and seg_ref is not None:
                    # Oversampling adds rows to one class only, so the signal must be specific to that class.
                    sig_seg = seg > 5 * seg_ref + 0.01
                if sig_int or sig_seg:
                    if s == TRAIN:
                        flagged_train = True
                    else:
                        flagged_eval.append(s)
            results[cls] = {
                "flagged_eval": flagged_eval, "flagged_train": flagged_train,
                "evidence": {
                    "tested_class": float(cls),
                    "integer_valued_columns_used": [num_cols[j] for j in discrete][:30],
                    "continuous_columns_used": [num_cols[j] for j in continuous][:30],
                    "continuous_columns_counted_once_as_tied": [num_cols[j] for j in tied][:30],
                    "segment_test_run": seg_member is not None,
                    "by_split": per_split,
                    "affected_kind": "split",
                },
            }
        if not results:
            return [self.skipped(["integer-valued columns or at least two complete continuous columns to test against"])]

        hit = [c for c in order if c in results and results[c]["flagged_eval"]]
        cls = hit[0] if hit else next(c for c in order if c in results)
        res = results[cls]
        ev = dict(res["evidence"])
        others = [c for c in results if c != cls]
        if others:
            ev["other_class"] = results[others[0]]["evidence"]
        flagged_eval = res["flagged_eval"]
        flagged_train = any(r["flagged_train"] for r in results.values())

        findings: List[Finding] = []
        if flagged_eval:
            findings.append(self.finding(
                Status.FAIL, Severity.CRITICAL,
                f"Evaluation split(s) {', '.join(flagged_eval)} contain rows of class {cls:g} that are interpolations of "
                "other rows of that class (fractional values in integer columns or exact collinearity with two "
                "neighbours), the signature of synthetic oversampling before the split.",
                evidence=ev, affected=flagged_eval,
            ))
        balanced = [s for s in ctx.evaluation_splits()
                    if ev["by_split"].get(s, {}).get("prevalence") is not None
                    and abs(ev["by_split"][s]["prevalence"] - 0.5) <= 0.03
                    and int((ctx.split == s).sum()) >= 200]
        if balanced and not ctx.options.get("balanced_by_design", False) and not flagged_eval:
            findings.append(self.finding(
                Status.WARN, Severity.MEDIUM,
                f"Evaluation split(s) {', '.join(balanced)} are almost exactly balanced, which is unusual for clinical outcomes "
                "and often follows resampling before splitting.",
                evidence=ev, affected=balanced,
                recommendation="Evaluate on data with the natural outcome prevalence; resample only inside the training split.",
            ))
        if not findings:
            msg = "No synthetic-record signature in evaluation data."
            if flagged_train:
                msg += " Oversampling is confined to the training split, which is acceptable."
            findings.append(self.passed(msg, ev))
        return findings


# ------------------------------------------------------------ evaluation reuse
def _f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    order = np.argsort(-p, kind="mergesort")
    ps, ys = p[order], y[order]
    tps = np.cumsum(ys)
    fps = np.cumsum(1 - ys)
    last = np.r_[np.where(np.diff(ps))[0], len(ps) - 1]
    tp, fp = tps[last], fps[last]
    fn = ys.sum() - tp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return float(ps[last][int(np.argmax(f1))])


@register
class ThresholdSelectionCheck(Check):
    check_id = "threshold_selection"
    leakage_type = "EVALUATION_REUSE"
    title = "Decision threshold tuned on evaluation data"
    description = (
        "Computes the Youden- and F1-optimal thresholds on the test split and on the validation (or training) "
        "split and reports a reported threshold that equals a test-set optimum but not the reference one."
    )
    family = _FAMILY
    covers = ("EVALUATION_REUSE",)
    basis = Basis.PROVENANCE
    inputs = ("scores", "threshold", "binary label", "test and validation or training splits")

    def missing_inputs(self, ctx):
        out: List[str] = []
        need(ctx.scores is not None, "scores", out)
        need(ctx.threshold is not None, "threshold", out)
        need(ctx.is_binary_label(), "binary 0/1 label", out)
        need(ctx.has_split and TEST in ctx.split_names(), "a test split", out)
        need(ctx.has_split and (TRAIN in ctx.split_names() or VALID in ctx.split_names()), "a training or validation split", out)
        return out

    def run(self, ctx):
        y = ctx.label_values().to_numpy(dtype=float)
        p = ctx.scores
        split = ctx.split.to_numpy()
        ref_name = VALID if VALID in ctx.split_names() else TRAIN
        tol = float(self.opt(ctx, "tolerance"))

        def pick(mask):
            ok = mask & ~np.isnan(y) & ~np.isnan(p)
            return {"youden": youden_threshold(y[ok], p[ok]), "f1": _f1_threshold(y[ok], p[ok])}

        on_test = pick(split == TEST)
        on_ref = pick(split == ref_name)
        t = float(ctx.threshold)
        hits = [k for k, v in on_test.items() if abs(v - t) <= tol and abs(on_ref[k] - t) > tol]
        ev = {"threshold": t, "optimal_on_test": on_test, f"optimal_on_{ref_name}": on_ref}
        if hits:
            return [self.finding(
                Status.WARN, Severity.MEDIUM,
                f"The reported threshold equals the {', '.join(hits)}-optimal threshold on the test split but not on '{ref_name}'.",
                evidence=ev,
            )]
        return [self.passed("The threshold does not coincide with an optimum computed on the test split.", ev)]


# ------------------------------------------------------------- declarations
DECLARATION_ITEMS = {
    "preprocessing_fitted_on_training_only": ("PREPROCESSING_FIT", "Learned preprocessing was fitted on training data only"),
    "feature_selection_on_training_only": ("PREPROCESSING_FIT", "Feature selection used training data only"),
    "resampling_inside_training_only": ("SYNTHETIC_IN_EVALUATION", "Oversampling or undersampling was applied inside the training data only"),
    "hyperparameters_tuned_without_test": ("EVALUATION_REUSE", "Hyperparameters were tuned without the test split"),
    "threshold_chosen_without_test": ("EVALUATION_REUSE", "The decision threshold was chosen without the test split"),
    "test_set_used_once": ("EVALUATION_REUSE", "The test split was used once, for the final evaluation"),
    "features_available_at_prediction_time": ("FUTURE_EVENT", "Every feature uses only information available at the prediction time"),
    "cohort_defined_at_prediction_time": ("COHORT_FUTURE_INFORMATION", "Inclusion and exclusion used only information available at the prediction time"),
    "outcome_window_after_prediction_time": ("POST_OUTCOME_INSTANCE", "The outcome window starts after the prediction time"),
    "label_ascertainment_complete": ("LABEL_ASCERTAINMENT", "Instances without outcome ascertainment were not labelled negative"),
    "external_data_disjoint": ("DATASET_OVERLAP", "External validation data share no patients, admissions or collection period with the development data"),
}


@register
class DeclarationsCheck(Check):
    check_id = "declarations"
    leakage_type = "EVALUATION_REUSE"
    title = "Declared pipeline practices"
    description = (
        "Records practices that cannot be verified from the inputs supplied, as declared by the analyst. "
        "Declarations are reported separately from findings verified from data or provenance."
    )
    family = _FAMILY
    covers = tuple(sorted({v[0] for v in DECLARATION_ITEMS.values()}))
    basis = Basis.DECLARATION
    inputs = ("declarations {item: True/False}",)

    def run(self, ctx):
        d = ctx.declarations
        if not d:
            return [self.finding(
                Status.SKIPPED, Severity.INFO,
                "No declarations supplied. Items that cannot be verified from data: " + ", ".join(DECLARATION_ITEMS),
                evidence={"items": {k: v[1] for k, v in DECLARATION_ITEMS.items()}, "missing_inputs": ["declarations"]},
            )]
        findings = []
        for key, value in d.items():
            lt, text = DECLARATION_ITEMS.get(key, ("EVALUATION_REUSE", key))
            if value is True:
                findings.append(self.passed(f"Declared (not verified): {text}.", {"item": key}, leakage_type=lt))
            elif value is False:
                findings.append(self.finding(
                    Status.WARN, Severity.HIGH, f"Declared NOT followed: {text}.",
                    evidence={"item": key, "affected_kind": "declaration"}, affected=[key], leakage_type=lt,
                ))
            else:
                findings.append(self.finding(
                    Status.WARN, Severity.LOW, f"Declaration '{key}' is {value!r}; expected True or False.",
                    evidence={"item": key, "affected_kind": "declaration"}, affected=[key], leakage_type=lt,
                    recommendation="Record each item as True or False.",
                ))
        missing = [k for k in DECLARATION_ITEMS if k not in d]
        if missing:
            findings.append(self.finding(
                Status.SKIPPED, Severity.INFO, "Not declared: " + ", ".join(missing),
                evidence={"items": missing},
            ))
        return findings
