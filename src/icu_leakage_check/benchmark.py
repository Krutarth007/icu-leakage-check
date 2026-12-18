"""A synthetic leakage injection suite for evaluating auditors.

The suite generates an ICU-like cohort from a seed, builds a fully specified
clean pipeline (patient-level split, availability-filtered features,
training-only preprocessing, feature selection and tuning on training and
validation data, threshold from validation, a cohort flow and declarations)
and then derives one leaky variant per mechanism, each changing a single
step. Every case is audited and scored with
:func:`icu_leakage_check.mechanisms.detection`.

Because the generator, its parameters and the seeds are independent of the
cases used to develop the rule set, running the suite on new seeds after the
rule set is frozen gives an estimate of detection on cases the rules were not
tuned on. It remains a synthetic benchmark: it measures whether the auditor
recognises each mechanism as specified here, not its accuracy on arbitrary
real pipelines.

Everything is simulated; no credentialed data is used.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from .schemas.base import FIRST_DAY, STATIC, TIMED, UNTIMED, DatasetSchema, spec

INDEX_MIN = 1440.0
EARLY_INDEX_MIN = 360.0

BENCH_SCHEMA = DatasetSchema(
    name="benchmark-icu",
    title="Synthetic ICU database used by the injection suite",
    version="1",
    verification="documented",
    time_kind="minutes",
    date_shift="per_patient",
    time_origin="unit admission (minutes); admit_shifted holds per-patient shifted dates",
    patient_id="patient_id",
    encounter_id=None,
    stay_id="stay_id",
    site_id="site_id",
    calendar_columns=("year",),
    aliases=("benchmark-icu", "benchmark"),
)
BENCH_SCHEMA.add(spec("stays", STATIC, "One row per stay.", id_columns=("patient_id", "stay_id", "site_id"),
                      entity_column="stay_id", hindsight_columns=("unit_los_min", "discharge_location"),
                      outcome_columns=("died_flag",), calendar_columns=("year",)))
BENCH_SCHEMA.add(spec("labs", TIMED, "Laboratory results with a result time.", id_columns=("stay_id",),
                      entity_column="stay_id", event_time="chart_min", available_time="result_min",
                      variable_column="test", value_column="value"))
BENCH_SCHEMA.add(spec("infusions", TIMED, "Infusions with start and end.", id_columns=("stay_id",),
                      entity_column="stay_id", event_time="start_min", end_time="end_min",
                      variable_column="drug", value_column="amount"))
BENCH_SCHEMA.add(spec("billing_dx", UNTIMED, "Billing diagnoses assigned after discharge.", id_columns=("stay_id",),
                      entity_column="stay_id", variable_column="code", code_columns=("code",)))
BENCH_SCHEMA.add(spec("careplan", TIMED, "Care plan entries.", id_columns=("stay_id",), entity_column="stay_id",
                      event_time="entry_min", variable_column="item", proxy_text_columns=("item",)))
BENCH_SCHEMA.add(spec("firstday", FIRST_DAY, "First-day severity summary.", id_columns=("stay_id",),
                      entity_column="stay_id", first_day_columns=("severity_score", "predicted_risk")))

_LABS = {"lactate": (1.6, 0.5, 0.45), "creatinine": (1.1, 0.35, 0.25), "potassium": (4.1, 0.4, 0.05), "wbc": (10.0, 3.0, 0.15)}


def make_cohort(seed: int = 7, n_patients: int = 1500) -> Dict[str, pd.DataFrame]:
    """Simulated stays and source tables (minute offsets from unit admission)."""
    rng = np.random.default_rng(seed)
    stays, labs, inf, dx, cp = [], [], [], [], []
    sid = 100000
    base_day = pd.Timestamp("2150-01-01")
    for p in range(n_patients):
        n_stays = int(rng.choice([1, 1, 1, 1, 2, 2, 3]))
        site = int(rng.integers(1, 31))
        year = int(rng.choice([2014, 2015, 2016]))
        shift = pd.Timedelta(days=int(rng.integers(0, 3650)))
        frailty = rng.normal(0, 0.6)
        for v in range(n_stays):
            sid += 1
            sev = frailty + rng.normal(0, 1)
            age = int(np.clip(rng.normal(64, 15), 18, 90))
            gcs = int(np.clip(round(14 - 1.4 * max(sev, 0) + rng.normal(0, 1.2)), 3, 15))
            vent = int(rng.random() < 1 / (1 + np.exp(-(sev - 0.3))))
            logit = -3.0 + 0.03 * (age - 64) + 0.9 * sev + 0.6 * vent - 0.12 * (gcs - 14)
            died = int(rng.random() < 1 / (1 + np.exp(-logit)))
            los = float(np.clip(rng.gamma(2.2, 1500), 200, 20000))
            death = float(rng.uniform(60, los)) if died else np.nan
            end = death if died else los
            stays.append({
                "patient_id": f"P{p:05d}", "stay_id": sid, "site_id": site, "year": year,
                "admit_shifted": base_day + shift + pd.Timedelta(days=30 * v),
                "age": age, "gcs": gcs, "vent": vent, "died": died, "death_min": death,
                "unit_los_min": round(end), "discharge_location": "death" if died else str(rng.choice(["home", "ward", "facility"])),
                "severity_score": round(30 + 10 * sev + rng.normal(0, 3), 1),
                "predicted_risk": float(np.clip(1 / (1 + np.exp(-(logit + rng.normal(0, 0.5)))), 0.001, 0.999)),
            })
            for name, (mu, sd, eff) in _LABS.items():
                for t in np.sort(rng.uniform(-120, end, int(rng.integers(6, 16)))):
                    drift = 0.6 * died * max(0.0, (t - INDEX_MIN) / max(end - INDEX_MIN, 1)) * 3
                    labs.append({"stay_id": sid, "test": name, "chart_min": float(t),
                                 "result_min": float(t + rng.uniform(30, 240)),
                                 "value": float(max(mu + sd * rng.normal() + eff * sev * sd * 2 + drift * sd, 0.05))})
            if vent or rng.random() < 0.3:
                s0 = float(rng.uniform(0, 2000))
                s1 = float(s0 + rng.uniform(120, 4000))
                inf.append({"stay_id": sid, "drug": "norepinephrine", "start_min": s0, "end_min": s1,
                            "amount": float(rng.uniform(2, 20) * (s1 - s0) / 60.0 * (1 + died))})
            for _ in range(int(rng.integers(1, 4))):
                dx.append({"stay_id": sid, "code": str(rng.choice(["I10", "E119", "N179", "J189"]))})
            if died and rng.random() < 0.5:
                dx.append({"stay_id": sid, "code": "Z515"})
            if died and rng.random() < 0.6:
                cp.append({"stay_id": sid, "item": "comfort care", "entry_min": float(max(death - rng.uniform(30, 600), 1))})
            elif rng.random() < 0.04:
                cp.append({"stay_id": sid, "item": "comfort care", "entry_min": float(rng.uniform(0, end))})
    return {
        "stays": pd.DataFrame(stays), "labs": pd.DataFrame(labs), "infusions": pd.DataFrame(inf),
        "billing_dx": pd.DataFrame(dx), "careplan": pd.DataFrame(cp),
    }


@dataclass
class Case:
    """One audited pipeline: a prediction table and every input the audit can use."""

    mechanism: str
    data: pd.DataFrame
    kwargs: Dict[str, Any] = field(default_factory=dict)

    def audit(self, mode: str = "full", ruleset: Optional[str] = None):
        from .audit import LeakageAudit

        return LeakageAudit(self.data, mode=mode, ruleset=ruleset, **self.kwargs).run()


def _smote(X: np.ndarray, y: np.ndarray, rng, k: int = 5) -> (np.ndarray, np.ndarray):
    from sklearn.neighbors import NearestNeighbors

    mino = X[y == 1]
    n_new = int((y == 0).sum() - (y == 1).sum())
    if n_new <= 0 or len(mino) <= k:
        return X, y
    nn = NearestNeighbors(n_neighbors=k + 1).fit(mino)
    _, ind = nn.kneighbors(mino)
    a = rng.integers(0, len(mino), n_new)
    b = ind[a, rng.integers(1, k + 1, n_new)]
    lam = rng.random((n_new, 1))
    syn = mino[a] + lam * (mino[b] - mino[a])
    return np.vstack([X, syn]), np.r_[y, np.ones(n_new)]


def _logistic(C: float = 1.0, **kw):
    """L2 logistic regression with inverse regularisation strength ``C``.

    scikit-learn 1.10 replaced ``C`` by ``alpha = 1 / C`` (same fit); this uses
    whichever the installed version accepts, so the suite gives the same models
    on old and new versions.
    """
    from sklearn.linear_model import LogisticRegression

    if "alpha" in LogisticRegression().get_params():
        return LogisticRegression(alpha=1.0 / C, **kw)
    return LogisticRegression(C=C, **kw)


def _model(C: float = 1.0):
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                     ("clf", _logistic(C, max_iter=3000))])


def _features(tables, index, **kw):
    from .events import events_from_table
    from .features import build_window_features

    ev = pd.concat([events_from_table(tables["labs"], "labs", BENCH_SCHEMA),
                    events_from_table(tables["infusions"], "infusions", BENCH_SCHEMA)], ignore_index=True)
    window = kw.pop("window", INDEX_MIN)
    return build_window_features(ev, index, window=window, aggregations=("last", "max", "mean", "sum"),
                                 return_provenance=True, **kw)


def clean_case(seed: int = 7, n_patients: int = 1500, k_features: int = 25, n_noise: int = 30) -> Case:
    """The availability-restricted, fully specified clean pipeline."""
    from .cohort import CohortFlow
    from .metrics import auroc, youden_threshold
    from .splits import group_split

    rng = np.random.default_rng(seed + 1)
    t = make_cohort(seed, n_patients)
    st = t["stays"]
    flow = CohortFlow(st, id_column="stay_id", patient_column="patient_id")
    flow.step("Aged 18 years or older", st["age"] >= 18, information="baseline")
    flow.step("In the unit and alive at 24 h", (st["unit_los_min"] >= INDEX_MIN) & ~(st["death_min"] <= INDEX_MIN),
              information="at_prediction")
    c = flow.cohort.reset_index(drop=True)
    c["index_time"] = INDEX_MIN
    c["outcome_time"] = c["death_min"]
    c["eligibility_time"] = INDEX_MIN
    c["status"] = np.where(c["died"] == 1, "event", "no_event_observed")
    idx = c[["stay_id", "index_time"]].rename(columns={"stay_id": "entity_id"})
    feats, prov = _features(t, idx)
    d = c.merge(feats, left_on="stay_id", right_index=True, how="left")
    noise = pd.DataFrame(rng.normal(size=(len(d), n_noise)), columns=[f"marker_{i:02d}" for i in range(n_noise)])
    d = pd.concat([d, noise], axis=1)
    d["split"] = group_split(d, "patient_id", test_size=0.2, valid_size=0.1, stratify="died", random_state=seed).values
    base = ["age", "gcs", "vent"]
    candidates = base + list(feats.columns) + list(noise.columns)
    tr = (d["split"] == "train").to_numpy()
    va = (d["split"] == "valid").to_numpy()
    te = (d["split"] == "test").to_numpy()
    y = d["died"].to_numpy(float)
    uni = {}
    for f in candidates:
        x = d.loc[tr, f].to_numpy(float)
        ok = ~np.isnan(x)
        a = auroc(y[tr][ok], x[ok]) if ok.sum() > 10 else np.nan
        uni[f] = max(a, 1 - a) if not np.isnan(a) else np.nan
    selected = list(pd.Series(uni).dropna().sort_values(ascending=False, kind="mergesort").index[:k_features])
    log, models = [], {}
    grid = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
    for C in grid:
        m = _model(C).fit(d.loc[tr, selected], y[tr])
        p = m.predict_proba(d[selected])[:, 1]
        models[C] = (m, p)
        log.append({"config": f"C={C}", "valid_score": auroc(y[va], p[va]), "test_score": auroc(y[te], p[te])})
    log = pd.DataFrame(log)
    best = int(log["valid_score"].idxmax())
    log["selected"] = False
    log.loc[best, "selected"] = True
    model, scores = models[grid[best]]
    thr = youden_threshold(y[va], scores[va])
    from .events import events_from_table
    from .features import make_feature_builder

    raw = pd.concat([events_from_table(t["labs"], "labs", BENCH_SCHEMA),
                     events_from_table(t["infusions"], "infusions", BENCH_SCHEMA)], ignore_index=True)
    raw = raw[raw["entity_id"].isin(set(d["stay_id"]))]
    kwargs = dict(
        raw_events=raw, feature_builder=make_feature_builder(window=INDEX_MIN, aggregations=("last", "max", "mean", "sum")),
        label="died", split="split", dataset=BENCH_SCHEMA, patient_id="patient_id", stay_id="stay_id",
        site_id="site_id", index_time="index_time", outcome_time="outcome_time", eligibility_time="eligibility_time",
        calendar_time="year", feature_columns=selected, events=prov, preprocessor=model, preprocessor_columns=selected,
        scores=scores, threshold=thr, split_strategy="patient", cohort_flow=flow, tuning_log=log,
        feature_selection={"selected": selected, "candidates": candidates, "statistic": "auroc"},
        ascertainment="status",
        declarations={k: True for k in ("preprocessing_fitted_on_training_only", "feature_selection_on_training_only",
                                         "resampling_inside_training_only", "hyperparameters_tuned_without_test",
                                         "threshold_chosen_without_test", "test_set_used_once")},
        exclude_columns=["admit_shifted", "death_min", "unit_los_min", "discharge_location", "severity_score",
                         "predicted_risk", "died_flag"],
    )
    case = Case("E00", d, kwargs)
    case._tables = t  # type: ignore[attr-defined]
    case._candidates = candidates  # type: ignore[attr-defined]
    case._rng = rng  # type: ignore[attr-defined]
    return case


def _variant(clean: Case, mech: str, data=None, feats=None, **kw) -> Case:
    k = dict(clean.kwargs)
    if feats is not None:
        k["feature_columns"] = feats
        k["preprocessor_columns"] = feats
        k["feature_selection"] = None
        k["preprocessor"] = _model().fit((data if data is not None else clean.data).loc[lambda x: x["split"] == "train", feats],
                                          (data if data is not None else clean.data).loc[lambda x: x["split"] == "train", "died"])
        sc = k["preprocessor"].predict_proba((data if data is not None else clean.data)[feats])[:, 1]
        k["scores"] = sc
        k["tuning_log"] = None
    k.update(kw)
    return Case(mech, data if data is not None else clean.data, k)


def leaky_cases(clean: Case, seed: int = 7) -> List[Case]:
    """One leaky variant per mechanism, each changing a single step of ``clean``."""
    from .cohort import CohortFlow
    from .features import make_feature_builder
    from .metrics import auroc, youden_threshold

    rng = np.random.default_rng(seed + 2)
    t = clean._tables  # type: ignore[attr-defined]
    d0 = clean.data
    sel = list(clean.kwargs["feature_columns"])
    idx = d0[["stay_id", "index_time"]].rename(columns={"stay_id": "entity_id"})
    cases: List[Case] = []

    # E01: row-level split
    d = d0.copy()
    r = rng.random(len(d))
    d["split"] = np.where(r < 0.7, "train", np.where(r < 0.8, "valid", "test"))
    cases.append(_variant(clean, "E01", d, sel, split_strategy="random"))

    # E02, E03, E04: one change each to feature construction
    for mech, kw in (("E02", {"lookahead": INDEX_MIN}), ("E03", {"time_basis": "event"}), ("E04", {"interval_policy": "keep"})):
        f, prov = _features(t, idx, **kw)
        d = d0.drop(columns=[c for c in f.columns if c in d0.columns]).merge(f, left_on="stay_id", right_index=True, how="left")
        cols = [c for c in sel if c in d.columns] + [c for c in f.columns if c not in sel][:4]
        builder = make_feature_builder(window=INDEX_MIN, aggregations=("last", "max", "mean", "sum"), **kw)
        cases.append(_variant(clean, mech, d, cols, events=prov, feature_builder=builder))

    # E05: discharge fields
    d = d0.assign(unit_los_hours=d0["unit_los_min"] / 60.0)
    cases.append(_variant(clean, "E05", d, sel + ["unit_los_hours"],
                          feature_sources={"unit_los_hours": "stays.unit_los_min"}))

    # E06: observed outcome column next to the predictors
    d = d0.assign(died_flag=d0["died"].astype(float))
    k = dict(clean.kwargs)
    k["exclude_columns"] = [c for c in k["exclude_columns"] if c != "died_flag"]
    cases.append(_variant(Case("E00", d0, k), "E06", d, sel + ["died_flag"]))

    # E07: same-admission billing codes
    dx = t["billing_dx"].assign(v=1.0).pivot_table(index="stay_id", columns="code", values="v", aggfunc="max").add_prefix("dx_")
    d = d0.merge(dx, left_on="stay_id", right_index=True, how="left").fillna({c: 0.0 for c in dx.columns})
    cases.append(_variant(clean, "E07", d, sel + list(dx.columns), feature_sources={"dx_*": "billing_dx.code"}))

    # E08: care limitation documented at any time
    cp = t["careplan"].groupby("stay_id").size().rename("care_limitation_any")
    d = d0.merge(cp, left_on="stay_id", right_index=True, how="left").fillna({"care_limitation_any": 0.0})
    d["care_limitation_any"] = (d["care_limitation_any"] > 0).astype(float)
    cases.append(_variant(clean, "E08", d, sel + ["care_limitation_any"],
                          feature_sources={"care_limitation_any": "careplan"}))

    # E09: first-day summaries in a 6-hour model
    early = idx.assign(index_time=EARLY_INDEX_MIN)
    f6, prov6 = _features(t, early, window=EARLY_INDEX_MIN)
    d = d0.drop(columns=[c for c in f6.columns if c in d0.columns]).merge(f6, left_on="stay_id", right_index=True, how="left")
    d["index_time"] = EARLY_INDEX_MIN
    cols = [c for c in sel if c in d.columns] + ["severity_score", "predicted_risk"]
    k9 = dict(clean.kwargs)
    k9["exclude_columns"] = [c for c in k9["exclude_columns"] if c not in ("severity_score", "predicted_risk")]
    cases.append(_variant(Case("E00", d0, k9), "E09", d, cols, events=prov6,
                          feature_sources={"severity_score": "firstday.severity_score", "predicted_risk": "firstday.predicted_risk"}))

    # E10: instances already in the outcome kept as positives
    st = t["stays"]
    extra = st[(st["death_min"] <= INDEX_MIN) & (st["unit_los_min"] >= 0)].copy()
    if len(extra):
        extra = extra.merge(_features(t, extra[["stay_id"]].assign(index_time=INDEX_MIN).rename(columns={"stay_id": "entity_id"}))[0],
                            left_on="stay_id", right_index=True, how="left")
        extra["index_time"] = INDEX_MIN
        extra["outcome_time"] = extra["death_min"]
        extra["eligibility_time"] = INDEX_MIN
        extra["status"] = "event"
        pmap = d0.drop_duplicates("patient_id").set_index("patient_id")["split"]
        new_p = extra["patient_id"][~extra["patient_id"].isin(pmap.index)].unique()
        pmap = pd.concat([pmap, pd.Series(np.where(rng.random(len(new_p)) < 0.8, "train", "test"), index=new_p)])
        extra["split"] = extra["patient_id"].map(pmap).to_numpy()
        for col in d0.columns:
            if col.startswith("marker_") and col not in extra.columns:
                extra[col] = rng.normal(size=len(extra))
        d = pd.concat([d0, extra[[c for c in d0.columns if c in extra.columns]]], ignore_index=True)
        cases.append(_variant(clean, "E10", d, sel))

    # E11: imputer and scaler fitted on all rows
    m = _model().fit(d0[sel], d0["died"])
    cases.append(Case("E11", d0, dict(clean.kwargs, preprocessor=m, scores=m.predict_proba(d0[sel])[:, 1])))

    # E12: feature selection on all rows
    y = d0["died"].to_numpy(float)
    cand = clean._candidates  # type: ignore[attr-defined]
    uni = {}
    for f in cand:
        x = d0[f].to_numpy(float)
        ok = ~np.isnan(x)
        a = auroc(y[ok], x[ok]) if ok.sum() > 10 else np.nan
        uni[f] = max(a, 1 - a) if not np.isnan(a) else np.nan
    sel_all = list(pd.Series(uni).dropna().sort_values(ascending=False, kind="mergesort").index[:len(sel)])
    c12 = _variant(clean, "E12", d0, sel_all)
    c12.kwargs["feature_selection"] = {"selected": sel_all, "candidates": cand, "statistic": "auroc"}
    cases.append(c12)

    # E13: oversampling before the split (synthetic rows reach the evaluation splits)
    X = d0[sel].fillna(d0[sel].median()).fillna(0.0).to_numpy(float)
    Xs, ys = _smote(X, y, rng)
    n_syn = len(ys) - len(y)
    syn = pd.DataFrame(Xs[len(y):], columns=sel)
    syn["died"] = 1
    syn["patient_id"] = [f"S{i}" for i in range(n_syn)]
    syn["stay_id"] = -np.arange(1, n_syn + 1)
    syn["site_id"] = d0["site_id"].sample(n_syn, replace=True, random_state=seed).to_numpy()
    syn["year"] = d0["year"].sample(n_syn, replace=True, random_state=seed + 1).to_numpy()
    real = d0.copy()
    real[sel] = X
    a = rng.random(n_syn)
    syn["split"] = np.where(a < 0.7, "train", np.where(a < 0.8, "valid", "test"))
    d = pd.concat([real, syn], ignore_index=True)
    cases.append(Case("E13", d, dict(clean.kwargs, events=None, raw_events=None, feature_builder=None, preprocessor=None,
                                     scores=None, threshold=None, tuning_log=None, feature_selection=None, cohort_flow=None,
                                     outcome_time=None, eligibility_time=None, ascertainment=None)))

    # E14: threshold chosen on the test split
    sc = clean.kwargs["scores"]
    te = (d0["split"] == "test").to_numpy()
    cases.append(Case("E14", d0, dict(clean.kwargs, threshold=youden_threshold(y[te], sc[te]))))

    # E15: configuration chosen on the test split
    log = clean.kwargs["tuning_log"].copy()
    log["selected"] = False
    log.loc[log["test_score"].idxmax(), "selected"] = True
    if log["test_score"].idxmax() != log["valid_score"].idxmax():
        cases.append(Case("E15", d0, dict(clean.kwargs, tuning_log=log)))

    # E16: "temporal" validation ordered by shifted dates
    d = d0.copy()
    first = d.groupby("patient_id")["admit_shifted"].transform("min")
    rk = first.rank(method="dense", pct=True)
    d["split"] = np.where(rk <= 0.7, "train", np.where(rk <= 0.8, "valid", "test"))
    cases.append(_variant(clean, "E16", d, sel, split_strategy="temporal", calendar_time="admit_shifted"))

    # E17: internal split presented as external (shared sites)
    cases.append(Case("E17", d0, dict(clean.kwargs, split_strategy="external")))

    # S01: cohort restricted on outcome completeness
    flow = CohortFlow(t["stays"], id_column="stay_id", patient_column="patient_id")
    flow.step("Aged 18 years or older", t["stays"]["age"] >= 18, information="baseline")
    flow.step("In the unit and alive at 24 h", (t["stays"]["unit_los_min"] >= INDEX_MIN) & ~(t["stays"]["death_min"] <= INDEX_MIN), information="at_prediction")
    flow.step("Discharge location recorded", t["stays"]["discharge_location"] != "facility", information="outcome_completeness",
              applies_to=["mortality"])
    cases.append(Case("S01", d0, dict(clean.kwargs, cohort_flow=flow)))

    # S02: incomplete ascertainment counted as negative
    d = d0.copy()
    neg = d.index[d["died"] == 0]
    d.loc[rng.choice(neg, size=max(1, int(0.2 * len(neg))), replace=False), "status"] = "no_event_censored"
    cases.append(Case("S02", d, dict(clean.kwargs)))
    return cases


def run_suite(seeds: Iterable[int] = (101, 102, 103), n_patients: int = 1200,
              modes: Sequence[str] = ("table", "full"), ruleset: Optional[str] = None) -> Dict[str, pd.DataFrame]:
    """Audit the clean and leaky cases for each seed and mode.

    Returns ``{"detection": ..., "clean": ...}``: one row per (seed, mode,
    mechanism) with the detection score, and one row per (seed, mode) with
    the problem types raised on the clean pipeline (false alarms).
    """
    from .mechanisms import detection, false_alarms

    det, clean_rows = [], []
    for s in seeds:
        clean = clean_case(seed=s, n_patients=n_patients)
        leaky = leaky_cases(clean, seed=s)
        for mode in modes:
            r0 = clean.audit(mode, ruleset)
            clean_rows.append({
                "seed": s, "mode": mode, "ruleset": ruleset or "default", "verified_false_alarms": ", ".join(false_alarms(r0, "verified")),
                "declared_problems": ", ".join(false_alarms(r0, "declaration")),
                "checks_run": int(sum(c.executed for c in r0.checks)), "checks_total": len(r0.checks),
            })
            for case in leaky:
                r = case.audit(mode, ruleset)
                dd = detection(r, case.mechanism)
                dd.update({"seed": s, "mode": mode, "ruleset": ruleset or "default"})
                det.append(dd)
    det = pd.DataFrame(det)
    for c in ("types", "checks", "other_types"):
        det[c] = det[c].map(lambda v: ", ".join(v))
    return {"detection": det, "clean": pd.DataFrame(clean_rows)}


def summarise_suite(result: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Detection rate per mechanism and mode, with the least evidence basis seen."""
    d = result["detection"]
    g = d.groupby(["mechanism", "mode"])
    out = g.agg(cases=("detected", "size"), detected=("detected", "sum"), detected_verified=("detected_verified", "sum"),
                least_basis=("least_basis", lambda s: ", ".join(sorted({str(x) for x in s.dropna()}))))
    return out.reset_index()
