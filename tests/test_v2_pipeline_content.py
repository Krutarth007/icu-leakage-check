"""Selector inspection, feature and model selection, diagnosis timing classes, first-day and temporal rules."""

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from icu_leakage_check import audit, build_window_features
from icu_leakage_check.findings import Basis, Status


def _data(n=600, p=12, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"f{i}" for i in range(p)])
    y = (X["f0"] + 0.5 * X["f1"] + rng.normal(0, 1.5, n) > 0.8).astype(int)
    X["y"] = y
    X["split"] = np.where(np.arange(n) % 5 == 0, "test", np.where(np.arange(n) % 5 == 1, "valid", "train"))
    return X


def test_selectors_and_variance_filters_are_inspected():
    d = _data()
    feats = [f"f{i}" for i in range(12)]
    all_rows = Pipeline([("var", VarianceThreshold()), ("sel", SelectKBest(f_classif, k=5))]).fit(d[feats], d["y"])
    r = audit(d, "y", "split", feature_columns=feats, preprocessor=all_rows, checks=["preprocessing_fit"])
    bad = r.by_check("preprocessing_fit")[0]
    assert bad.status == Status.FAIL and any("scores_" in a for a in bad.affected) and bad.evidence_basis == Basis.PROVENANCE
    tr = d["split"] == "train"
    ok = Pipeline([("var", VarianceThreshold()), ("sel", SelectKBest(f_classif, k=5))]).fit(d.loc[tr, feats], d.loc[tr, "y"])
    r2 = audit(d, "y", "split", feature_columns=feats, preprocessor=ok, checks=["preprocessing_fit"])
    assert r2.by_check("preprocessing_fit")[0].status == Status.PASS


def test_feature_selection_replay():
    rng = np.random.default_rng(1)
    d = _data(n=200)
    for i in range(40):
        d[f"n{i}"] = rng.normal(size=len(d))
    cand = [c for c in d.columns if c.startswith(("f", "n"))]
    from icu_leakage_check.checks.pipeline import _top_k, _univariate_scores

    y = d["y"].to_numpy(float)
    tr = (d["split"] == "train").to_numpy()
    k = 15
    on_all = sorted(_top_k(_univariate_scores(d[cand], y, "auroc"), k))
    on_train = sorted(_top_k(_univariate_scores(d.loc[tr, cand], y[tr], "auroc"), k))
    assert on_all != on_train
    r = audit(d, "y", "split", feature_columns=on_all, feature_selection={"selected": on_all, "candidates": cand},
              checks=["feature_selection"])
    assert r.findings[0].status == Status.FAIL and r.findings[0].leakage_type == "PREPROCESSING_FIT"
    r2 = audit(d, "y", "split", feature_columns=on_train, feature_selection={"selected": on_train, "candidates": cand},
               checks=["feature_selection"])
    assert r2.findings[0].status == Status.PASS


def test_model_selection_from_tuning_log():
    d = _data()
    log = pd.DataFrame({"config": ["a", "b", "c"], "valid_score": [0.80, 0.78, 0.75], "test_score": [0.76, 0.79, 0.74],
                        "selected": [False, True, False]})
    r = audit(d, "y", "split", tuning_log=log, checks=["model_selection"])
    assert r.findings[0].status == Status.FAIL
    log["selected"] = [True, False, False]
    assert audit(d, "y", "split", tuning_log=log, checks=["model_selection"]).findings[0].status == Status.PASS
    no_valid = log.drop(columns="valid_score").assign(selected=[False, True, False])
    assert audit(d, "y", "split", tuning_log=no_valid, checks=["model_selection"]).findings[0].status == Status.WARN


def test_diagnosis_timing_classes():
    d = pd.DataFrame({"y": [0, 1] * 20, "dx_now": [0, 1] * 20, "dx_prior": [1, 0] * 20, "dx_timed": [0, 1] * 20})
    r = audit(d, "y", dataset="mimic-iv", feature_sources={
        "dx_now": "diagnoses_icd.icd_code", "dx_prior": "diagnoses_icd.icd_code:prior"}, checks=["hindsight_features"])
    f = {x.leakage_type: x for x in r.findings}
    assert "dx_now" in f["UNDATED_SOURCE"].affected and "dx_prior" not in f["UNDATED_SOURCE"].affected
    e = audit(d, "y", dataset="eicu", feature_sources={"dx_timed": "diagnosis.icd9code"}, feature_columns=["dx_timed"],
              checks=["hindsight_features"]).findings[0]
    assert e.status == Status.PASS and e.evidence["features_from_time_stamped_sources"] == 1


def test_predicted_scores_are_first_day_and_actual_outcomes_are_outcomes():
    d = pd.DataFrame({"y": [0, 1] * 10, "pred": np.linspace(0, 1, 20), "act": [0, 1] * 10, "t": 360.0})
    src = {"pred": "apachePatientResult.predictedhospitalmortality", "act": "apachePatientResult.actualhospitalmortality"}
    r = audit(d, "y", dataset="eicu", index_time="t", feature_sources=src, checks=["hindsight_features"])
    f = {x.leakage_type: x for x in r.findings}
    assert f["FIRST_DAY_SUMMARY"].affected == ["pred"] and f["FIRST_DAY_SUMMARY"].status == Status.FAIL
    assert f["OUTCOME_ENCODING"].affected == ["act"]
    late = audit(d.assign(t=1440.0), "y", dataset="eicu", index_time="t", feature_sources={"pred": src["pred"]},
                 feature_columns=["pred"], checks=["hindsight_features"])
    assert late.findings[0].status == Status.PASS


def test_temporal_order_uses_registry_date_shifting():
    rng = np.random.default_rng(2)
    t = pd.Timestamp("2150-01-01") + pd.to_timedelta(rng.integers(0, 3000, 300), unit="D")
    d = pd.DataFrame({"y": rng.integers(0, 2, 300), "x": rng.normal(size=300), "admit": t,
                      "grp": rng.choice(["2008 - 2010", "2017 - 2019"], 300)})
    d["split"] = np.where(d["admit"].rank(pct=True) > 0.8, "test", "train")
    for ds in ("mimic-iv", "mimic-iii", "hirid"):
        r = audit(d, "y", "split", dataset=ds, calendar_time="admit", split_strategy="temporal", checks=["temporal_order"])
        assert r.findings[0].status == Status.FAIL, ds
    ok = d.assign(split=np.where(d["grp"] == "2017 - 2019", "test", "train"))
    r = audit(ok, "y", "split", dataset="mimic-iv", calendar_time="grp", split_strategy="temporal", checks=["temporal_order"])
    assert r.findings[0].status == Status.PASS
    r = audit(d, "y", "split", dataset="omop", calendar_time="admit", split_strategy="temporal", checks=["temporal_order"])
    assert r.findings[0].status == Status.PASS


def test_external_claim_with_shared_sites_fails():
    d = pd.DataFrame({"y": [0, 1] * 50, "x": range(100), "site": [1, 2, 3, 4] * 25,
                      "split": ["train"] * 70 + ["test"] * 30})
    r = audit(d, "y", "split", site_id="site", split_strategy="external", checks=["site_overlap"])
    assert r.findings[0].status == Status.FAIL


def test_event_timing_reports_partial_verification(cohort, events_for):
    idx = cohort[["patientunitstayid", "index_offset"]].rename(columns={"patientunitstayid": "entity_id", "index_offset": "index_time"})
    ev = events_for.copy()
    ev["availability_basis"] = "recorded"
    ev.loc[ev.index % 3 == 0, "availability_basis"] = "assumed"
    feats, prov = build_window_features(ev, idx, window=1440, return_provenance=True)
    df = cohort.merge(feats, left_on="patientunitstayid", right_index=True, how="left")
    r = audit(df, "died", dataset="eicu", index_time="index_offset", events=prov, feature_columns=list(feats.columns),
              checks=["event_timing"])
    lag = {f.leakage_type: f for f in r.findings}["AVAILABILITY_LAG"]
    assert lag.status == Status.PASS and lag.evidence["partially_verified"] and lag.evidence["events_with_assumed_availability"] > 0
    assert r.type_coverage().set_index("leakage_type").loc["AVAILABILITY_LAG", "verification"] == "partial"


def test_lookahead_changes_only_the_horizon(events_for, cohort):
    idx = cohort[["patientunitstayid", "index_offset"]].rename(columns={"patientunitstayid": "entity_id", "index_offset": "index_time"})
    base = build_window_features(events_for, idx, window=1440)
    look = build_window_features(events_for, idx, window=1440, lookahead=1440)
    assert list(base.columns) == list(look.columns)
    assert (look["creatinine__count"].fillna(0) >= base["creatinine__count"].fillna(0)).all()
    assert (look["creatinine__count"].fillna(0) > base["creatinine__count"].fillna(0)).any()
    from icu_leakage_check import availability_sensitivity

    ev = events_for.assign(availability_basis=np.where(events_for.index % 2 == 0, "assumed", "recorded"))
    s = availability_sensitivity(ev, idx, window=1440)
    assert set(s) == {"as_recorded", "exclude_unverified", "lag_60_min"}
    assert s["exclude_unverified"]["creatinine__count"].fillna(0).sum() < s["as_recorded"]["creatinine__count"].fillna(0).sum()


def test_outcome_proxy_mapped_before_prediction_is_review_flag():
    d = pd.DataFrame({"y": [0, 1] * 30, "care_limitation_before": [0, 1, 0, 0] * 15})
    r = audit(d, "y", dataset="eicu", feature_sources={"care_limitation_before": "carePlanGeneral:at_index"},
              checks=["outcome_proxies"])
    f = r.findings[0]
    assert f.status == Status.WARN and f.evidence["documented_before_prediction"] == ["care_limitation_before"]


def test_synthetic_samples_detected_when_oversampling_balances_classes_exactly():
    """Regression: with a 1:1 tie the oversampled class cannot be told from counts."""
    import numpy as np
    import pandas as pd
    from icu_leakage_check import audit

    rng = np.random.default_rng(3)
    n0, n1 = 600, 150
    real = pd.DataFrame({
        "a": rng.normal(size=n0 + n1), "b": rng.normal(size=n0 + n1), "c": rng.normal(size=n0 + n1),
        "flag": rng.integers(0, 2, n0 + n1).astype(float),
        "y": [0] * n0 + [1] * n1,
    })
    pos = real[real.y == 1][["a", "b", "c", "flag"]].to_numpy()
    k = n0 - n1
    i = rng.integers(0, n1, k)
    j = rng.integers(0, n1, k)
    lam = rng.uniform(0.05, 0.95, (k, 1))
    syn = pd.DataFrame(pos[i] + lam * (pos[j] - pos[i]), columns=["a", "b", "c", "flag"])
    syn["y"] = 1
    d = pd.concat([real, syn], ignore_index=True)
    assert (d.y == 0).sum() == (d.y == 1).sum()
    d["split"] = np.where(rng.random(len(d)) < 0.7, "train", "test")
    d["pid"] = np.arange(len(d))
    r = audit(d, "y", "split", patient_id="pid", checks=["synthetic_samples"])
    f = [x for x in r.findings if x.check_id == "synthetic_samples"]
    assert str(f[0].status) == "fail"
    assert f[0].evidence["tested_class"] == 1.0

    clean = real.copy()
    clean["split"] = np.where(rng.random(len(clean)) < 0.7, "train", "test")
    clean["pid"] = np.arange(len(clean))
    r0 = audit(clean, "y", "split", patient_id="pid", checks=["synthetic_samples"])
    assert all(str(x.status) == "pass" for x in r0.findings if x.check_id == "synthetic_samples")


def test_duplicate_records_notes_possible_coincidence_without_changing_decision():
    import numpy as np
    import pandas as pd
    from icu_leakage_check import audit

    rng = np.random.default_rng(0)
    n = 600
    v = np.round(rng.uniform(0.8, 1.2, n), 1)          # coarse values: few distinct vectors
    d = pd.DataFrame({"a": v, "b": v, "c": np.ones(n), "y": rng.integers(0, 2, n),
                      "pid": np.arange(n), "split": np.where(rng.random(n) < 0.7, "train", "test")})
    r = audit(d, "y", "split", patient_id="pid", checks=["duplicate_records"])
    f = r.findings[0]
    assert str(f.status) == "fail"                     # the frozen rule decides as before
    assert "coincidences" in f.message
    assert f.evidence["training_rows_sharing_vector_with_another_owner"] > 0.5
