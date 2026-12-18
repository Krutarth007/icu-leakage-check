"""AKI labelling with ascertainment, landmark outcomes, cohort flows and their checks."""

import numpy as np
import pandas as pd

from icu_leakage_check import CohortFlow, ascertainment_summary, audit, kdigo_creatinine_aki, landmark_outcome
from icu_leakage_check.findings import Status


def _study_kdigo(cr, index_min, horizon_min):
    """The labelling function used in the original study notebooks (Part 1), kept verbatim for regression."""
    rows = []
    for sid, g in cr.groupby("entity_id", sort=False):
        t = g["event_time"].to_numpy(float)
        v = g["value"].to_numpy(float)
        o = np.argsort(t, kind="mergesort")
        t, v = t[o], v[o]
        hit = np.zeros(len(t), dtype=bool)
        for k in range(len(t)):
            prev7 = (t < t[k]) & (t >= t[k] - 7 * 1440)
            prev48 = (t < t[k]) & (t >= t[k] - 2 * 1440)
            if (prev7.any() and v[k] >= 1.5 * v[prev7].min()) or (prev48.any() and v[k] - v[prev48].min() >= 0.3):
                hit[k] = True
        base = t <= index_min
        future = (t > index_min) & (t <= horizon_min) & hit
        rows.append((sid, v[base].min() if base.any() else np.nan, bool(hit[base].any()), bool(future.any()),
                     t[future].min() if future.any() else np.nan, bool(((t > index_min) & (t <= horizon_min)).any())))
    return pd.DataFrame(rows, columns=["stay_id", "aki_baseline_creatinine", "aki_at_or_before_index", "aki",
                                       "aki_time", "creatinine_measured_in_window"])


def _creatinine(n=400, seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for sid in range(n):
        base = rng.uniform(0.6, 1.6)
        drift = rng.choice([0.0, 0.0, 0.4, 1.0])
        for t in np.sort(rng.uniform(-7 * 1440 + 10, 4320, int(rng.integers(2, 12)))):
            rows.append({"entity_id": sid, "event_time": float(t), "available_time": float(t + rng.uniform(20, 300)),
                         "value": float(base + drift * max(t, 0) / 4320 + rng.normal(0, 0.08))})
    return pd.DataFrame(rows)


def test_kdigo_reproduces_the_study_algorithm():
    cr = _creatinine()
    idx = pd.DataFrame({"entity_id": cr["entity_id"].unique(), "index_time": 1440.0})
    ref = _study_kdigo(cr.drop(columns="available_time"), 1440.0, 4320.0).set_index("stay_id")
    # The study loaded creatinine from 7 days before ICU admission, i.e. 192 h before a 24-h landmark.
    ours = kdigo_creatinine_aki(cr, idx, horizon_hours=48, eligibility_clock="event", baseline="landmark_min",
                                baseline_lookback_hours=192, relative_reference="rolling_min").set_index("entity_id")
    assert np.allclose(ours["baseline_creatinine"], ref["aki_baseline_creatinine"].reindex(ours.index), equal_nan=True)
    assert (ours["prevalent_aki"] == ref["aki_at_or_before_index"].reindex(ours.index)).all()
    el = ours["eligible"]
    assert (ours.loc[el, "label_naive"] == ref.loc[ours.index[el], "aki"].astype(float)).all()
    ev = ours["status"] == "event"
    assert np.allclose(ours.loc[ev, "aki_time"], ref.loc[ours.index[ev], "aki_time"])
    unmeasured = ours["status"] == "no_event_unmeasured"
    assert (~ref.loc[ours.index[unmeasured], "creatinine_measured_in_window"]).all()


def test_kdigo_statuses_and_options():
    rows = [
        # 1: baseline 1.0, rises to 1.6 at 30 h -> event (relative and absolute)
        (1, -600, 1.0), (1, 1800, 1.6),
        # 2: already in AKI before index -> ineligible_prevalent_aki
        (2, -3000, 1.0), (2, 600, 1.8), (2, 2000, 1.9),
        # 3: no creatinine after index -> no_event_unmeasured
        (3, 100, 1.0),
        # 4: stable, measured, discharged at 40 h -> no_event_censored
        (4, 100, 1.0), (4, 2000, 1.0),
        # 5: no baseline
        (5, 2000, 1.0),
        # 6: stable, observed through window -> no_event_observed
        (6, 100, 1.0), (6, 2000, 1.05), (6, 4000, 1.0),
        # 7: drawn before index but available only after it, AKI value -> detected late under availability clock
        (7, -2000, 1.0), (7, 1400, 1.7), (7, 3000, 1.7),
    ]
    cr = pd.DataFrame(rows, columns=["entity_id", "event_time", "value"])
    cr["available_time"] = cr["event_time"] + 30
    cr.loc[(cr["entity_id"] == 7) & (cr["event_time"] == 1400), "available_time"] = 1700
    idx = pd.DataFrame({"entity_id": range(1, 8), "index_time": 1440.0})
    out = kdigo_creatinine_aki(cr, idx, horizon_hours=48, followup_end={4: 2400.0}).set_index("entity_id")
    assert out.loc[1, "status"] == "event" and out.loc[1, "aki_stage"] == 1
    assert out.loc[2, "status"] == "ineligible_prevalent_aki"
    assert out.loc[3, "status"] == "no_event_unmeasured" and np.isnan(out.loc[3, "label_observed"]) and out.loc[3, "label_naive"] == 0
    assert out.loc[4, "status"] == "no_event_censored"
    assert out.loc[5, "status"] == "ineligible_no_baseline"
    assert out.loc[6, "status"] == "no_event_observed" and out.loc[6, "label_observed"] == 0
    assert out.loc[7, "prevalent_detected_late"] and out.loc[7, "eligible"]
    ev_clock = kdigo_creatinine_aki(cr, idx, horizon_hours=48, eligibility_clock="event").set_index("entity_id")
    assert ev_clock.loc[7, "status"] == "ineligible_prevalent_aki"
    rrt = pd.DataFrame({"entity_id": [6], "event_time": [3000.0]})
    with_rrt = kdigo_creatinine_aki(cr, idx, horizon_hours=48, rrt_events=rrt).set_index("entity_id")
    assert with_rrt.loc[6, "status"] == "event" and with_rrt.loc[6, "aki_criterion"] == "rrt_start" and with_rrt.loc[6, "aki_stage"] == 3
    umol = cr.assign(value=cr["value"] * 88.4)
    u = kdigo_creatinine_aki(umol, idx, horizon_hours=48, units="umol/L").set_index("entity_id")
    assert (u["status"] == kdigo_creatinine_aki(cr, idx, horizon_hours=48).set_index("entity_id")["status"]).all()
    summ = ascertainment_summary(out)
    assert summ["n"].sum() == 7 and summ.iloc[0]["status"] == "event"


def test_kdigo_with_datetimes():
    t0 = pd.Timestamp("2150-01-01")
    cr = pd.DataFrame({"entity_id": [1, 1], "event_time": [t0 - pd.Timedelta(hours=5), t0 + pd.Timedelta(hours=30)],
                       "value": [1.0, 1.6]})
    out = kdigo_creatinine_aki(cr, pd.DataFrame({"entity_id": [1], "index_time": [t0 + pd.Timedelta(hours=24)]}))
    assert out.loc[0, "status"] == "event" and out.loc[0, "aki_time"] == t0 + pd.Timedelta(hours=30)


def test_landmark_outcome_statuses():
    idx = pd.DataFrame({"entity_id": [1, 2, 3, 4, 5], "index_time": 1440.0})
    ev = {1: 2000.0, 2: 1000.0, 5: 9000.0}
    out = landmark_outcome(idx, ev, horizon_hours=48, followup_end={3: 2000.0, 4: 9000.0}, death_times={4: 2500.0})
    s = dict(zip(out["entity_id"], out["status"]))
    assert s == {1: "event", 2: "ineligible_outcome_before_index", 3: "no_event_censored", 4: "competing_death",
                 5: "no_event_observed"}
    death = landmark_outcome(idx, ev, horizon_hours=48, death_times={4: 2500.0}, outcome_is_death=True)
    assert dict(zip(death["entity_id"], death["status"]))[4] == "no_event_observed"


def test_cohort_flow_and_cohort_selection_check():
    st = pd.DataFrame({"stay": range(10), "pid": [0, 0, 1, 2, 3, 4, 5, 6, 7, 8], "age": [70] * 9 + [15],
                       "los_h": [30, 50, 20, 60, 70, 80, 90, 25, 26, 40],
                       "status": ["A", None, "A", "E", "A", "A", "E", "A", "A", "A"]})
    flow = CohortFlow(st, id_column="stay", patient_column="pid")
    flow.step("Adults", st["age"] >= 18, information="baseline")
    flow.step("In ICU at 24 h", st["los_h"] >= 24, information="at_prediction")
    flow.step("Discharge status recorded", st["status"].notna(), information="outcome_completeness", applies_to=["mortality"])
    tab = flow.table()
    assert list(tab["rows"]) == [10, 9, 8, 7] and list(tab["known_at_prediction"])[1:] == ["yes", "yes", "no"]
    assert len(flow.cohort) == 7 and len(flow.cohort_for("long_stay")) == 8
    data = flow.cohort.assign(y=[0, 1, 0, 0, 1, 0, 0])
    r = audit(data, "y", cohort_flow=flow, checks=["cohort_selection"], feature_columns=["age"])
    f = {x.leakage_type: x for x in r.findings}
    assert f["COHORT_OUTCOME_COMPLETENESS"].status == Status.WARN and f["COHORT_FUTURE_INFORMATION"].status == Status.PASS
    flow.step("ICU stay of at least 48 h", st["los_h"] >= 48, information="after_prediction")
    r2 = audit(data, "y", cohort_flow=flow, checks=["cohort_selection"], feature_columns=["age"])
    assert {x.leakage_type: x for x in r2.findings}["COHORT_FUTURE_INFORMATION"].status == Status.FAIL
    assert flow.problems()


def test_label_ascertainment_check():
    d = pd.DataFrame({"y": [1, 0, 0, 0, 0, 0, 0, 0, 0, 0], "x": range(10),
                      "status": ["event"] + ["no_event_observed"] * 6 + ["no_event_censored", "no_event_unmeasured", "competing_death"]})
    r = audit(d, "y", ascertainment="status", checks=["label_ascertainment"])
    f = r.findings[0]
    assert f.status == Status.FAIL and f.evidence["incomplete_negatives"] == 3
    d2 = pd.DataFrame({"y": [0, 0, 1, 0], "x": [1, 2, 3, 4], "t": [1440.0] * 4, "fu": [2000.0, 9000.0, 1500.0, 9000.0]})
    r2 = audit(d2, "y", index_time="t", followup_end="fu", outcome_horizon=48, checks=["label_ascertainment"])
    assert r2.findings[0].evidence["incomplete_negatives"] == 1
    assert "fu" not in r2.metadata.get("features_list", []) and r2.metadata["features"] == 1
