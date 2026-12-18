"""A worked example on simulated ICU data that needs no credentialed data.

The demo builds the fully specified clean pipeline of the injection suite and
a leaky pipeline that takes several common shortcuts at once (whole-stay
features filtered on clinical time, a discharge field, a row-level split and
preprocessing fitted on all rows). It audits both with every input supplied,
shows the reported performance of each, and estimates the inflation on
identical test patients with a patient-level paired bootstrap.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def run_demo(n_patients: int = 1500, seed: int = 7, html_path: str = None) -> Dict[str, object]:
    """Audit a clean and a leaky pipeline on synthetic data and compare them."""
    from .audit import LeakageAudit
    from .benchmark import INDEX_MIN, _features, _model, clean_case
    from .compare import leakage_impact
    from .metrics import evaluate

    clean = clean_case(seed=seed, n_patients=n_patients)
    t = clean._tables  # type: ignore[attr-defined]
    d0 = clean.data
    sel = list(clean.kwargs["feature_columns"])
    idx = d0[["stay_id", "index_time"]].rename(columns={"stay_id": "entity_id"})

    # Leaky pipeline: whole-stay features on clinical time, a discharge field, row split, preprocessing on all rows
    lf, lprov = _features(t, idx, cutoff="none", time_basis="event", interval_policy="keep", window=None)
    leaky = d0.drop(columns=[c for c in lf.columns if c in d0.columns]).merge(lf, left_on="stay_id", right_index=True, how="left")
    leaky["unit_los_hours"] = leaky["unit_los_min"] / 60.0
    r = np.random.default_rng(seed).random(len(leaky))
    leaky["split"] = np.where(r < 0.7, "train", np.where(r < 0.8, "valid", "test"))
    leaky_x = ["age", "gcs", "vent", "unit_los_hours"] + list(lf.columns)
    leaky_model = _model().fit(leaky[leaky_x], leaky["died"])  # fitted on every row
    leaky_scores = leaky_model.predict_proba(leaky[leaky_x])[:, 1]

    clean_result = clean.audit("full")
    kw = dict(clean.kwargs)
    kw.update(feature_columns=leaky_x, events=lprov, preprocessor=leaky_model, preprocessor_columns=leaky_x,
              scores=leaky_scores, threshold=None, split_strategy="random", tuning_log=None, feature_selection=None,
              raw_events=None, feature_builder=None, feature_sources={"unit_los_hours": "stays.unit_los_min"},
              declarations=None)
    leaky_result = LeakageAudit(leaky, **kw).run()

    te_c = d0["split"] == "test"
    te_l = leaky["split"] == "test"
    reported = pd.DataFrame({
        "clean (honest)": evaluate(d0.loc[te_c, "died"], clean.kwargs["scores"][te_c.to_numpy()]),
        "leaky (as reported)": evaluate(leaky.loc[te_l, "died"], leaky_scores[te_l.to_numpy()]),
    })

    # Same honest split and test patients, model trained on the leaky features
    lk = leaky.drop(columns=["split"]).assign(split=d0["split"].to_numpy())
    trm = (lk["split"] == "train").to_numpy()
    m2 = _model().fit(lk.loc[trm, leaky_x], lk.loc[trm, "died"])
    tem = te_c.to_numpy()
    impact = leakage_impact(d0.loc[tem, "died"].to_numpy(), clean.kwargs["scores"][tem],
                            m2.predict_proba(lk.loc[tem, leaky_x])[:, 1], n_boot=300,
                            groups=d0.loc[tem, "patient_id"].to_numpy())
    if html_path:
        leaky_result.to_html(html_path)
    return {"clean": clean_result, "leaky": leaky_result, "reported_performance": reported, "impact": impact,
            "index_minutes": INDEX_MIN}


def make_demo_data(n_patients: int = 1500, seed: int = 7):
    """Simulated ``(stays, events)`` in the canonical event format (minute offsets)."""
    from .benchmark import BENCH_SCHEMA, make_cohort
    from .events import events_from_table

    t = make_cohort(seed, n_patients)
    ev = pd.concat([events_from_table(t["labs"], "labs", BENCH_SCHEMA),
                    events_from_table(t["infusions"], "infusions", BENCH_SCHEMA)], ignore_index=True)
    return t["stays"], ev
