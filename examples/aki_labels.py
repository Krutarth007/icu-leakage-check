"""Label incident acute kidney injury by the KDIGO creatinine criteria, with ascertainment, and audit it.

The script simulates ICU stays with serum creatinine results (each with a draw time and a result
time), deaths, discharges and renal replacement therapy, and labels AKI within 48 hours of a 24-hour
prediction time. Every choice of the algorithm is a parameter of ``kdigo_creatinine_aki``. The output
shows:

* how many instances are ineligible, and why (no baseline, AKI or dialysis already present);
* how many non-events were observed, censored by discharge, unmeasured or ended by death;
* how the prevalence differs between the observed-outcome label and the naive label that counts every
  non-event as negative;
* what the audit reports when a model is trained on the naive label.

    python aki_labels.py --out aki_audit

With real data, pass the creatinine events built by ``events_from_table`` (``labevents`` in MIMIC-IV,
``lab`` in eICU-CRD) and the stays' discharge and death times.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import icu_leakage_check as ilc

INDEX_MIN = 24 * 60  # prediction at 24 hours, in minutes from unit admission


def simulate(n: int = 1500, seed: int = 0):
    rng = np.random.default_rng(seed)
    cr, stays, rrt = [], [], []
    for sid in range(n):
        base = float(rng.lognormal(np.log(0.9), 0.25))
        risk = rng.normal()
        los = float(rng.gamma(2.5, 1800)) + INDEX_MIN + 120
        death = float(rng.uniform(INDEX_MIN, los)) if rng.random() < 0.08 + 0.05 * (risk > 1) else np.nan
        end = death if death == death else los
        onset = float(rng.uniform(-600, 5000)) if rng.random() < 0.12 + 0.1 * (risk > 0.5) else np.inf
        draws = np.sort(rng.uniform(-24 * 60, end, int(rng.integers(2, 12))))
        for t in draws:
            rise = 1.0 + (min((t - onset) / 1440, 2.0) * 0.6 if t > onset else 0.0)
            cr.append({"entity_id": sid, "event_time": float(t), "available_time": float(t + rng.uniform(40, 180)),
                       "value": round(base * rise * float(rng.normal(1, 0.05)), 2)})
        if onset < INDEX_MIN + 2880 and rng.random() < 0.1:
            rrt.append({"entity_id": sid, "event_time": float(max(onset + 600, 0))})
        stays.append({"entity_id": sid, "patient_id": f"P{sid // 2}", "risk_marker": risk + rng.normal(0, 0.8),
                      "unit_end": end, "death": death})
    return pd.DataFrame(cr), pd.DataFrame(stays), pd.DataFrame(rrt)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="aki_audit")
    ap.add_argument("--stays", type=int, default=1500)
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore", category=UserWarning)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cr, stays, rrt = simulate(args.stays)
    index = pd.DataFrame({"entity_id": stays["entity_id"], "index_time": float(INDEX_MIN)})
    labels = ilc.kdigo_creatinine_aki(
        cr, index, horizon_hours=48,
        followup_end=stays.set_index("entity_id")["unit_end"],
        death_times=stays.set_index("entity_id")["death"],
        rrt_events=rrt, units="mg/dL",
        baseline="landmark_min", baseline_lookback_hours=168,
        eligibility_clock="available",
    )
    summary = ilc.ascertainment_summary(labels)
    print(summary.to_string(index=False), "\n")
    el = labels[labels["eligible"]]
    print(f"Eligible instances: {len(el)} of {len(labels)}")
    print(f"Prevalence, observed-outcome label: {el['label_observed'].mean():.3f} "
          f"({int(el['label_observed'].notna().sum())} instances with an observed outcome)")
    print(f"Prevalence, naive label:            {el['label_naive'].mean():.3f} ({len(el)} instances)\n")
    summary.to_csv(out / "ascertainment_summary.csv", index=False)

    table = el.merge(stays[["entity_id", "patient_id", "risk_marker"]], on="entity_id")
    table["split"] = ilc.group_split(table, "patient_id", test_size=0.2, valid_size=0.1)
    table["label"] = table["label_naive"].astype(int)
    result = ilc.audit(table, "label", "split", patient_id="patient_id", stay_id="entity_id",
                       index_time="index_time", feature_columns=["risk_marker", "baseline_creatinine"],
                       ascertainment="status", split_strategy="patient",
                       checks=["entity_overlap", "label_ascertainment", "single_feature_dominance"])
    print(result.summary())
    result.to_card(str(out / "aki_card.md"), title="Audit card: AKI labels (naive negatives)")
    print(f"\nSummary and card written to {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
