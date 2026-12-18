"""Audit a pipeline on a database the package does not ship a registry for.

The script simulates a small hospital EHR extract (visits, laboratory results with a collection and a
result time, billing diagnoses coded after discharge), describes it in ``custom_schema.json``, and builds
two 24-hour mortality pipelines from it: one built correctly and one that takes five common shortcuts.
It then audits the leaky pipeline twice, as a reviewer holding only the prediction table would and as
its developer could with full provenance, and writes an audit card for each.

    python any_dataset_custom_registry.py --out custom_audit

Replace the simulated tables with your own extract and the registry with a description of it.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import icu_leakage_check as ilc

HERE = Path(__file__).resolve().parent


def simulate(n_people: int = 900, seed: int = 0):
    rng = np.random.default_rng(seed)
    visits, labs, dx = [], [], []
    vid = 0
    for p in range(n_people):
        frail = rng.normal()
        for _ in range(int(rng.choice([1, 1, 2, 3]))):
            vid += 1
            admit = pd.Timestamp("2021-01-01") + pd.Timedelta(days=float(rng.uniform(0, 1000)))
            sev = frail + rng.normal()
            died = rng.random() < 1 / (1 + np.exp(-(-2.6 + 1.1 * sev)))
            los = float(rng.gamma(2.0, 2.5)) + 1.0
            discharge = admit + pd.Timedelta(days=los)
            visits.append({"visit_id": vid, "person_id": p, "hospital_id": int(rng.integers(1, 6)),
                           "admit_at": admit, "admit_year": admit.year, "age": int(np.clip(rng.normal(66, 14), 18, 95)),
                           "discharge_at": discharge, "length_of_stay_days": los,
                           "discharge_disposition": "died" if died else str(rng.choice(["home", "facility"])),
                           "died_in_hospital": int(died)})
            for test, mu in (("lactate", 1.6), ("creatinine", 1.1), ("wbc", 9.0)):
                for h in rng.uniform(0, los * 24, int(rng.integers(3, 9))):
                    late = died and h > 24
                    labs.append({"visit_id": vid, "test": test,
                                 "collected_at": admit + pd.Timedelta(hours=float(h)),
                                 "resulted_at": admit + pd.Timedelta(hours=float(h + rng.uniform(1, 6))),
                                 "value": float(mu * np.exp(0.25 * sev + (0.8 if late else 0.0) + rng.normal(0, 0.2)))})
            for code in rng.choice(["I10", "E11.9", "J18.9", "N17.9"], int(rng.integers(1, 3)), replace=False):
                dx.append({"visit_id": vid, "icd10": str(code)})
            if died and rng.random() < 0.6:
                dx.append({"visit_id": vid, "icd10": "Z51.5"})  # palliative care encounter
    return pd.DataFrame(visits), pd.DataFrame(labs), pd.DataFrame(dx)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="custom_audit")
    ap.add_argument("--people", type=int, default=900)
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore", category=UserWarning)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    schema = ilc.load_schema(HERE / "custom_schema.json")
    visits, labs, dx = simulate(args.people)
    discharge = visits.set_index("visit_id")["discharge_at"]

    # Two-clock events: the registry says which column is which clock
    ev = pd.concat([
        ilc.events_from_table(labs, "labs", schema),
        ilc.events_from_table(dx, "billing_dx", schema, encounter_end=discharge),
    ], ignore_index=True)
    print(ilc.clock_manifest(ev).to_string(index=False), "\n")

    index = visits[["visit_id", "admit_at"]].rename(columns={"visit_id": "entity_id"})
    index["index_time"] = index["admit_at"] + pd.Timedelta(hours=24)
    index = index[["entity_id", "index_time"]]
    window = pd.Timedelta(hours=24)

    base = visits[["visit_id", "person_id", "hospital_id", "admit_year", "age", "died_in_hospital"]].copy()
    base["index_time"] = index["index_time"].to_numpy()

    # Clean pipeline: availability-time filter, patient-level split
    tests = ["lactate", "creatinine", "wbc"]
    clean_f, clean_prov = ilc.build_window_features(ev, index, window=window, return_provenance=True,
                                                    aggregations=("last", "max", "count"), variables=tests)
    clean = base.merge(clean_f, left_on="visit_id", right_index=True, how="left")
    clean["split"] = ilc.group_split(clean, "person_id", test_size=0.2, valid_size=0.1, stratify="died_in_hospital")

    # Leaky pipeline: clinical-time filter over the whole visit, a discharge field, a billing code of the
    # same visit (coded after discharge) and a visit-level random split
    leaky_f, leaky_prov = ilc.build_window_features(ev, index, window=None, cutoff="none", time_basis="event",
                                                    return_provenance=True, aggregations=("last", "max", "count"),
                                                    variables=tests)
    leaky = base.merge(leaky_f, left_on="visit_id", right_index=True, how="left")
    leaky["length_of_stay_days"] = visits["length_of_stay_days"].to_numpy()
    palliative = set(dx.loc[dx["icd10"] == "Z51.5", "visit_id"])
    leaky["dx_palliative_encounter"] = leaky["visit_id"].isin(palliative).astype(int)
    r = np.random.default_rng(1).random(len(leaky))
    leaky["split"] = np.where(r < 0.7, "train", np.where(r < 0.8, "valid", "test"))

    common = dict(dataset=schema, patient_id="person_id", encounter_id="visit_id", site_id="hospital_id",
                  index_time="index_time", calendar_time="admit_year", split_strategy="patient",
                  exclude_columns=["visit_id"])
    for name, table, prov in (("clean", clean, clean_prov), ("leaky", leaky, leaky_prov)):
        modes = ilc.audit_modes(table, "died_in_hospital", "split", modes=("table", "full"), events=prov,
                                feature_sources={"length_of_stay_days": "visits.length_of_stay_days",
                                                 "dx_palliative_encounter": "billing_dx"}, **common)
        for mode, res in modes.items():
            print(f"{name:5s} pipeline, {mode:5s} audit: {res.verdict()} | {res.check_counts}")
            res.to_card(str(out / f"{name}_{mode}_card.md"), title=f"Audit card: {name} pipeline, {mode} evidence")
        if name == "leaky":
            print("\nLeaky pipeline, full audit:\n")
            print(modes["full"].summary())
    print(f"\nCards written to {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
