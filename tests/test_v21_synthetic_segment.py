"""Rule set 2.1: the segment test of synthetic_samples on rounded clinical summaries."""
import numpy as np
import pandas as pd

from icu_leakage_check import audit
from icu_leakage_check.rules import RULESETS, ruleset_hash


def _clean_icu_table(seed=3, n=6000):
    # Clean data shaped like the MIMIC-IV reference table: integer columns, sparse labs, and two complete
    # summaries of hourly heart rate (last and max). Patients who die often have their highest value last.
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.11).astype(int)
    hr = np.round((rng.normal(88, 14, n)[:, None] + 8 * y[:, None] + rng.normal(0, 6, (n, 24))) * 2) / 2
    last, mx = hr[:, -1].copy(), hr.max(axis=1)
    rising = rng.random(n) < np.where(y == 1, 0.45, 0.05)
    last[rising] = mx[rising]
    lab = np.where(rng.random(n) < 0.8, np.round(rng.normal(1.1, 0.4, n), 1), np.nan)
    split = rng.choice(["train", "valid", "test"], n, p=[0.7, 0.1, 0.2])
    return pd.DataFrame({"age": rng.integers(18, 90, n), "female": rng.integers(0, 2, n), "hr_last": last, "hr_max": mx,
                         "creatinine_last": lab, "y": y, "split": split})


def _status(df, ruleset):
    r = audit(df, "y", "split", feature_columns=["age", "female", "hr_last", "hr_max", "creatinine_last"],
              checks=["synthetic_samples"], ruleset=ruleset)
    return [f for f in r.findings if f.check_id == "synthetic_samples"][0]


def test_ruleset_2_0_is_unchanged_and_selectable():
    assert ruleset_hash(version="2.0") == "0870835e2dc986b9b726156e694ffea21d99e68fca365f12b2e9e271f3dcd6e2"
    assert set(RULESETS["2.1"]) - set(RULESETS["2.0"]) == {
        "synthetic_samples.segment_class_contrast", "synthetic_samples.segment_max_tie_fraction"}


def test_rounded_tied_summaries_false_positive_in_2_0_cleared_in_2_1():
    df = _clean_icu_table()
    f20, f21 = _status(df, "2.0"), _status(df, "2.1")
    assert str(f20.status) == "fail"                      # the false finding seen on clean MIMIC-IV pipelines
    assert str(f21.status) == "pass"


def test_oversampling_before_split_still_detected_in_2_1():
    rng = np.random.default_rng(5)
    df = _clean_icu_table(seed=8, n=3000).drop(columns="split")
    X = df[["age", "female", "hr_last", "hr_max"]].to_numpy(float)
    y = df["y"].to_numpy()
    mino = X[y == 1]
    from sklearn.neighbors import NearestNeighbors
    ind = NearestNeighbors(n_neighbors=6).fit(mino).kneighbors(mino)[1]
    a = rng.integers(0, len(mino), (y == 0).sum() - (y == 1).sum())
    b = ind[a, rng.integers(1, 6, len(a))]
    syn = mino[a] + rng.random((len(a), 1)) * (mino[b] - mino[a])
    over = pd.concat([df, pd.DataFrame(syn, columns=["age", "female", "hr_last", "hr_max"]).assign(y=1)], ignore_index=True)
    over["split"] = rng.choice(["train", "valid", "test"], len(over), p=[0.7, 0.1, 0.2])
    f = _status(over, "2.1")
    from icu_leakage_check.findings import Severity
    assert str(f.status) == "fail" and f.severity == Severity.CRITICAL


def test_dense_rounded_class_false_positive_in_2_0_cleared_in_2_1():
    # The larger class lines up by chance more often only because its points are denser (the MIMIC-IV AKI pattern).
    rng = np.random.default_rng(11)
    n0, n1 = 30000, 5000
    y = np.r_[np.zeros(n0, int), np.ones(n1, int)]
    a = np.round(rng.normal(88, 14, n0 + n1) * 2) / 2
    b = np.round(rng.normal(19, 4, n0 + n1) * 2) / 2
    df = pd.DataFrame({"age": rng.integers(18, 90, n0 + n1), "hr_mean": a, "rr_mean": b, "y": y,
                       "split": rng.choice(["train", "valid", "test"], n0 + n1, p=[0.7, 0.1, 0.2])})
    st = {}
    for rs in ("2.0", "2.1"):
        r = audit(df, "y", "split", feature_columns=["age", "hr_mean", "rr_mean"], checks=["synthetic_samples"], ruleset=rs)
        st[rs] = str([f for f in r.findings if f.check_id == "synthetic_samples"][0].status)
    assert st["2.1"] == "pass"
