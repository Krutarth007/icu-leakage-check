"""Landmark outcome labels with explicit ascertainment status.

A label is only as good as its ascertainment. For each prediction instance
these functions return not just 0 or 1 but a status that says how the label
was established, so that instances whose outcome was never observable (no
follow-up, no measurement) are not silently counted as negatives:

================================  =============================================
``event``                         the outcome occurred inside the window
``no_event_observed``             no outcome, and the window was observed
``no_event_censored``             no outcome, but follow-up ended before the window closed
``no_event_unmeasured``           no outcome, and nothing able to detect it was measured
``competing_death``               death inside the window before the outcome (non-death outcomes)
``ineligible_*``                  excluded at the prediction time, with the reason
================================  =============================================

Two label columns are returned: ``label_observed`` (1 for events, 0 only for
observed negatives, missing otherwise), which is the observed-outcome
endpoint, and ``label_naive`` (every eligible non-event counted as 0), which
is what a pipeline that ignores ascertainment would use. Fitting the same
model on both shows how much incomplete ascertainment matters.

All windows are given in hours. Times are datetimes or numeric minutes (the
canonical event representation).
"""

from __future__ import annotations

from typing import Mapping, Optional, Union

import numpy as np
import pandas as pd

from ._time import as_datetime

INCOMPLETE_STATUSES = ("no_event_censored", "no_event_unmeasured", "competing_death")
OBSERVED_STATUSES = ("event", "no_event_observed")

_UNITS = {
    "mg/dl": {"absolute_rise": 0.3, "stage3_absolute": 4.0},
    "umol/l": {"absolute_rise": 26.5, "stage3_absolute": 353.6},
}


def _hours(is_dt: bool, h: Optional[float]):
    if h is None:
        return None
    return pd.Timedelta(hours=float(h)) if is_dt else float(h) * 60.0


def _as_map(x, name: str):
    if x is None:
        return None
    if isinstance(x, pd.DataFrame):
        if "entity_id" not in x.columns or len(x.columns) < 2:
            raise KeyError(f"{name} as a DataFrame needs 'entity_id' and one time column")
        col = [c for c in x.columns if c != "entity_id"][0]
        return x.drop_duplicates("entity_id").set_index("entity_id")[col]
    if isinstance(x, Mapping):
        return pd.Series(x)
    return x


def _index_frame(index_times) -> pd.DataFrame:
    if isinstance(index_times, pd.Series):
        return pd.DataFrame({"entity_id": index_times.index, "index_time": index_times.values})
    if "entity_id" not in index_times.columns or "index_time" not in index_times.columns:
        raise KeyError("index_times needs columns 'entity_id' and 'index_time'")
    return index_times[["entity_id", "index_time"]].drop_duplicates("entity_id").reset_index(drop=True)


def landmark_outcome(
    index_times: Union[pd.DataFrame, pd.Series],
    event_times,
    horizon_hours: float,
    followup_end=None,
    death_times=None,
    outcome_is_death: bool = False,
) -> pd.DataFrame:
    """Label a time-to-event outcome inside ``(index_time, index_time + horizon]``.

    Parameters
    ----------
    index_times:
        ``entity_id`` and ``index_time`` per prediction instance.
    event_times:
        Mapping, Series or DataFrame from ``entity_id`` to the time of the
        outcome (missing when it never occurred in the record).
    horizon_hours:
        Length of the outcome window after the prediction time.
    followup_end:
        Mapping from ``entity_id`` to the end of observation (for example
        hospital discharge or death). Without it, censoring cannot be assessed.
    death_times:
        Mapping from ``entity_id`` to the time of death, for outcomes other
        than death (death before the outcome is a competing event).
    outcome_is_death:
        Set True when the outcome itself is death.
    """
    idx = _index_frame(index_times)
    is_dt = pd.api.types.is_datetime64_any_dtype(idx["index_time"])
    H = _hours(is_dt, horizon_hours)
    ev = _as_map(event_times, "event_times")
    fu = _as_map(followup_end, "followup_end")
    dt = _as_map(death_times, "death_times")
    out = idx.copy()
    out["event_time"] = idx["entity_id"].map(ev) if ev is not None else np.nan
    out["window_end"] = out["index_time"] + H
    out["followup_end"] = idx["entity_id"].map(fu) if fu is not None else (pd.NaT if is_dt else np.nan)
    death = idx["entity_id"].map(dt) if dt is not None else pd.Series(pd.NaT if is_dt else np.nan, index=idx.index)
    if is_dt:
        for c in ("event_time", "followup_end"):
            out[c] = as_datetime(out[c])
        death = as_datetime(death)
    e = out["event_time"]
    status = pd.Series("no_event_observed", index=out.index, dtype=object)
    before = e.notna() & (e <= out["index_time"])
    inside = e.notna() & (e > out["index_time"]) & (e <= out["window_end"])
    censored = out["followup_end"].notna() & (out["followup_end"] < out["window_end"])
    if outcome_is_death:
        died_first = pd.Series(False, index=out.index)
    else:
        died_first = death.notna() & (death > out["index_time"]) & (death <= out["window_end"]) & ~inside
    status[censored & ~inside] = "no_event_censored"
    status[died_first] = "competing_death"
    status[inside] = "event"
    status[before] = "ineligible_outcome_before_index"
    out["status"] = status
    out["label_observed"] = np.where(status == "event", 1.0, np.where(status == "no_event_observed", 0.0, np.nan))
    out["label_naive"] = np.where(status.str.startswith("ineligible"), np.nan, (status == "event").astype(float))
    out["followup_known"] = fu is not None
    return out


def kdigo_creatinine_aki(
    creatinine: pd.DataFrame,
    index_times: Union[pd.DataFrame, pd.Series],
    horizon_hours: float = 48.0,
    followup_end=None,
    death_times=None,
    rrt_events: Optional[pd.DataFrame] = None,
    units: str = "mg/dL",
    baseline: str = "landmark_min",
    baseline_lookback_hours: float = 168.0,
    absolute_window_hours: float = 48.0,
    relative_window_hours: float = 168.0,
    relative_reference: str = "rolling_min",
    relative_rise: float = 1.5,
    eligibility_clock: str = "available",
    exclude_baseline_at_or_above: Optional[float] = None,
    rrt_counts_as_aki: bool = True,
) -> pd.DataFrame:
    """Incident acute kidney injury by the KDIGO serum creatinine criteria, with ascertainment status.

    The algorithm, every choice of which is a parameter:

    1. **Baseline.** Creatinine values with clinical time in
       ``[index_time - baseline_lookback_hours, index_time]`` and known by the
       prediction time (``eligibility_clock``). ``baseline="landmark_min"``
       takes their minimum, ``"landmark_first"`` the earliest and
       ``"landmark_last"`` the latest. Instances without a baseline are
       ineligible (``ineligible_no_baseline``).
    2. **Criteria at each value.** A value meets the KDIGO creatinine
       definition when it is at least ``0.3 mg/dL`` (``26.5 umol/L``) above
       the lowest value in the previous ``absolute_window_hours``, or at least
       ``relative_rise`` times the reference value. The reference is the
       lowest value in the previous ``relative_window_hours``
       (``relative_reference="rolling_min"``) or the landmark baseline
       (``"baseline"``).
    3. **Prevalent AKI.** Instances with a qualifying value at or before the
       prediction time are ineligible (``ineligible_prevalent_aki``). With
       ``eligibility_clock="available"`` only values available by the
       prediction time count, so the exclusion uses information a clinician
       had; values drawn before but resulted after the prediction time are
       reported in ``prevalent_detected_late``. ``"event"`` uses clinical time.
    4. **Renal replacement therapy.** ``rrt_events`` (``entity_id``,
       ``event_time``) starting at or before the prediction time make an
       instance ineligible (``ineligible_prevalent_rrt``); starts inside the
       window count as stage 3 AKI when ``rrt_counts_as_aki``.
    5. **Window and ascertainment.** Incident AKI is the first qualifying
       value (by clinical time) in ``(index_time, index_time + horizon_hours]``.
       Non-events are ``no_event_unmeasured`` when no creatinine was measured
       in the window, ``competing_death`` when death came first,
       ``no_event_censored`` when follow-up ended early, and
       ``no_event_observed`` otherwise.
    6. **Optional exclusion** of baselines at or above
       ``exclude_baseline_at_or_above`` (``ineligible_baseline_high``).

    ``creatinine`` holds canonical events (``entity_id``, ``value``,
    ``event_time`` and, ideally, ``available_time``) in the unit given by
    ``units``; it should include values from before the prediction time.

    Returns one row per instance with the baseline, eligibility, status, the
    observed and naive labels, the time, stage and criterion of the first
    AKI value, and counts of creatinine values in the window.
    """
    u = units.strip().lower().replace("µ", "u")
    if u not in _UNITS:
        raise ValueError("units must be 'mg/dL' or 'umol/L'")
    if baseline not in ("landmark_min", "landmark_first", "landmark_last"):
        raise ValueError("baseline must be 'landmark_min', 'landmark_first' or 'landmark_last'")
    if relative_reference not in ("rolling_min", "baseline"):
        raise ValueError("relative_reference must be 'rolling_min' or 'baseline'")
    if eligibility_clock not in ("available", "event"):
        raise ValueError("eligibility_clock must be 'available' or 'event'")
    abs_rise = _UNITS[u]["absolute_rise"]
    stage3_abs = _UNITS[u]["stage3_absolute"]

    idx = _index_frame(index_times)
    is_dt = pd.api.types.is_datetime64_any_dtype(idx["index_time"])
    H = _hours(is_dt, horizon_hours)
    LB = _hours(is_dt, baseline_lookback_hours)
    W_abs = _hours(is_dt, absolute_window_hours)
    W_rel = _hours(is_dt, relative_window_hours)

    cr = creatinine[["entity_id", "value", "event_time"] + (["available_time"] if "available_time" in creatinine.columns else [])].copy()
    cr["value"] = pd.to_numeric(cr["value"], errors="coerce")
    cr = cr.dropna(subset=["value", "event_time"])
    if "available_time" not in cr.columns:
        cr["available_time"] = cr["event_time"]
    cr["available_time"] = cr["available_time"].where(cr["available_time"].notna(), cr["event_time"])
    cr = cr.merge(idx, on="entity_id", how="inner").sort_values(["entity_id", "event_time"], kind="mergesort")

    fu = _as_map(followup_end, "followup_end")
    dt_map = _as_map(death_times, "death_times")
    rrt = None
    if rrt_events is not None:
        rrt = rrt_events[["entity_id", "event_time"]].dropna().merge(idx, on="entity_id", how="inner")

    def to_num(t):
        if is_dt:
            return t.astype("datetime64[ns]").astype("int64").astype(float) / 6e10
        return t.astype(float)

    lb, wa, wr, hz = (x.total_seconds() / 60.0 if is_dt else x for x in (LB, W_abs, W_rel, H))
    rows = []
    groups = {k: g for k, g in cr.groupby("entity_id", sort=False)}
    rrt_groups = {k: g for k, g in rrt.groupby("entity_id", sort=False)} if rrt is not None else {}
    for _, r in idx.iterrows():
        eid, it = r["entity_id"], r["index_time"]
        g = groups.get(eid)
        rec = {"entity_id": eid, "index_time": it}
        it_n = float(to_num(pd.Series([it])).iloc[0]) if pd.notna(it) else np.nan
        if g is None or g.empty or np.isnan(it_n):
            t = v = av = np.array([], dtype=float)
        else:
            t = to_num(g["event_time"]).to_numpy()
            av = to_num(g["available_time"]).to_numpy()
            v = g["value"].to_numpy(float)
        known = av <= it_n if eligibility_clock == "available" else t <= it_n
        base_mask = (t >= it_n - lb) & (t <= it_n) & known
        if base_mask.any():
            bv, bt = v[base_mask], t[base_mask]
            if baseline == "landmark_min":
                base = float(bv.min())
            elif baseline == "landmark_first":
                base = float(bv[np.argmin(bt)])
            else:
                base = float(bv[np.argmax(bt)])
        else:
            base = np.nan
        rec["baseline_creatinine"] = base
        rec["n_baseline_values"] = int(base_mask.sum())

        hit = np.zeros(len(t), dtype=bool)
        crit = np.array([""] * len(t), dtype=object)
        for k in range(len(t)):
            prev_abs = (t < t[k]) & (t >= t[k] - wa)
            if prev_abs.any() and v[k] - v[prev_abs].min() >= abs_rise - 1e-12:
                hit[k], crit[k] = True, "absolute_rise"
                continue
            if relative_reference == "rolling_min":
                prev_rel = (t < t[k]) & (t >= t[k] - wr)
                ref = v[prev_rel].min() if prev_rel.any() else np.nan
            else:
                ref = base if t[k] > it_n else np.nan
            if not np.isnan(ref) and ref > 0 and v[k] >= relative_rise * ref - 1e-12:
                hit[k], crit[k] = True, "relative_rise"
        pre = t <= it_n
        prevalent = bool((hit & pre & known).any())
        late = bool((hit & pre & ~known).any()) if eligibility_clock == "available" else False
        rec["prevalent_aki"] = prevalent
        rec["prevalent_detected_late"] = late

        rr = rrt_groups.get(eid)
        rrt_t = to_num(rr["event_time"]).to_numpy() if rr is not None else np.array([], dtype=float)
        prevalent_rrt = bool((rrt_t <= it_n).any())
        rec["prevalent_rrt"] = prevalent_rrt

        in_win = (t > it_n) & (t <= it_n + hz)
        rec["n_values_in_window"] = int(in_win.sum())
        event_k = np.where(hit & in_win)[0]
        aki_t, aki_stage, aki_crit = np.nan, np.nan, ""
        if len(event_k):
            k0 = event_k[np.argmin(t[event_k])]
            aki_t, aki_crit = t[k0], crit[k0]
            win_vals = v[in_win]
            ratio = win_vals.max() / base if base and not np.isnan(base) and base > 0 else np.nan
            stage = 1
            if not np.isnan(ratio) and ratio >= 2.0:
                stage = 2
            if (not np.isnan(ratio) and ratio >= 3.0) or win_vals.max() >= stage3_abs:
                stage = 3
            aki_stage = stage
        rrt_in = rrt_t[(rrt_t > it_n) & (rrt_t <= it_n + hz)]
        if rrt_counts_as_aki and len(rrt_in) and (np.isnan(aki_t) or rrt_in.min() < aki_t):
            aki_t, aki_stage, aki_crit = float(rrt_in.min()), 3, "rrt_start"
        elif rrt_counts_as_aki and len(rrt_in):
            aki_stage = 3

        if np.isnan(base):
            status = "ineligible_no_baseline"
        elif prevalent:
            status = "ineligible_prevalent_aki"
        elif prevalent_rrt:
            status = "ineligible_prevalent_rrt"
        elif exclude_baseline_at_or_above is not None and base >= exclude_baseline_at_or_above:
            status = "ineligible_baseline_high"
        elif not np.isnan(aki_t):
            status = "event"
        else:
            end = np.nan
            if fu is not None and eid in fu.index and pd.notna(fu.loc[eid]):
                end = float(to_num(pd.Series([fu.loc[eid]])).iloc[0])
            death = np.nan
            if dt_map is not None and eid in dt_map.index and pd.notna(dt_map.loc[eid]):
                death = float(to_num(pd.Series([dt_map.loc[eid]])).iloc[0])
            if not in_win.any():
                status = "no_event_unmeasured"
            elif not np.isnan(death) and it_n < death <= it_n + hz:
                status = "competing_death"
            elif not np.isnan(end) and end < it_n + hz:
                status = "no_event_censored"
            else:
                status = "no_event_observed"
        rec["status"] = status
        rec["eligible"] = not status.startswith("ineligible")
        rec["aki_time_num"] = aki_t
        rec["aki_stage"] = aki_stage
        rec["aki_criterion"] = aki_crit
        rows.append(rec)

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    if is_dt:
        out["aki_time"] = pd.to_datetime(out["aki_time_num"] * 6e10, errors="coerce")
    else:
        out["aki_time"] = out["aki_time_num"]
    out = out.drop(columns=["aki_time_num"])
    out["label_observed"] = np.where(out["status"] == "event", 1.0, np.where(out["status"] == "no_event_observed", 0.0, np.nan))
    out["label_naive"] = np.where(out["eligible"], (out["status"] == "event").astype(float), np.nan)
    out["followup_known"] = fu is not None
    cols = ["entity_id", "index_time", "eligible", "status", "label_observed", "label_naive", "baseline_creatinine",
            "n_baseline_values", "prevalent_aki", "prevalent_detected_late", "prevalent_rrt", "aki_time", "aki_stage",
            "aki_criterion", "n_values_in_window", "followup_known"]
    return out[cols]


def ascertainment_summary(labels: pd.DataFrame, status_column: str = "status") -> pd.DataFrame:
    """Counts and shares of each label status, with the share of eligible instances."""
    s = labels[status_column].astype(str)
    counts = s.value_counts()
    eligible = ~s.str.startswith("ineligible")
    out = pd.DataFrame({"status": counts.index, "n": counts.values})
    out["share_of_all"] = (out["n"] / len(s)).round(4)
    n_el = int(eligible.sum())
    out["share_of_eligible"] = np.where(out["status"].str.startswith("ineligible"), np.nan,
                                        (out["n"] / max(n_el, 1)).round(4))
    order = ["event", "no_event_observed", "no_event_censored", "no_event_unmeasured", "competing_death"]
    out["_o"] = out["status"].map({k: i for i, k in enumerate(order)}).fillna(len(order))
    return out.sort_values(["_o", "status"]).drop(columns="_o").reset_index(drop=True)
