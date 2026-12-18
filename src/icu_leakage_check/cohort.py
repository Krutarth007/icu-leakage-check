"""Cohort flow with the information time of every criterion.

Each step of a cohort definition is recorded with *when its information is
known*. Steps that use information from after the prediction time select
patients by their future and are reported as leakage; steps that restrict
the cohort to instances whose outcome was later recorded are reported
separately, because they change the evaluated population without being
knowable at the prediction time. The resulting table is the usual cohort flow
table with one extra column that a reader can check.

Example::

    flow = CohortFlow(stays, id_column="stay_id", patient_column="subject_id")
    flow.step("Aged 18 years or older", stays["age"] >= 18, information="baseline")
    flow.step("In the ICU and alive 24 h after admission",
              (stays["icu_los_h"] >= 24) & ~(stays["death_h"] <= 24), information="at_prediction")
    flow.step("Hospital discharge status recorded", stays["discharge_status"].notna(),
              information="outcome_completeness", applies_to=["mortality"])
    cohort = flow.cohort
    flow.table()
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

INFORMATION = {
    "baseline": "known at or before the start of the stay",
    "at_prediction": "known at the prediction time",
    "administrative": "data management (for example removing test records or duplicates)",
    "outcome_completeness": "restricts to instances whose outcome was recorded later",
    "after_prediction": "uses information from after the prediction time",
}


@dataclass
class CohortStep:
    name: str
    information: str
    rows_before: int
    rows_after: int
    patients_before: Optional[int]
    patients_after: Optional[int]
    applies_to: List[str] = field(default_factory=list)
    note: str = ""

    @property
    def excluded(self) -> int:
        return self.rows_before - self.rows_after

    @property
    def known_at_prediction(self) -> bool:
        return self.information in ("baseline", "at_prediction", "administrative")


class CohortFlow:
    """Record a cohort definition step by step, with the information time of each criterion."""

    def __init__(self, population: pd.DataFrame, id_column: Optional[str] = None, patient_column: Optional[str] = None,
                 name: str = "All records"):
        self._data = population.reset_index(drop=True)
        self._orig_index = population.index
        self.id_column = id_column
        self.patient_column = patient_column
        self._keep = pd.Series(True, index=self._data.index)
        self.steps: List[CohortStep] = []
        self._step_masks: List[pd.Series] = []
        self.start_name = name
        self._start_rows = len(self._data)
        self._start_patients = self._patients(self._keep)

    def _patients(self, keep: pd.Series) -> Optional[int]:
        if not self.patient_column:
            return None
        return int(self._data.loc[keep, self.patient_column].nunique())

    def _as_mask(self, condition) -> pd.Series:
        if callable(condition):
            condition = condition(self._data)
        if isinstance(condition, pd.Series):
            if condition.index.equals(self._orig_index):
                m = pd.Series(condition.to_numpy(), index=self._data.index)
            elif len(condition) == len(self._data):
                m = pd.Series(condition.to_numpy(), index=self._data.index)
            else:
                raise ValueError("condition must align with the population rows")
        else:
            arr = np.asarray(condition)
            if len(arr) != len(self._data):
                raise ValueError("condition must have one entry per population row")
            m = pd.Series(arr, index=self._data.index)
        return m.fillna(False).astype(bool)

    def step(self, name: str, keep: Union[pd.Series, np.ndarray, Callable], information: str,
             applies_to: Sequence[str] = (), note: str = "") -> "CohortFlow":
        """Keep rows where ``keep`` is True. ``information`` is one of :data:`INFORMATION`."""
        if information not in INFORMATION:
            raise ValueError(f"information must be one of {sorted(INFORMATION)}")
        before = self._keep.copy()
        mask = self._as_mask(keep)
        self._step_masks.append(mask)
        self._keep = before & mask
        self.steps.append(CohortStep(
            name=name, information=information,
            rows_before=int(before.sum()), rows_after=int(self._keep.sum()),
            patients_before=self._patients(before), patients_after=self._patients(self._keep),
            applies_to=list(applies_to), note=note,
        ))
        return self

    @property
    def mask(self) -> pd.Series:
        """Boolean mask over the original population rows."""
        return pd.Series(self._keep.to_numpy(), index=self._orig_index)

    @property
    def cohort(self) -> pd.DataFrame:
        return self._data.loc[self._keep].copy()

    def cohort_for(self, outcome: str) -> pd.DataFrame:
        """The cohort for one outcome: steps whose ``applies_to`` excludes it are not applied."""
        return self._data.loc[self.mask_for(outcome).to_numpy()].copy()

    def mask_for(self, outcome: str) -> pd.Series:
        """Mask for one outcome: steps whose ``applies_to`` names other outcomes only are skipped."""
        keep = pd.Series(True, index=self._data.index)
        for st, m in zip(self.steps, self._step_masks):
            if st.applies_to and outcome not in st.applies_to:
                continue
            keep &= m
        return pd.Series(keep.to_numpy(), index=self._orig_index)

    def table(self) -> pd.DataFrame:
        """Cohort flow table with the information time of each criterion."""
        rows = [{"step": self.start_name, "information": "", "known_at_prediction": "", "applies_to": "",
                 "rows": self._start_rows, "patients": self._start_patients, "excluded": 0, "note": ""}]
        for s in self.steps:
            rows.append({
                "step": s.name, "information": s.information,
                "known_at_prediction": "yes" if s.known_at_prediction else "no",
                "applies_to": ", ".join(s.applies_to) or "all outcomes",
                "rows": s.rows_after, "patients": s.patients_after, "excluded": s.excluded, "note": s.note,
            })
        df = pd.DataFrame(rows)
        if self.patient_column is None:
            df = df.drop(columns="patients")
        return df

    def problems(self) -> List[CohortStep]:
        return [s for s in self.steps if not s.known_at_prediction and s.excluded > 0]

