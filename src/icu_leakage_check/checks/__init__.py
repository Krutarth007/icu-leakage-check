"""All built-in checks, in the order they run by default."""

from .base import CHECK_REGISTRY, Check, register
from .cohort import CohortSelectionCheck, LabelAscertainmentCheck
from .content import FeatureDominanceCheck, HindsightFeatureCheck, MissingnessProxyCheck, OutcomeProxyCheck
from .pipeline import (
    DECLARATION_ITEMS,
    DeclarationsCheck,
    FeatureSelectionCheck,
    ModelSelectionCheck,
    PreprocessingFitCheck,
    SyntheticSampleCheck,
    ThresholdSelectionCheck,
)
from .split import DuplicateRecordCheck, EntityOverlapCheck, SiteOverlapCheck, TemporalOrderCheck
from .temporal import EligibilityTimingCheck, EventTimingCheck, OutcomeTimingCheck, TruncationInvarianceCheck

DEFAULT_CHECKS = [
    # split integrity
    EntityOverlapCheck,
    SiteOverlapCheck,
    DuplicateRecordCheck,
    TemporalOrderCheck,
    # timing and event sequence
    EventTimingCheck,
    TruncationInvarianceCheck,
    # feature content and hindsight
    HindsightFeatureCheck,
    OutcomeProxyCheck,
    FeatureDominanceCheck,
    MissingnessProxyCheck,
    # cohort and label definition
    OutcomeTimingCheck,
    EligibilityTimingCheck,
    CohortSelectionCheck,
    LabelAscertainmentCheck,
    # pipeline and evaluation
    PreprocessingFitCheck,
    FeatureSelectionCheck,
    SyntheticSampleCheck,
    ModelSelectionCheck,
    ThresholdSelectionCheck,
    DeclarationsCheck,
]


def list_checks():
    """Every default check with its family, the leakage types it covers, its evidence basis and inputs."""
    import pandas as pd

    return pd.DataFrame(
        [
            {
                "check_id": c.check_id,
                "family": c.family,
                "leakage_type": c.leakage_type,
                "covers": ", ".join(c.covers),
                "basis": c.basis,
                "inputs": "; ".join(c.inputs),
                "title": c.title,
                "description": c.description,
            }
            for c in DEFAULT_CHECKS
        ]
    )


__all__ = [
    "CHECK_REGISTRY",
    "Check",
    "CohortSelectionCheck",
    "DECLARATION_ITEMS",
    "DEFAULT_CHECKS",
    "DeclarationsCheck",
    "DuplicateRecordCheck",
    "EligibilityTimingCheck",
    "EntityOverlapCheck",
    "EventTimingCheck",
    "FeatureDominanceCheck",
    "FeatureSelectionCheck",
    "HindsightFeatureCheck",
    "LabelAscertainmentCheck",
    "MissingnessProxyCheck",
    "ModelSelectionCheck",
    "OutcomeProxyCheck",
    "OutcomeTimingCheck",
    "PreprocessingFitCheck",
    "SiteOverlapCheck",
    "SyntheticSampleCheck",
    "TemporalOrderCheck",
    "ThresholdSelectionCheck",
    "TruncationInvarianceCheck",
    "list_checks",
    "register",
]
