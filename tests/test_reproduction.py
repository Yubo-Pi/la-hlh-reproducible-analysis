import os
from pathlib import Path

import numpy as np
import pytest

from lahhlh_repro.analyses import (
    bedside_rules,
    cytokine_storm_score,
    locked_longitudinal,
    predictive_values,
    validation_sample_sizes,
)
from lahhlh_repro.constants import CORE6
from lahhlh_repro.data import assay_censoring, load_study
from lahhlh_repro.modeling import fit_locked_model


DATA = Path(os.environ.get(
    "LAHLH_DATA",
    Path(__file__).resolve().parents[1] / "data" / "multicenter_cytokine_source_data.xls",
))


@pytest.fixture(scope="module")
def study():
    if not DATA.exists():
        pytest.skip(f"Source workbook not found: {DATA}")
    return load_study(DATA)


def test_cohort_invariants(study):
    assert len(study.frame) == 89
    assert study.y.sum() == 75
    assert (~study.frame.lpd_background).sum() == 80
    assert study.frame.groupby("center").y.agg(["sum", "count"]).to_dict("index") == {
        "北京友谊医院": {"sum": 61, "count": 72},
        "同仁医院": {"sum": 4, "count": 5},
        "浙大一附院": {"sum": 4, "count": 5},
        "湖南省肿瘤医院": {"sum": 6, "count": 7},
    }


def test_assay_censoring(study):
    table = assay_censoring(study.frame).set_index("Variable")
    assert table.loc["IL-17A", "Left-censored n"] == 48
    assert table.loc["IL-6", "Left-censored n"] == 14
    assert table.loc["CXCL9", "Missing n"] == 25


def test_locked_model_exact(study):
    _, _, table, meta = fit_locked_model(study.X, study.y, CORE6)
    assert np.allclose(table["Coefficient"], [2.6595, 2.0275, 1.9037, 1.4737, 1.7787, 1.5735], atol=6e-5)
    assert meta["raw_intercept"] == pytest.approx(1.186906, abs=6e-7)
    assert meta["calibration_intercept"] == pytest.approx(-1.139399, abs=6e-7)
    assert meta["calibration_slope"] == pytest.approx(3.101951, abs=6e-7)


def test_css_and_bedside_rules(study):
    css, summary = cytokine_storm_score(study.frame, 200)
    assert summary["complete_n"] == 84
    assert summary["case_median"] == pytest.approx(1.052793, abs=1e-6)
    assert summary["control_median"] == pytest.approx(-3.248705, abs=1e-6)
    rules = bedside_rules(study.frame, css).set_index(["Rule", "Group"])
    assert rules.loc[("Rule A", "LA-HLH"), "Rule-positive n"] == 7
    assert rules.loc[("Rule A", "Control"), "Rule-positive n"] == 0
    assert rules.loc[("Rule B", "LA-HLH"), "Rule-positive n"] == 73
    assert rules.loc[("Rule B", "Control"), "Rule-positive n"] == 1
    assert rules.loc[("Rule C", "LA-HLH"), "Rule-positive n"] == 0
    assert rules.loc[("Rule C", "Control"), "Rule-positive n"] == 6


def test_locked_longitudinal(study):
    fitted, recalibrator, _, _ = fit_locked_model(study.X, study.y, CORE6)
    _, summary = locked_longitudinal(study.frame, fitted, recalibrator)
    assert summary["complete_paired_n"] == 7
    assert summary["diagnosis_median_probability"] == pytest.approx(.999, abs=.001)
    assert summary["week2_median_probability"] == pytest.approx(.125, abs=.001)
    assert summary["patients_with_decline"] == 6
    assert summary["paired_wilcoxon_p"] == pytest.approx(.015625)


def test_planning_and_prevalence_calculations():
    sizes = validation_sample_sizes()
    assert sizes["Required n"].tolist() == [35, 62, 139, 97, 171, 385]
    assert sizes["Target n after 15% incomplete-data allowance"].tolist() == [41, 73, 163, 113, 201, 452]

    values = predictive_values(.923, .964)
    assert np.allclose(values["PPV"], [.865042, .944729, .974657], atol=5e-7)
    assert np.allclose(values["NPV"], [.980422, .949442, .893006], atol=5e-7)
