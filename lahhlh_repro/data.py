from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import CANDIDATES, CENTER_LABELS


BASE_COLUMNS = (
    "group", "center", "sex", "age", "diagnosis_to_treatment_days", "pathology_group",
    "stage_grade", "allo_hsct", "survival_status", "survival_months", "death_cause",
    "response_2wk", "remission_duration_months",
)

HEADER_MAP = {
    "发热": "fever", "Tmax": "tmax", "噬血现象": "hemophagocytosis", "脾大": "splenomegaly",
    "WBC（10^9/L）": "wbc", "GR（10^9/L）": "gr", "HGB（g/L）": "hgb",
    "PLT（10^9/L）": "plt", "ALT（U/L）": "alt", "AST（U/L）": "ast", "LDH（U/L）": "ldh",
    "TB（umol/L）": "tb", "Scr（umol/L）": "scr", "甘油三酯（mmol/L）": "triglycerides",
    "铁蛋白（ng/ml）": "ferritin", "Fib（mg/L）": "fibrinogen", "NK细胞活性（%）": "nk_activity",
    "sCD25（pg/ml）": "scd25", "IL-6（pg/ml）": "il6", "IL-8（pg/ml）": "il8",
    "IL-10（pg/ml）": "il10", "IL-17A（pg/ml）": "il17a", "IL-1RA（pg/ml）": "il1ra",
    "TNF-a（pg/ml）": "tnfa", "IFN-r（pg/ml）": "ifng", "CXCL9（pg/ml）": "cxcl9",
    "IL-18（pg/ml）": "il18",
}

FEATURE_COLUMN = {
    "Age": "age", "ALT": "dx_alt", "AST": "dx_ast", "LDH": "dx_ldh", "TB": "dx_tb",
    "Scr": "dx_scr", "IL-6": "dx_il6", "IL-8": "dx_il8", "IL-10": "dx_il10",
    "IL-17A": "dx_il17a", "IL-1RA": "dx_il1ra", "TNF-α": "dx_tnfa",
    "IFN-γ": "dx_ifng", "CXCL9": "dx_cxcl9", "IL-18": "dx_il18",
}


def _slug(text: str) -> str:
    text = text.strip().lower().replace("（", "(").replace("）", ")")
    text = re.sub(r"[^0-9a-zA-Z_\u4e00-\u9fff]+", "_", text)
    return text.strip("_") or "unnamed"


def parse_numeric(value, left_half: bool = False) -> float:
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.number)):
        return float(value)
    text = str(value).strip().replace("＜", "<").replace("＞", ">").replace(",", "")
    match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)
    if not match:
        return np.nan
    number = float(match.group())
    return number / 2.0 if left_half and text.startswith("<") else number


def numeric_series(series: pd.Series, left_half: bool = False) -> pd.Series:
    return series.map(lambda value: parse_numeric(value, left_half=left_half)).astype(float)


def censor_direction(value) -> str:
    if pd.isna(value):
        return "missing"
    text = str(value).strip().replace("＜", "<").replace("＞", ">")
    if text.startswith("<"):
        return "left"
    if text.startswith(">"):
        return "right"
    return "observed"


def load_source(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    raw = pd.read_excel(path, sheet_name="Sheet1", header=None)
    if raw.shape[1] != 119:
        raise ValueError(f"Expected 119 columns in the reduced source workbook, found {raw.shape[1]}")
    sub = ["" if pd.isna(x) else str(x).strip() for x in raw.iloc[1]]
    frame = raw.iloc[2:].dropna(how="all").reset_index(drop=True).copy()
    names: list[str] = []
    for index in range(frame.shape[1]):
        if index < len(BASE_COLUMNS):
            names.append(BASE_COLUMNS[index])
        else:
            prefix = "dx_" if index < 66 else "wk2_"
            names.append(prefix + HEADER_MAP.get(sub[index], _slug(sub[index])))
    seen: dict[str, int] = {}
    unique = []
    for name in names:
        seen[name] = seen.get(name, 0) + 1
        unique.append(name if seen[name] == 1 else f"{name}_{seen[name]}")
    frame.columns = unique
    frame.insert(0, "study_id", [f"MC-{i + 1:03d}" for i in range(len(frame))])
    frame["y"] = frame["group"].astype(str).str.strip().eq("LAHS").astype(int)
    frame["center_en"] = frame["center"].map(CENTER_LABELS).fillna(frame["center"])
    frame["subtype"] = frame["pathology_group"].map({
        "B细胞淋巴瘤": "B-cell", "T/NK细胞淋巴瘤": "T/NK-cell", "T细胞淋巴瘤": "T/NK-cell",
        "霍奇金淋巴瘤": "Hodgkin",
    })
    stage = frame["stage_grade"].astype(str)
    frame["lpd_background"] = (
        stage.str.contains("LPD", case=False, regex=False)
        | (frame["subtype"].eq("T/NK-cell") & stage.str.contains("CAEBV底子", regex=False) & ~stage.str.contains("？", regex=False))
    )
    frame["female"] = frame["sex"].astype(str).str.strip().eq("女").astype(float)
    frame["stage_iii_iv"] = stage.str.contains(r"(?:III(?:S)?|IV(?:B)?)期", regex=True).astype(float)
    frame["ipi"] = stage.str.extract(r"(?:aa)?IPI\s*(?:评分|评|分)?\s*(\d+)", flags=re.I, expand=False).astype(float)
    if len(frame) != 89 or int(frame.y.sum()) != 75 or int((1 - frame.y).sum()) != 14:
        raise ValueError("Cohort invariant failed: expected 89 patients (75 LA-HLH, 14 controls)")
    if pd.crosstab(frame.lpd_background, frame.y).loc[True].to_dict() != {0: 5, 1: 4}:
        raise ValueError("LPD definition invariant failed: expected 4 LA-HLH and 5 controls")
    return frame


def feature_matrix(frame: pd.DataFrame, left_half: bool = False) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    for feature in CANDIDATES:
        if feature == "Female":
            out[feature] = frame["female"].astype(float)
        elif feature == "AST/ALT":
            out[feature] = numeric_series(frame["dx_ast"], left_half) / numeric_series(frame["dx_alt"], left_half).replace(0, np.nan)
        else:
            out[feature] = numeric_series(frame[FEATURE_COLUMN[feature]], left_half)
    return out.astype(float)


def week2_feature_matrix(frame: pd.DataFrame, left_half: bool = False) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    for feature in CANDIDATES:
        if feature == "Female":
            out[feature] = frame["female"].astype(float)
        elif feature == "Age":
            out[feature] = numeric_series(frame["age"])
        elif feature == "AST/ALT":
            out[feature] = numeric_series(frame["wk2_ast"], left_half) / numeric_series(frame["wk2_alt"], left_half).replace(0, np.nan)
        else:
            source = FEATURE_COLUMN[feature]
            column = "wk2_" + source.removeprefix("dx_") if source.startswith("dx_") else source
            out[feature] = numeric_series(frame[column], left_half)
    return out.astype(float)


def assay_censoring(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature in ("IL-6", "IL-8", "IL-10", "IL-17A", "IL-1RA", "TNF-α", "IFN-γ", "CXCL9", "IL-18"):
        column = FEATURE_COLUMN[feature]
        directions = frame[column].map(censor_direction)
        rows.append({
            "Variable": feature,
            "Observed n": int((directions == "observed").sum()),
            "Left-censored n": int((directions == "left").sum()),
            "Right-censored n": int((directions == "right").sum()),
            "Missing n": int((directions == "missing").sum()),
        })
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class StudyData:
    frame: pd.DataFrame
    X: pd.DataFrame
    X_lod_half: pd.DataFrame

    @property
    def y(self) -> np.ndarray:
        return self.frame.y.to_numpy(dtype=int)

    @property
    def ids(self) -> np.ndarray:
        return self.frame.study_id.to_numpy(dtype=str)


def load_study(path: str | Path) -> StudyData:
    frame = load_source(path)
    return StudyData(frame=frame, X=feature_matrix(frame), X_lod_half=feature_matrix(frame, left_half=True))
