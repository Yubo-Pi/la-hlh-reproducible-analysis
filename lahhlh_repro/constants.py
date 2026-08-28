from __future__ import annotations

BASE_SEED = 2026
OUTER_REPEATS = 10
OUTER_FOLDS = 5
INNER_FOLDS = 3
STABILITY_RESAMPLES = 500
BOOTSTRAP_RESAMPLES = 10_000

C_GRID = (0.03, 0.10, 0.30, 1.00, 3.00)
L1_RATIO_GRID = (0.50, 0.75, 1.00)
PANEL_SIZES = tuple(range(3, 11))

CANDIDATES = (
    "Female", "Age", "ALT", "AST", "LDH", "TB", "Scr", "IL-6", "IL-8",
    "IL-10", "IL-17A", "IL-1RA", "TNF-α", "IFN-γ", "CXCL9", "IL-18", "AST/ALT",
)
CORE6 = ("LDH", "IL-1RA", "TB", "IL-10", "AST/ALT", "TNF-α")
ORGAN3 = ("LDH", "TB", "AST/ALT")
CYTOKINE3 = ("IL-1RA", "IL-10", "TNF-α")
CYTOKINES9 = ("IL-6", "IL-8", "IL-10", "IL-17A", "IL-1RA", "TNF-α", "IFN-γ", "CXCL9", "IL-18")
CSS6 = ("sCD25", "IL-6", "IL-8", "IL-10", "TNF-α", "IFN-γ")

DISPLAY = {
    "Female": "Female sex", "Age": "Age", "ALT": "ALT", "AST": "AST", "LDH": "LDH",
    "TB": "Total bilirubin", "Scr": "Creatinine", "IL-6": "IL-6", "IL-8": "IL-8",
    "IL-10": "IL-10", "IL-17A": "IL-17A", "IL-1RA": "IL-1RA", "TNF-α": "TNF-α",
    "IFN-γ": "IFN-γ", "CXCL9": "CXCL9", "IL-18": "IL-18", "AST/ALT": "AST/ALT",
}

CENTER_LABELS = {
    "北京友谊医院": "Beijing Friendship Hospital",
    "湖南省肿瘤医院": "Hunan Cancer Hospital",
    "浙大一附院": "First Affiliated Hospital of Zhejiang University",
    "同仁医院": "Shanghai Tongren Hospital",
}

COLORS = {
    "navy": "#17365D", "blue": "#2D73B9", "teal": "#0B8F8F", "green": "#2D8A45",
    "orange": "#E68613", "red": "#C9413E", "grey": "#6B7280", "light": "#EEF3F8",
}

# These two study-level counts are required to reproduce the ECOG row in Table 1.
# The reduced source workbook does not contain a patient-level ECOG field.
STUDY_METADATA = {
    "ecog_ge2_case_n": 67,
    "ecog_ge2_control_n": 5,
}
