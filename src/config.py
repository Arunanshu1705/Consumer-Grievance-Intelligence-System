"""Project configuration, paths, and strict data-leakage guardrails."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
PLOTS_DIR = REPORTS_DIR / "plots"

# Local Parquet paths
TRAIN_PATH = DATASET_DIR / "train_complaints.parquet"
VAL_PATH = DATASET_DIR / "val_complaints.parquet"
TEST_PATH = DATASET_DIR / "test_complaints.parquet"
RULES_PATH = DATASET_DIR / "response_time_rules.parquet"
DATA_DICT_PATH = DATASET_DIR / "DATA_DICTIONARY.md"
DATASET_README_PATH = DATASET_DIR / "DATASET_README.md"

# Manifest URL (same public download manifest as dataset/read_dataset.py)
DEFAULT_MANIFEST_URL = (
    "https://app.ideascore.online/api/public/downloads/m/"
    "eyJvIjoicGFuaWl0IiwiZiI6ImRzOmRsXzIyOGY0NGM1NzY5MyIsInAiOiJmZWVkIiwiZSI6MTc5ODIyMTY3NSwicyI6ImRzbTphcHBsX2JhYmNiYWExZDQwMTpvZGlzaGEtZW5lcmd5LWlubm92YXRpb24taGFja2F0aG9uLTIwMjc6ZGxfMjI4ZjQ0YzU3NjkzOjAifQ."
    "LJD428W2XRFuy8no3NiZS6_3tuEjnhcno8ZyCFsk6p0"
)

# Remote manifest path -> local filename mapping
MANIFEST_FILE_MAP = {
    "statement_6/train/complaints.parquet": TRAIN_PATH,
    "statement_6/val/complaints.parquet": VAL_PATH,
    "statement_6/test/complaints.parquet": TEST_PATH,
    "statement_6/reference/response_time_rules.parquet": RULES_PATH,
    "statement_6/DATA_DICTIONARY.md": DATA_DICT_PATH,
    "statement_6/README.md": DATASET_README_PATH,
}

# Strictly allowed intake features (the only predictive columns present in test)
ALLOWED_INTAKE_FEATURES = [
    "source",
    "complaint_date",
    "complaint_time",
    "circle_name",
    "division_name",
    "sub_division_name",
    "section_name",
    "segment_rural_urban",
    "category",
]

# Columns strictly forbidden as model inputs to prevent data leakage
FORBIDDEN_FEATURE_COLUMNS = [
    "complaint_id",
    "complaint_type",
    "complaint_sub_type",
    "complaint_status",
    "completion_by_date",
    "completion_time",
    "office_that_resolved_it",
]

# Targets
TARGET_COMPLAINT_TYPE = "complaint_type"
TARGET_OFFICE = "office_that_resolved_it"
EMERGENCY_CLASS = "Emergency"

# Expected categorical columns (raw intake)
RAW_CATEGORICAL_FEATURES = [
    "source",
    "circle_name",
    "division_name",
    "sub_division_name",
    "section_name",
    "segment_rural_urban",
    "category",
]

# Reproducibility
RANDOM_STATE = 42
