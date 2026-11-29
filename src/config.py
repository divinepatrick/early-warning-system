from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "student-mat.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

PASS_MARK = 10
RANDOM_STATE = 42

STAGES = {
    1: {"name": "Stage 1 - Start of term (no grades)", "drop": ["G1", "G2", "G3"]},
2: {"name": "Stage 2 - After first period (G1)", "drop": ["G2", "G3"]},
3: {"name": "Stage 3 - After second period (G1+G2)", "drop": ["G3"]},
}

TIERS = [(0.70, "High"), (0.40, "Medium"), (0.0, "Low")]

def tier(p):
    for cut, label in TIERS:
        if p >= cut:
            return label
    return "Low"