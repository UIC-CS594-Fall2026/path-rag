from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"
DB_DIR = ROOT / "db"
RESULTS_DIR = ROOT / "results"

def grouped_path(split):
    return DATA_DIR / f"grouped_{split}.json"

def description_bank_path(split):
    return DATA_DIR / f"description_bank_{split}.json"

HF_DATASET = "flaviagiammarino/path-vqa"
PLIP_MODEL = "vinid/plip"
EMBED_DIM = 512

TOP_K = 1
FUSION_ALPHA = 0.7
ADAPTIVE_YESNO_ALPHA = 0.3
ADAPTIVE_OPEN_ALPHA = 0.8
GATE_THRESHOLD = 0.60
CANDIDATE_K = 30

for d in (DATA_DIR, IMAGES_DIR, DB_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

LLM_MODEL = "llama3.1"
LLM_BASE_URL = "http://localhost:11434/v1"
LLM_API_KEY = "ollama"

EVAL_SAMPLE_SIZE = 100
EVAL_SEED = 0
USE_BERTSCORE = False
EVAL_SPLIT = "validation"