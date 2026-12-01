"""All mutable application state stays under the selected project directory."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("CAREERFIT_HOME", Path(__file__).resolve().parents[1]))
DATA = ROOT / "data"
MODELS = ROOT / "models"
RUNTIME = ROOT / "runtime"
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
HF_CACHE = ROOT / ".cache" / "huggingface"
os.environ.setdefault("HF_HOME", str(HF_CACHE))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MLFLOW_ENABLE_TELEMETRY", "false")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
LABELS = ["No Fit", "Potential Fit", "Good Fit"]
SEED = 42
