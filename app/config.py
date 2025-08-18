from pathlib import Path
import os

ROOT = Path(os.getenv("AGRI_ROOT") or Path.cwd() / "agritriad").resolve()
DATA = ROOT / "data"
RAST = DATA / "rasters"
VECT = DATA / "vectors"
TAB  = DATA / "tabular"
ART  = ROOT / "artifacts"

for p in (ROOT, DATA, RAST, VECT, TAB, ART):
    p.mkdir(parents=True, exist_ok=True)

DEFAULT_BBOX = [75.0, 23.5, 76.0, 24.5]
DEFAULT_RES_DEG = 0.005

HF_TOKEN = os.getenv("HUGGINGFACE_TOKEN", "")
TWILIO_SID = os.getenv("TWILIO_SID", "")
TWILIO_TOKEN = os.getenv("TWILIO_TOKEN", "")
TWILIO_FROM = os.getenv("TWILIO_FROM", "")
