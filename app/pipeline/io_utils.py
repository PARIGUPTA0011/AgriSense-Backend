from pathlib import Path
import json, time
from ..config import ROOT, DATA, RAST, VECT, TAB, ART

def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)

def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def timer():
    t0 = time.time()
    return lambda: time.time() - t0

def ensure_dirs():
    for p in (ROOT, DATA, RAST, VECT, TAB, ART):
        p.mkdir(parents=True, exist_ok=True)
