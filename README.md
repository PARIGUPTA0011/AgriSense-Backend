# AgriTriad FastAPI Backend (no Docker)

Implements the Kaggle notebook as a production-ish API:
- Synthetic rasters/vectors/tabular generator
- GIS features & distances
- Tiny PCA image encoder + EO_CLIP-style scorer
- Sentence embeddings with fallback to TF-IDF
- Web-agent summary (5 engines, lightweight scraping)
- Optional local LLM via llama.cpp (+HF token for gated models)
- Consensus & final answer synthesis

## Quickstart
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn app.main:app --reload
