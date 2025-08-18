# from fastapi import FastAPI, HTTPException
# from fastapi.responses import JSONResponse, FileResponse
# from pathlib import Path

# from .config import ROOT, DATA, RAST, VECT, TAB, ART, DEFAULT_BBOX, DEFAULT_RES_DEG
# from .models import InitRequest, RunRequest, RunResponse
# from .pipeline.io_utils import ensure_dirs
# from .pipeline.gis import generate_synthetic
# from .pipeline.eo_vlm import build_vlm
# from .pipeline.orchestrator import run_agritriad

# app = FastAPI(
#     title="AgriTriad Backend",
#     version="1.0.1",
#     description="GIS + EO encoder + Web agent + LLM consensus API"
# )

# @app.on_event("startup")
# def _startup():
#     ensure_dirs()

# @app.get("/health")
# def health():
#     return {"status":"ok", "root": str(ROOT)}

# @app.post("/init")
# def init(req: InitRequest):
#     if req.regenerate or not (RAST/"eo.tif").exists():
#         generate_synthetic(req.bbox, req.res_deg)
#     build_vlm(n_samples=256, out_dim=128)
#     return {"ok": True, "data_paths": {
#         "eo": str(RAST/"eo.tif"),
#         "dem": str(RAST/"dem.tif"),
#         "points": str(VECT/"points.geojson"),
#         "lines": str(VECT/"lines.geojson"),
#         "polygons": str(VECT/"polygons.geojson"),
#         "tabular": str(TAB/"district_stats.csv"),
#         "artifacts": str(ART),
#     }}

# def _fill_defaults(out: dict) -> dict:
#     # Ensure required keys always exist
#     out.setdefault("A1_GIS", {"text": "", "conf": 0.0, "meta": {"facts":{}, "labels":{}, "tabular":{}}})
#     out.setdefault("A2_LLM", {"text": "", "conf": 0.70})
#     out.setdefault("A3_Web", {"text": "", "conf": 0.65})
#     out.setdefault("geo_id", "")
#     return out

# @app.post(
#     "/run",
#     response_model=RunResponse,
#     responses={
#         200: {
#             "description": "Run completed",
#             "content": {
#                 "application/json": {
#                     "example": {
#                         "query": "Suggest crops and irrigation for this area and tell nearest facilities",
#                         "bbox": [75.0, 23.5, 76.0, 24.5],
#                         "type": "GIS",
#                         "final_answer": "Avg vegetation index ~ 0.52; mean slope 8.1°. Nearest point 1.2 km; nearest line 2.8 km. Farm cover in AOI ~ 23.4%. Recommended cropping: millets (rainfed).",
#                         "consensus": {"pair": [0,1], "sim": 0.91, "pick": 0},
#                         "A1_GIS": {"text": "…", "conf": 0.8, "meta": {"facts": {}, "labels": {}, "tabular": {}}},
#                         "A2_LLM": {"text": "…", "conf": 0.7},
#                         "A3_Web": {"text": "…", "conf": 0.65},
#                         "latency_s": 1.23,
#                         "geo_id": "1234567890123456"
#                     }
#                 }
#             }
#         }
#     }
# )
# def run(req: RunRequest):
#     bbox = req.bbox or DEFAULT_BBOX
#     if not (RAST/"eo.tif").exists() or not (RAST/"dem.tif").exists():
#         generate_synthetic(bbox, DEFAULT_RES_DEG)
#         build_vlm(n_samples=128, out_dim=128)

#     out = run_agritriad(
#         query_or_audio=req.query,
#         bbox=bbox,
#         retries=req.retries,
#         tau=req.tau,
#         phone=req.phone
#     )
#     out = _fill_defaults(out)
#     return out

# @app.get("/artifacts/agritriad_output.json")
# def get_last_output():
#     p = ART / "agritriad_output.json"
#     if not p.exists():
#         raise HTTPException(404, "No artifact yet, run /run first.")
#     return FileResponse(str(p), media_type="application/json", filename="agritriad_output.json")

# app/main.py
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware  # ✅ CORS middleware import

from .config import ROOT, RAST, VECT, TAB, ART, DEFAULT_BBOX, DEFAULT_RES_DEG
from .models import InitRequest, RunRequest, RunResponse, BrowserAgentRequest, BrowserAgentResponse
from .pipeline.io_utils import ensure_dirs
from .pipeline.gis import generate_synthetic
from .pipeline.eo_vlm import build_vlm
from .pipeline.orchestrator import run_agritriad
from .pipeline.browser_agent import run_parallel_search, collect_summaries
from .pipeline.llm_agent import generate_answer

app = FastAPI(
    title="AgriTriad Backend",
    version="1.1.0",
    description="GIS + EO encoder + Web agent + LLM consensus API with Playwright browser agent"
)

# ✅ Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # you can restrict to specific domains like ["http://localhost:3000"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
def _startup():
    ensure_dirs()

@app.get("/health")
def health():
    return {"status": "ok", "root": str(ROOT)}

@app.post("/init")
def init(req: InitRequest):
    if req.regenerate or not (RAST / "eo.tif").exists():
        generate_synthetic(req.bbox, req.res_deg)
    build_vlm(n_samples=256, out_dim=128)
    return {"ok": True, "data_paths": {
        "eo": str(RAST / "eo.tif"),
        "dem": str(RAST / "dem.tif"),
        "points": str(VECT / "points.geojson"),
        "lines": str(VECT / "lines.geojson"),
        "polygons": str(VECT / "polygons.geojson"),
        "tabular": str(TAB / "district_stats.csv"),
        "artifacts": str(ART),
    }}

def _fill_defaults(out: dict) -> dict:
    out.setdefault("A1_GIS", {"text": "", "conf": 0.0, "meta": {"facts": {}, "labels": {}, "tabular": {}}})
    out.setdefault("A2_LLM", {"text": "", "conf": 0.70})
    out.setdefault("A3_Web", {"text": "", "conf": 0.65})
    out.setdefault("geo_id", "")
    return out

@app.post(
    "/run",
    response_model=RunResponse,
    responses={
        200: {
            "description": "Run completed",
            "content": {
                "application/json": {
                    "example": {
                        "query": "Suggest crops and irrigation for this area and tell nearest facilities",
                        "bbox": [75.0, 23.5, 76.0, 24.5],
                        "type": "GIS",
                        "final_answer": "Avg vegetation index ~ 0.52; mean slope 8.1°. Nearest point 1.2 km; nearest line 2.8 km. Farm cover in AOI ~ 23.4%. Recommended cropping: millets (rainfed).",
                        "consensus": {"pair": [0, 1], "sim": 0.91, "pick": 0},
                        "A1_GIS": {"text": "…", "conf": 0.8, "meta": {"facts": {}, "labels": {}, "tabular": {}}},
                        "A2_LLM": {"text": "…", "conf": 0.7},
                        "A3_Web": {"text": "…", "conf": 0.65},
                        "latency_s": 1.23,
                        "geo_id": "1234567890123456"
                    }
                }
            }
        }
    }
)
def run(req: RunRequest):
    bbox = req.bbox or DEFAULT_BBOX
    if not (RAST / "eo.tif").exists() or not (RAST / "dem.tif").exists():
        generate_synthetic(bbox, DEFAULT_RES_DEG)
        build_vlm(n_samples=128, out_dim=128)

    out = run_agritriad(
        query_or_audio=req.query,
        bbox=bbox,
        retries=req.retries,
        tau=req.tau,
        phone=req.phone
    )
    out = _fill_defaults(out)
    return out

@app.post(
    "/browser-agent/run",
    response_model=BrowserAgentResponse,
    responses={
        200: {
            "description": "Parallel browser search + summaries + LLM answer",
            "content": {
                "application/json": {
                    "example": {
                        "query": "Mera gehu ke khet me keede lag gaye hain, kya dawa lagau?",
                        "used_playwright": True,
                        "browsers": ["chromium", "firefox", "webkit"],
                        "links": ["https://example.com/a", "https://example.com/b"],
                        "summaries": [
                            {"url": "https://example.com/a", "text": "..."},
                            {"url": "https://example.com/b", "text": "..."}
                        ],
                        "answer": "Sabse pehle pest pehchan… neem-based spray 2–3 ml/L…"
                    }
                }
            }
        }
    }
)
def browser_agent_run(req: BrowserAgentRequest):
    # Step 1: search links
    links, used_pw = run_parallel_search(
        query=req.query,
        browsers=req.browsers,
        per_browser_links=req.per_browser_links,
        headless=req.headless
    )

    # Step 2: fetch & summarize pages
    summaries_kv = collect_summaries(
        urls=links,
        max_pages=req.max_pages,
        skip_domains=req.skip_domains
    )

    # Step 3: LLM synthesis
    contexts = [s["text"] for s in summaries_kv]
    answer = generate_answer(contexts, req.query)

    return {
        "query": req.query,
        "used_playwright": used_pw,
        "browsers": req.browsers,
        "links": links,
        "summaries": summaries_kv,
        "answer": answer
    }

@app.get("/artifacts/agritriad_output.json")
def get_last_output():
    p = ART / "agritriad_output.json"
    if not p.exists():
        raise HTTPException(404, "No artifact yet, run /run first.")
    return FileResponse(str(p), media_type="application/json", filename="agritriad_output.json")
