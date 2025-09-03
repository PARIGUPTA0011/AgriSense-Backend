# import os, json
# import numpy as np
# from concurrent.futures import ThreadPoolExecutor

# from ..config import ART, HF_TOKEN, TWILIO_SID, TWILIO_TOKEN, TWILIO_FROM
# from .io_utils import save_json, timer
# from .lang import transcribe_and_translate, classify_query
# from .embed import get_encoder
# from .gis import summarize_gis, tabular_stats
# from .eo_vlm import eo_labels_for
# from .web_agent import fetch5, summarize

# # ---------- LLM (llama.cpp) ----------
# def _load_llm():
#     try:
#         from llama_cpp import Llama
#     except Exception:
#         return None, "llama-cpp not available"

#     CANDIDATES = [
#         {"repo":"unsloth/gemma-3-270m-it-GGUF", "file":"gemma-3-270m-it-UD-Q5_K_XL.gguf", "needs_token": True},
#         {"repo":"TheBloke/gemma-2-2b-it-GGUF", "file":"gemma-2-2b-it.Q4_K_M.gguf", "needs_token": True},
#         {"repo":"Qwen/Qwen2.5-0.5B-Instruct-GGUF", "file":"qwen2.5-0.5b-instruct-q4_k_m.gguf", "needs_token": False},
#         {"repo":"TinyLlama/TinyLlama-1.1B-Chat-v1.0-GGUF", "file":"TinyLlama-1.1B-Chat-v1.0.Q4_K_M.gguf", "needs_token": False},
#     ]

#     def _try(repo_id, filename, needs_token):
#         kw = dict(repo_id=repo_id, filename=filename, n_ctx=4096, n_threads=os.cpu_count() or 4, n_gpu_layers=0, n_batch=512, verbose=False)
#         if needs_token and HF_TOKEN:
#             kw["hf_token"] = HF_TOKEN
#         from llama_cpp import Llama
#         return Llama.from_pretrained(**kw)

#     last_err = None
#     for c in CANDIDATES:
#         try:
#             if c["needs_token"] and not HF_TOKEN:
#                 continue
#             return _try(c["repo"], c["file"], c["needs_token"]), None
#         except Exception as e:
#             last_err = e
#             continue
#     return None, str(last_err) if last_err else "No model could be loaded"

# _LLM, _LLM_ERR = _load_llm()

# def llm_answer(query: str, bbox, facts: dict | None = None) -> str:
#     if _LLM is None:
#         # conservative fallback text
#         short = []
#         short.append("Use drought-tolerant varieties if rainfall is low;")
#         short.append("maintain field bunds for moisture; adopt drip/sprinkler where possible;")
#         short.append("consult local agri office for seed and soil testing.")
#         return " ".join(short)

#     sys_prompt = "You are a concise farming assistant. Give short, practical answers for Indian farmers."
#     user_prompt = (
#         f"Farmer question: {query}\n"
#         f"AOI bbox: {bbox}\n"
#         f"Known facts: {json.dumps(facts or {}, ensure_ascii=False)}\n"
#         "Answer briefly with clear steps if needed."
#     )
#     out = _LLM.create_chat_completion(
#         messages=[{"role":"system","content":sys_prompt}, {"role":"user","content":user_prompt}],
#         temperature=0.2, max_tokens=256
#     )
#     return out["choices"][0]["message"]["content"].strip()

# # ---------- Core synthesis ----------
# def synthesize_answer(query, bbox):
#     f, chip_eo, slope, d_pts, d_lns, t_chip = summarize_gis(bbox)
#     labels = eo_labels_for(chip_eo)
#     tab = tabular_stats()

#     irrigation = "rainfed" if f["eo_mean"] < 0.55 else "irrigated"
#     slope_ok = f["slope_mean"] <= 12.0
#     near_road = f["dist_line_min_km"] <= 3.0
#     near_point= f["dist_point_min_km"] <= 5.0

#     parts = []
#     parts.append(f"Avg vegetation index ~ {f['eo_mean']:.2f}; mean slope {f['slope_mean']:.1f}°.")
#     parts.append(f"Nearest point {f['dist_point_min_km']:.1f} km; nearest line {f['dist_line_min_km']:.1f} km.")
#     parts.append(f"Farm cover in AOI ~ {f['farm_cover_pct']:.1f}%.")

#     crop = "paddy" if tab["rainfall_mm"] >= 800 else "millets"
#     if not slope_ok: crop = "millets or pulses"
#     parts.append(f"Recommended cropping: {crop} ({irrigation}).")

#     ans = " ".join(parts)
#     conf = float(0.6 + 0.2*(1.0 if slope_ok else 0.0) + 0.2*(1.0 if near_road or near_point else 0.0))
#     return ans, conf, {"facts": f, "labels": labels, "tabular": tab}

# def consensus_pick(a_texts, confs, encoder, tau=0.85):
#     E = encoder.encode(a_texts)
#     sims = {}
#     order = [(0,1),(0,2),(1,2)]
#     for i,j in order:
#         sims[(i,j)] = float(np.dot(E[i], E[j]))
#     (i,j), smax = max(sims.items(), key=lambda kv: kv[1])
#     if smax >= tau:
#         pick = i if confs[i] >= confs[j] else j
#         return a_texts[pick], {"pair":(i,j), "sim":smax, "pick":pick}
#     return None, {"pair":(i,j), "sim":smax, "pick":None}

# def run_agritriad(query_or_audio, bbox, retries=1, tau=0.85, phone=None):
#     enc = get_encoder()
#     q, meta_lang = transcribe_and_translate(query_or_audio, src_lang_hint=None, tgt_lang="en")
#     if not q: q = str(query_or_audio)
#     qtype = classify_query(q)

#     best = None; meta_best = {}
#     bbox_curr = bbox
#     for r in range(retries+1):
#         t = timer()
#         # A1 GIS (and pass facts to LLM)
#         a1_text, a1_conf, a1_meta = synthesize_answer(q, bbox_curr)
#         # A2 LLM
#         a2_text = llm_answer(q, bbox_curr, a1_meta)
#         # A3 Web
#         a3_text = summarize(fetch5(q, bbox_curr))
#         confs = [a1_conf, 0.70, 0.65]
#         final, meta = consensus_pick([a1_text, a2_text, a3_text], confs, enc, tau=tau)
#         elapsed = t()

#         if final is not None:
#             out = {
#                 "query": q, "bbox": bbox_curr, "type": qtype,
#                 "final_answer": final, "consensus": meta,
#                 "A1_GIS": {"text": a1_text, "conf": a1_conf, "meta": a1_meta},
#                 "A2_LLM": {"text": a2_text, "conf": 0.70},
#                 "A3_Web": {"text": a3_text, "conf": 0.65},
#                 "latency_s": elapsed,
#                 "geo_id": f"{abs(hash((q,tuple(bbox_curr),r)))%10**16}"
#             }
#             save_json(out, ART/"agritriad_output.json")
#             # Optional Twilio (explicitly disabled unless creds && phone)
#             if phone and TWILIO_SID and TWILIO_TOKEN and TWILIO_FROM:
#                 try:
#                     from twilio.rest import Client
#                     cli = Client(TWILIO_SID, TWILIO_TOKEN)
#                     cli.messages.create(body=final, from_=TWILIO_FROM, to=phone)
#                 except Exception:
#                     pass
#             return out

#         # Refine bbox (expand 25%)
#         cx = (bbox_curr[0]+bbox_curr[2])/2; cy=(bbox_curr[1]+bbox_curr[3])/2
#         sx = (bbox_curr[2]-bbox_curr[0])*1.25/2; sy=(bbox_curr[3]-bbox_curr[1])*1.25/2
#         bbox_curr = [cx-sx, cy-sy, cx+sx, cy+sy]

#     # Fallback (rare)
#     out = {
#         "query": q, "bbox": bbox, "type": qtype,
#         "final_answer": f"Uncertain: {a1_text} | {a2_text} | {a3_text}",
#         "consensus": meta, "latency_s": elapsed
#     }
#     save_json(out, ART/"agritriad_output.json")
#     return out

# app/pipeline/orchestrator.py
import os, json
import numpy as np

from app.config import ART, HF_TOKEN, TWILIO_SID, TWILIO_TOKEN, TWILIO_FROM
from .io_utils import save_json, timer
from .lang import transcribe_and_translate, classify_query
from .embed import get_encoder
from .gis import summarize_gis, tabular_stats
from .eo_vlm import eo_labels_for
from .web_agent import fetch5, summarize

# ---------- LLM (llama.cpp) ----------
def _load_llm():
    try:
        from llama_cpp import Llama
    except Exception:
        return None, "llama-cpp not available"

    CANDIDATES = [
        {"repo":"unsloth/gemma-3-270m-it-GGUF", "file":"gemma-3-270m-it-UD-Q5_K_XL.gguf", "needs_token": True},
        {"repo":"TheBloke/gemma-2-2b-it-GGUF", "file":"gemma-2-2b-it.Q4_K_M.gguf", "needs_token": True},
        {"repo":"Qwen/Qwen2.5-0.5B-Instruct-GGUF", "file":"qwen2.5-0.5b-instruct-q4_k_m.gguf", "needs_token": False},
        {"repo":"TinyLlama/TinyLlama-1.1B-Chat-v1.0-GGUF", "file":"TinyLlama-1.1B-Chat-v1.0.Q4_K_M.gguf", "needs_token": False},
    ]

    def _try(repo_id, filename, needs_token):
        kw = dict(repo_id=repo_id, filename=filename, n_ctx=4096,
                  n_threads=os.cpu_count() or 4, n_gpu_layers=0, n_batch=512, verbose=False)
        if needs_token and HF_TOKEN:
            kw["hf_token"] = HF_TOKEN
        from llama_cpp import Llama
        return Llama.from_pretrained(**kw)

    last_err = None
    for c in CANDIDATES:
        try:
            if c["needs_token"] and not HF_TOKEN:
                continue
            return _try(c["repo"], c["file"], c["needs_token"]), None
        except Exception as e:
            last_err = e
            continue
    return None, str(last_err) if last_err else "No model could be loaded"

_LLM, _LLM_ERR = _load_llm()

def llm_answer(query: str, bbox, facts: dict | None = None) -> str:
    if _LLM is None:
        return ("Use drought-tolerant varieties if rainfall is low; maintain field bunds for moisture; "
                "prefer drip/sprinkler where possible; consult local agri office for seed and soil testing.")
    sys_prompt = "You are a concise farming assistant. Give short, practical answers for Indian farmers."
    user_prompt = (
        f"Farmer question: {query}\n"
        f"AOI bbox: {bbox}\n"
        f"Known facts: {json.dumps(facts or {}, ensure_ascii=False)}\n"
        "Answer briefly with clear steps if needed."
    )
    out = _LLM.create_chat_completion(
        messages=[{"role":"system","content":sys_prompt}, {"role":"user","content":user_prompt}],
        temperature=0.2, max_tokens=256
    )
    return out["choices"][0]["message"]["content"].strip()

# ---------- Core synthesis ----------
def synthesize_answer(query, bbox):
    f, chip_eo, slope, d_pts, d_lns, t_chip = summarize_gis(bbox)
    labels = eo_labels_for(chip_eo)
    tab = tabular_stats()

    irrigation = "rainfed" if f["eo_mean"] < 0.55 else "irrigated"
    slope_ok = f["slope_mean"] <= 12.0
    near_road = f["dist_line_min_km"] <= 3.0
    near_point= f["dist_point_min_km"] <= 5.0

    parts = []
    parts.append(f"Avg vegetation index ~ {f['eo_mean']:.2f}; mean slope {f['slope_mean']:.1f}°.")
    parts.append(f"Nearest point {f['dist_point_min_km']:.1f} km; nearest line {f['dist_line_min_km']:.1f} km.")
    parts.append(f"Farm cover in AOI ~ {f['farm_cover_pct']:.1f}%.")

    crop = "paddy" if tab["rainfall_mm"] >= 800 else "millets"
    if not slope_ok: crop = "millets or pulses"
    parts.append(f"Recommended cropping: {crop} ({irrigation}).")

    ans = " ".join(parts)
    conf = float(0.6 + 0.2*(1.0 if slope_ok else 0.0) + 0.2*(1.0 if near_road or near_point else 0.0))
    return ans, conf, {"facts": f, "labels": labels, "tabular": tab}

def consensus_pick(a_texts, confs, encoder, tau=0.85):
    E = encoder.encode(a_texts)
    sims = {}
    order = [(0,1),(0,2),(1,2)]
    for i,j in order:
        sims[(i,j)] = float(np.dot(E[i], E[j]))
    (i,j), smax = max(sims.items(), key=lambda kv: kv[1])
    if smax >= tau:
        pick = i if confs[i] >= confs[j] else j
        return a_texts[pick], {"pair":(i,j), "sim":smax, "pick":pick}
    return None, {"pair":(i,j), "sim":smax, "pick":None}

def run_agritriad(query_or_audio, bbox, retries=1, tau=0.85, phone=None):
    enc = get_encoder()

    # defaults so fallback always has keys
    a1_text = ""
    a1_conf = 0.0
    a1_meta = {"facts": {}, "labels": {}, "tabular": {}}
    a2_text = ""
    a3_text = ""
    meta = {"pair": [0,1], "sim": 0.0, "pick": None}
    elapsed = 0.0

    # 1) language pipeline
    q, _ = transcribe_and_translate(query_or_audio, src_lang_hint=None, tgt_lang="en")
    if not q: q = str(query_or_audio)
    qtype = classify_query(q)

    bbox_curr = bbox
    for r in range(retries+1):
        t = timer()
        # A1 GIS
        a1_text, a1_conf, a1_meta = synthesize_answer(q, bbox_curr)
        # A2 LLM
        a2_text = llm_answer(q, bbox_curr, a1_meta)
        # A3 Web
        a3_text = summarize(fetch5(q, bbox_curr))

        confs = [a1_conf, 0.70, 0.65]
        final, meta = consensus_pick([a1_text, a2_text, a3_text], confs, enc, tau=tau)
        elapsed = t()

        if final is not None:
            out = {
                "query": q,
                "bbox": bbox_curr,
                "type": qtype,
                "final_answer": final,
                "consensus": meta,
                "A1_GIS": {"text": a1_text, "conf": a1_conf, "meta": a1_meta},
                "A2_LLM": {"text": a2_text, "conf": 0.70},
                "A3_Web": {"text": a3_text, "conf": 0.65},
                "latency_s": elapsed,
                "geo_id": f"{abs(hash((q,tuple(bbox_curr),r)))%10**16}"
            }
            save_json(out, ART/"agritriad_output.json")

            # Optional SMS (only if creds + phone)
            if phone and TWILIO_SID and TWILIO_TOKEN and TWILIO_FROM:
                try:
                    from twilio.rest import Client
                    cli = Client(TWILIO_SID, TWILIO_TOKEN)
                    cli.messages.create(body=final, from_=TWILIO_FROM, to=phone)
                except Exception:
                    pass
            return out

        # refine bbox (expand 25%)
        cx = (bbox_curr[0]+bbox_curr[2])/2; cy=(bbox_curr[1]+bbox_curr[3])/2
        sx = (bbox_curr[2]-bbox_curr[0])*1.25/2; sy=(bbox_curr[3]-bbox_curr[1])*1.25/2
        bbox_curr = [cx-sx, cy-sy, cx+sx, cy+sy]

    # ---- Fallback: still return ALL required keys
    fallback_final = (a1_text or a2_text or a3_text or "No answer generated.")
    final_answer = (
        f"Uncertain: {a1_text} | {a2_text} | {a3_text}"
        if (a1_text and a2_text and a3_text) else fallback_final
    )
    out = {
        "query": q,
        "bbox": bbox,
        "type": qtype,
        "final_answer": final_answer,
        "consensus": meta,
        "A1_GIS": {"text": a1_text or "", "conf": float(a1_conf or 0.0), "meta": a1_meta or {"facts":{}, "labels":{}, "tabular":{}}},
        "A2_LLM": {"text": a2_text or "", "conf": 0.70},
        "A3_Web": {"text": a3_text or "", "conf": 0.65},
        "latency_s": float(elapsed or 0.0),
        "geo_id": f"{abs(hash((q,tuple(bbox),-1)))%10**16}"
    }
    save_json(out, ART/"agritriad_output.json")
    return out
