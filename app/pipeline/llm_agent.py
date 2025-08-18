# app/pipeline/llm_agent.py
from typing import List
import os
from huggingface_hub import InferenceClient

# Prefer HF_TOKEN but also support envs used elsewhere
HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN") or os.getenv("HF_API_TOKEN")
_MODEL_NAME = "HuggingFaceH4/zephyr-7b-beta"

_client = None
def _get_client():
    global _client
    if _client is None and HF_TOKEN:
        try:
            _client = InferenceClient(token=HF_TOKEN)
        except Exception:
            _client = None
    return _client

def _fallback_hinglish_answer(user_question: str) -> str:
    return (
        "Practical steps (Hinglish):\n"
        "1) Pest pehchaan: patte ulat-kar dekho (sucking pests, armyworm, aphids). "
        "Agar identity clear nahi, local agri office ya KVK se confirm karo.\n"
        "2) IPM: yellow sticky traps (20/acre), light trap raat ko; neem-based spray (Azadirachtin 1500 ppm) 2–3 ml/L pani me.\n"
        "3) Chemical (agar zyada nuksaan): label ke mutabik wheat ke liye approved insecticide use karo "
        "(e.g., Lambda-cyhalothrin 5% EC ~0.5 ml/L ya Imidacloprid 17.8 SL 0.3 ml/L). Hamesha label/PHI follow karo.\n"
        "4) Safety: gloves/mask pehno; subah/shaam spray; phool-wale time me spray na karein; "
        "paani, bacche, pashuon se door rakho.\n"
        "5) Repeat after 7–10 din agar zarurat ho. Soil & leaf test se long-term health improve karo."
    )

def generate_answer(context_list: List[str], user_question: str, max_new_tokens: int = 300) -> str:
    """
    Generate a farmer-friendly answer in Hindi/English.
    Tries HF Hosted first; if reply is weak/empty, fall back to a strong template.
    """
    context = "\n".join(context_list or [])
    client = _get_client()

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful agricultural assistant for Indian farmers. "
                "Always answer in simple Hinglish (Hindi + easy English). "
                "Be specific, practical, and safe. If web context is weak, still give actionable IPM steps."
            ),
        },
        {
            "role": "user",
            "content": f"""Web context (may be empty):
{context}

Question: {user_question}

Give a concise, step-by-step, farmer-friendly answer. Include:
- Pest identification tips
- IPM (non-chemical) options
- Chemical options with typical labels/doses (generic names), with safety
- When to repeat or stop
""",
        },
    ]

    if client:
        try:
            response = client.chat_completion(
                model=_MODEL_NAME,
                messages=messages,
                max_tokens=max_new_tokens,
                temperature=0.5,
                top_p=0.9,
            )
            text = response.choices[0].message["content"]
            # If model returns something generic/short, use fallback
            if not text or len(text.strip()) < 80:
                return _fallback_hinglish_answer(user_question)
            return text
        except Exception:
            pass

    # No HF client → local fallback
    try:
        from .orchestrator import llm_answer
        text = llm_answer(query=user_question, bbox=[], facts={"web_context": context_list})
        if not text or len(text.strip()) < 80:
            return _fallback_hinglish_answer(user_question)
        return text
    except Exception:
        return _fallback_hinglish_answer(user_question)
