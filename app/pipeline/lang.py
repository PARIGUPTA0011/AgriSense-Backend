from typing import Optional
import re

def whisper_transcribe(audio_or_text: Optional[str], src_lang_hint=None) -> str:
    # Passthrough for plain text or if no audio is provided
    if audio_or_text is None:
        return ""
    if isinstance(audio_or_text, str) and not re.search(r"\.(wav|mp3|m4a|flac)$", audio_or_text, re.I):
        return audio_or_text
    try:
        from faster_whisper import WhisperModel
        model = WhisperModel("small", compute_type="int8")
        segments, _ = model.transcribe(audio_or_text, language=src_lang_hint)
        return " ".join([s.text for s in segments])
    except Exception:
        return ""  # Silent fallback

def bhashini_translate(text: str, src: Optional[str], tgt: str="en") -> str:
    # Stub: return unchanged
    return text or ""

def transcribe_and_translate(inp, src_lang_hint=None, tgt_lang="en"):
    text_native = whisper_transcribe(inp, src_lang_hint)
    text_en = bhashini_translate(text_native or str(inp), src=src_lang_hint, tgt=tgt_lang)
    return text_en, {"src_lang": src_lang_hint, "len": len(text_en)}

GIS_KEYWORDS = {"distance","near","area","rainfall","soil","road","well","market","mandi",
                "slope","line","polygon","point","vector","raster","farm"}
def classify_query(q: str) -> str:
    toks = set(q.lower().split())
    return "GIS" if len(GIS_KEYWORDS & toks) > 0 else "GENERAL"
