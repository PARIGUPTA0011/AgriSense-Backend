import os
import sys
from flask import Flask, request
from twilio.twiml.messaging_response import MessagingResponse

# Make sure project root is on sys.path (works as module or script)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from app.pipeline import orchestrator  # keep your original import

app = Flask(__name__)

# A safe default bbox (degrees) – big enough to guarantee H,W >= 2 for res=0.005
# ~0.2° x 0.2° ≈ 22km x 22km, adjust to your preferred default region
DEFAULT_BBOX = [
    float(os.getenv("DEFAULT_MINX", 76.9)),
    float(os.getenv("DEFAULT_MINY", 28.4)),
    float(os.getenv("DEFAULT_MAXX", 77.1)),
    float(os.getenv("DEFAULT_MAXY", 28.6)),
]

MIN_SPAN = 0.1  # degrees; with res=0.005 this gives >= 4 pixels on each axis


def ensure_bbox_span(bbox, min_span=MIN_SPAN):
    """Ensure bbox has at least min_span in both axes and correct ordering."""
    minx, miny, maxx, maxy = bbox
    if maxx < minx:
        minx, maxx = maxx, minx
    if maxy < miny:
        miny, maxy = maxy, miny
    span_x = maxx - minx
    span_y = maxy - miny
    if span_x < min_span:
        pad = (min_span - span_x) / 2.0
        minx -= pad
        maxx += pad
    if span_y < min_span:
        pad = (min_span - span_y) / 2.0
        miny -= pad
        maxy += pad
    return [minx, miny, maxx, maxy]


def expand_bbox(bbox, scale=1.5):
    """Expand bbox around its center by a scale factor."""
    minx, miny, maxx, maxy = bbox
    cx = (minx + maxx) / 2.0
    cy = (miny + maxy) / 2.0
    sx = (maxx - minx) * scale / 2.0
    sy = (maxy - miny) * scale / 2.0
    # If incoming bbox was degenerate (0 span), give it some initial size
    if sx == 0:
        sx = MIN_SPAN / 2.0
    if sy == 0:
        sy = MIN_SPAN / 2.0
    return [cx - sx, cy - sy, cx + sx, cy + sy]


@app.route("/whatsapp", methods=["POST"])
def whatsapp_reply():
    incoming_msg = (request.values.get("Body") or "").strip()

    # For now, we don’t parse location from text; use a safe default bbox.
    bbox = ensure_bbox_span(DEFAULT_BBOX)

    resp = MessagingResponse()
    try:
        # First attempt with safe bbox (also ensures orchestrator's own retry can help)
        result = orchestrator.run_agritriad(incoming_msg, bbox, retries=1, tau=0.85, phone=None)
        answer = (result.get("final_answer") or "").strip()
        if not answer:
            raise ValueError("Empty answer from orchestrator")

        resp.message(answer)
        return str(resp)

    except Exception as e:
        # If the error was the small-gradient issue, try one more time with a bigger bbox
        err_msg = str(e)
        print("Error in orchestrator (first attempt):", err_msg)

        if "Shape of array too small to calculate a numerical gradient" in err_msg:
            try:
                big_bbox = ensure_bbox_span(expand_bbox(bbox, scale=2.0))
                result = orchestrator.run_agritriad(incoming_msg, big_bbox, retries=1, tau=0.85, phone=None)
                answer = (result.get("final_answer") or "").strip()
                if answer:
                    resp.message(answer)
                    return str(resp)
            except Exception as e2:
                print("Error in orchestrator (second attempt):", e2)

        # Final graceful fallback (never crash the webhook)
        resp.message("⚠️ Maaf kijiye, is area ke GIS data mein dikkat aa rahi hai. Kripya thoda bada ilaqa batayein ya fir doosra sawaal poochhein.")
        return str(resp)


if __name__ == "__main__":
    # Run locally on port 5000
    app.run(host="0.0.0.0", port=5000, debug=True)
