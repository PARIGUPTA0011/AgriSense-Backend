# from pydantic import BaseModel, Field, ConfigDict
# from typing import List, Optional, Any, Dict

# class InitRequest(BaseModel):
#     bbox: List[float] = Field(default=[75.0, 23.5, 76.0, 24.5], min_items=4, max_items=4)
#     res_deg: float = 0.005
#     regenerate: bool = False
#     model_config = ConfigDict(json_schema_extra={
#         "example": {"bbox":[75.0,23.5,76.0,24.5],"res_deg":0.005,"regenerate":True}
#     })

# class RunRequest(BaseModel):
#     query: str = Field(examples=["Suggest crops and irrigation for this area and tell nearest facilities"])
#     bbox: Optional[List[float]] = Field(default=None, min_items=4, max_items=4)
#     retries: int = 1
#     tau: float = 0.85
#     phone: Optional[str] = None
#     model_config = ConfigDict(json_schema_extra={
#         "example": {
#             "query":"Suggest crops and irrigation for this area and tell nearest facilities",
#             "bbox":[75.0,23.5,76.0,24.5],
#             "retries":1,
#             "tau":0.85
#         }
#     })

# class RunResponse(BaseModel):
#     query: str
#     bbox: List[float]
#     type: str
#     final_answer: str
#     consensus: Dict[str, Any]
#     A1_GIS: Dict[str, Any]
#     A2_LLM: Dict[str, Any]
#     A3_Web: Dict[str, Any]
#     latency_s: float
#     geo_id: str
#     model_config = ConfigDict(json_schema_extra={
#         "example": {
#             "query": "Suggest crops and irrigation for this area and tell nearest facilities",
#             "bbox": [75.0, 23.5, 76.0, 24.5],
#             "type": "GIS",
#             "final_answer": "Avg vegetation index ~ 0.52; mean slope 8.1°. Nearest point 1.2 km; nearest line 2.8 km. Farm cover in AOI ~ 23.4%. Recommended cropping: millets (rainfed).",
#             "consensus": {"pair":[0,1],"sim":0.91,"pick":0},
#             "A1_GIS": {"text":"…","conf":0.8,"meta":{"facts":{},"labels":{},"tabular":{}}},
#             "A2_LLM": {"text":"…","conf":0.7},
#             "A3_Web": {"text":"…","conf":0.65},
#             "latency_s": 1.23,
#             "geo_id": "1234567890123456"
#         }
#     })


# app/models.py
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional, Any, Dict

class InitRequest(BaseModel):
    bbox: List[float] = Field(default=[75.0, 23.5, 76.0, 24.5], min_items=4, max_items=4)
    res_deg: float = 0.005
    regenerate: bool = False
    model_config = ConfigDict(json_schema_extra={
        "example": {"bbox":[75.0,23.5,76.0,24.5],"res_deg":0.005,"regenerate":True}
    })

class RunRequest(BaseModel):
    query: str = Field(examples=["Suggest crops and irrigation for this area and tell nearest facilities"])
    bbox: Optional[List[float]] = Field(default=None, min_items=4, max_items=4)
    retries: int = 1
    tau: float = 0.85
    phone: Optional[str] = None
    model_config = ConfigDict(json_schema_extra={
        "example": {
            "query":"Suggest crops and irrigation for this area and tell nearest facilities",
            "bbox":[75.0,23.5,76.0,24.5],
            "retries":1,
            "tau":0.85
        }
    })

class RunResponse(BaseModel):
    query: str
    bbox: List[float]
    type: str
    final_answer: str
    consensus: Dict[str, Any]
    A1_GIS: Dict[str, Any]
    A2_LLM: Dict[str, Any]
    A3_Web: Dict[str, Any]
    latency_s: float
    geo_id: str
    model_config = ConfigDict(json_schema_extra={
        "example": {
            "query": "Suggest crops and irrigation for this area and tell nearest facilities",
            "bbox": [75.0, 23.5, 76.0, 24.5],
            "type": "GIS",
            "final_answer": "Avg vegetation index ~ 0.52; mean slope 8.1°. Nearest point 1.2 km; nearest line 2.8 km. Farm cover in AOI ~ 23.4%. Recommended cropping: millets (rainfed).",
            "consensus": {"pair":[0,1],"sim":0.91,"pick":0},
            "A1_GIS": {"text":"…","conf":0.8,"meta":{"facts":{},"labels":{},"tabular":{}}},
            "A2_LLM": {"text":"…","conf":0.7},
            "A3_Web": {"text":"…","conf":0.65},
            "latency_s": 1.23,
            "geo_id": "1234567890123456"
        }
    })

# ---------- Browser Agent ----------

class BrowserAgentRequest(BaseModel):
    query: str = Field(examples=["Mera gehu ke khet me keede lag gaye hain, kya dawa lagau?"])
    per_browser_links: int = 5
    headless: bool = True                          # use True in Python, not 'true'
    max_pages: int = 10
    skip_domains: List[str] = Field(default_factory=lambda: ["youtube.com","youtu.be","bing.com"])
    browsers: List[str] = Field(default_factory=lambda: ["chromium","firefox","webkit"])
    model_config = ConfigDict(json_schema_extra={
        "example": {
            "query": "Mera gehu ke khet me keede lag gaye hain, kya dawa lagau?",
            "per_browser_links": 5,
            "headless": True,                      # <-- fixed
            "max_pages": 8,
            "skip_domains": ["youtube.com","x.com"],
            "browsers": ["chromium","firefox","webkit"]
        }
    })

class BrowserSummary(BaseModel):
    url: str
    text: str

class BrowserAgentResponse(BaseModel):
    query: str
    used_playwright: bool
    browsers: List[str]
    links: List[str]
    summaries: List[BrowserSummary]
    answer: str
    model_config = ConfigDict(json_schema_extra={
        "example": {
            "query": "Mera gehu ke khet me keede lag gaye hain, kya dawa lagau?",
            "used_playwright": True,
            "browsers": ["chromium","firefox","webkit"],
            "links": ["https://example.com/a","https://example.com/b"],
            "summaries": [{"url":"https://example.com/a","text":"..."},{"url":"https://example.com/b","text":"..."}],
            "answer": "Sabse pehle pest pehchan… neem-based spray 2–3 ml/L…"
        }
    })
