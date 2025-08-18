import requests, concurrent.futures, re
from bs4 import BeautifulSoup
import tldextract

HEADERS = {"User-Agent":"Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Safari/537.36"}

ENGINES = [
    lambda q: f"https://duckduckgo.com/html/?q={requests.utils.quote(q)}",
    lambda q: f"https://lite.bing.com/search?q={requests.utils.quote(q)}",
    lambda q: f"https://html.duckduckgo.com/html/?q={requests.utils.quote(q)}",
    lambda q: f"https://search.brave.com/search?q={requests.utils.quote(q)}",
    lambda q: f"https://www.ecosia.org/search?q={requests.utils.quote(q)}",
]

def fetch_engine(url, timeout=6):
    try:
        r = requests.get(url, headers=HEADERS, timeout=timeout)
        if r.status_code != 200: return ""
        soup = BeautifulSoup(r.text, "html.parser")
        text = soup.get_text(separator=" ")
        text = re.sub(r"\s+", " ", text)
        return text[:5000]
    except Exception:
        return ""

def fetch5(query, bbox, timeout=6):
    q = f"{query} agriculture India bbox {bbox}"
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(fetch_engine, eng(q), timeout) for eng in ENGINES]
        texts = [f.result() for f in futs]
    return [t for t in texts if t]

def summarize(texts, max_len=600):
    if not texts: return "No reliable web evidence found."
    blob = " ".join(texts)
    sents = re.split(r"(?<=[.!?])\s+", blob)
    sents = [s for s in sents if 40 <= len(s) <= 220][:50]
    if not sents: sents = texts[:5]
    return " ".join(sents[:5])[:max_len]
