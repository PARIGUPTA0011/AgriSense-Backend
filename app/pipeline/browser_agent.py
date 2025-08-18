# app/pipeline/browser_agent.py
from typing import List, Tuple, Dict
import re
import time
import requests
from bs4 import BeautifulSoup
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlparse, parse_qs, unquote, urlunparse
import tldextract

# Browsers to search in parallel (Playwright)
BROWSERS = ["chromium", "firefox", "webkit"]

# Domains we don't want to summarize
_SKIP_DOMAINS = {
    "bing.com", "go.microsoft.com", "microsoft.com",
    "youtube.com", "youtu.be", "twitter.com", "x.com",
    "linkedin.com", "facebook.com", "instagram.com"
}

def _playwright_available() -> bool:
    try:
        import playwright  # noqa: F401
        return True
    except Exception:
        return False

def _decode_bing_ck(url: str) -> str:
    """
    Bing sometimes returns /ck/a? ... &u=<encoded_target>
    Extract and decode the 'u' param if present.
    """
    try:
        pu = urlparse(url)
        if pu.netloc.endswith("bing.com") and pu.path.startswith("/ck/"):
            q = parse_qs(pu.query)
            if "u" in q and q["u"]:
                target = q["u"][0]
                # double-unquote in case it's nested
                target = unquote(unquote(target))
                if target.startswith("http"):
                    return target
    except Exception:
        pass
    return url

def _follow_redirects(url: str, timeout: float = 8.0) -> str:
    """
    Resolve shorteners/redirects to a final URL.
    HEAD first (fast), fallback to GET if HEAD is blocked.
    """
    try:
        h = requests.head(url, allow_redirects=True, timeout=timeout,
                          headers={"User-Agent": "Mozilla/5.0"})
        final = h.url or url
        if final.startswith("http"):
            return final
    except Exception:
        pass
    try:
        g = requests.get(url, allow_redirects=True, timeout=timeout,
                         headers={"User-Agent": "Mozilla/5.0"})
        final = g.url or url
        if final.startswith("http"):
            return final
    except Exception:
        pass
    return url

def _normalize_url(u: str) -> str:
    """
    Clean query cruft like utm_*; keep scheme/host/path.
    """
    try:
        pu = urlparse(u)
        if pu.scheme not in ("http", "https"):
            return u
        # Drop query & fragment for stability
        return urlunparse((pu.scheme, pu.netloc, pu.path, "", "", ""))
    except Exception:
        return u

def _is_skipped(url: str, extra_skips: List[str] | None = None) -> bool:
    extra_skips = set(extra_skips or [])
    try:
        pu = urlparse(url)
        host = pu.netloc.lower()
        td = tldextract.extract(host)  # subdomain, domain, suffix
        root = f"{td.domain}.{td.suffix}" if td.suffix else td.domain
        # Skip mail.* or tracking-like hosts
        if td.subdomain and td.subdomain.startswith("mail"):
            return True
        if root in _SKIP_DOMAINS or root in extra_skips:
            return True
        # also skip if any substring matches (user-supplied patterns like "bing.com")
        if any(sk in host for sk in extra_skips):
            return True
    except Exception:
        pass
    return False

def search_in_browser(browser_name: str, query: str, per_browser_links: int = 5, headless: bool = True) -> List[str]:
    """
    Uses Playwright to open Bing and scrape top result links.
    """
    from playwright.sync_api import sync_playwright
    links: List[str] = []
    with sync_playwright() as p:
        browser_type = getattr(p, browser_name)
        browser = browser_type.launch(headless=headless, args=["--start-maximized"])
        page = browser.new_page()
        page.set_viewport_size({"width": 1280, "height": 800})

        # Best-effort stealth tweak
        try:
            page.add_init_script("() => { Object.defineProperty(navigator, 'webdriver', {get: () => undefined}) }")
        except Exception:
            pass

        url = f"https://www.bing.com/search?q={requests.utils.quote(query)}"
        page.goto(url, timeout=20000)
        page.wait_for_selector("li.b_algo h2 a, ol#b_results h2 a", timeout=10000)

        anchors = page.query_selector_all("li.b_algo h2 a, ol#b_results h2 a")
        for a in anchors[:per_browser_links]:
            href = a.get_attribute("href")
            if href:
                links.append(href)

        browser.close()
    return links

def _fallback_http_search(query: str, max_results: int = 10) -> List[str]:
    """
    Fallback if Playwright or browsers are unavailable.
    Simple HTTP GET to Bing HTML and parse links.
    """
    try:
        url = f"https://www.bing.com/search?q={requests.utils.quote(query)}"
        resp = requests.get(url, timeout=12, headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(resp.text, "html.parser")
        anchors = soup.select("li.b_algo h2 a, ol#b_results h2 a")
        links = []
        for a in anchors:
            href = a.get("href")
            if href and href.startswith("http"):
                links.append(href)
        return links[:max_results]
    except Exception:
        return []

def run_parallel_search(query: str, browsers: List[str] = None, per_browser_links: int = 5, headless: bool = True) -> Tuple[List[str], bool]:
    """
    Returns (links, used_playwright)
    """
    browsers = browsers or BROWSERS
    if _playwright_available():
        raw_links: List[str] = []
        with ThreadPoolExecutor(max_workers=len(browsers)) as ex:
            futs = [ex.submit(search_in_browser, b, query, per_browser_links, headless) for b in browsers]
            for f in as_completed(futs):
                try:
                    raw_links.extend(f.result())
                except Exception:
                    continue
        # Clean/resolve bing tracking
        cleaned = []
        for u in raw_links:
            u = _decode_bing_ck(u)
            u = _follow_redirects(u)
            u = _normalize_url(u)
            if u not in cleaned:
                cleaned.append(u)
        return cleaned, True
    else:
        # HTTP fallback
        raw = _fallback_http_search(query, max_results=per_browser_links * len(browsers or []))
        cleaned = []
        for u in raw:
            u = _decode_bing_ck(u)
            u = _follow_redirects(u)
            u = _normalize_url(u)
            if u not in cleaned:
                cleaned.append(u)
        return cleaned, False

def fetch_page_text(url: str) -> str:
    try:
        resp = requests.get(url, timeout=12, headers={"User-Agent":"Mozilla/5.0"})
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script","style","noscript","header","footer","nav","aside","form"]):
            tag.decompose()
        # kill cookie banners
        for sel in ["#cookie-banner", ".cookie", "[role='dialog']"]:
            for t in soup.select(sel):
                t.decompose()
        paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        text = " ".join(p for p in paragraphs if p)
        return text[:2000]
    except Exception:
        return ""

def collect_summaries(urls: List[str], max_pages: int = 10, skip_domains: List[str] | None = None) -> List[Dict[str, str]]:
    summaries: List[Dict[str, str]] = []
    skip_domains = skip_domains or []
    for u in urls:
        if _is_skipped(u, skip_domains):
            continue
        if len(summaries) >= max_pages:
            break
        txt = fetch_page_text(u)
        if txt and len(txt) > 50:
            summaries.append({"url": u, "text": txt[:1200]})
    return summaries
