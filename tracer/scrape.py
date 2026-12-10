"""Direct web scraping: httpx -> (Wayback fallback) -> optional Playwright render.

Everything CPU-heavy (Trafilatura, HTML / JSON-LD parsing, PDF text) runs in worker threads, so a run keeps
many downloads in flight instead of parsing one page at a time on the event loop. Each page yields:

  text   main article text (Trafilatura; boilerplate and reader comments removed), up to TRACER_PAGE_CHARS
  title  headline
  links  outbound links from the article body (citation chains)
  meta   published / modified date, author, site name, canonical URL, language, and every schema.org
         ClaimReview block on the page (fact-check rating, the claim reviewed, who made it, when, and where
         it appeared). Fact-checkers embed ClaimReview for Google, so this gives ratings and claim dates
         without the Google Fact Check API key.

PDFs (court filings, agency reports, papers) are read with pypdf when it is installed.
Parsed pages are cached in memory and in tracer.cache, so a repeat run skips the download.
"""
import asyncio
import html
import json
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

from . import cache, config
from .classify import UTC, parse_iso

try:
    import trafilatura
except ImportError:  # pragma: no cover
    trafilatura = None
try:
    from bs4 import BeautifulSoup
except ImportError:  # pragma: no cover
    BeautifulSoup = None
try:
    import lxml  # noqa: F401  (5-10x faster than html.parser for BeautifulSoup)
    _BS_PARSER = "lxml"
except ImportError:  # pragma: no cover
    _BS_PARSER = "html.parser"
try:
    from googlenewsdecoder import gnews_decoder_async
except ImportError:  # pragma: no cover
    gnews_decoder_async = None
try:
    import pypdf
except ImportError:  # pragma: no cover
    pypdf = None

PAGE_CHARS = int(os.getenv("TRACER_PAGE_CHARS", "20000"))  # long articles: the relevant passage is often deep
PAGE_TIMEOUT = float(os.getenv("TRACER_PAGE_TIMEOUT", "10"))  # per download; slow sites must not stall a run
MAX_HTML = 1_500_000
PDF_PAGES = int(os.getenv("TRACER_PDF_PAGES", "25"))

_pw_sem = asyncio.Semaphore(2)
_BAD_LINK = ("sharer", "intent/tweet", "/login", "/subscribe", "mailto:", "javascript:")
_WAYBACK = re.compile(r"^https?://web\.archive\.org/web/\d+[a-z_]*/")
_TRACKING = re.compile(r"^(utm_|fbclid$|gclid$|mc_cid$|mc_eid$|ocid$|cmpid$|smid$|ref$|ref_src$|taid$)", re.I)
_redirect_cache: dict[str, str] = {}
_page_cache: dict[str, "Page"] = {}


@dataclass
class Page:
    url: str
    html: str
    text: str
    title: str
    links: list = field(default_factory=list)
    via: str = "live"  # live | wayback | playwright | cache
    meta: dict = field(default_factory=dict)


def canonical_url(u):
    """Drop tracking parameters and fragments so the same article is fetched once."""
    try:
        p = urlparse(u)
    except ValueError:
        return u
    q = [(k, v) for k, v in parse_qsl(p.query, keep_blank_values=True) if not _TRACKING.match(k)]
    return urlunparse((p.scheme, p.netloc.lower(), p.path, p.params, urlencode(q), ""))


# ------------------------------------------------------------------ text
def extract_text(raw, url=None, limit=None):
    limit = limit or PAGE_CHARS
    if raw.startswith("%PDF"):
        return "(PDF document; text extraction not attempted)"
    t = None
    if trafilatura:
        try:
            t = trafilatura.extract(raw, url=url, favor_recall=True, include_comments=False)
        except Exception:
            t = None
    if not t:
        t = re.sub(r"(?is)<(script|style|nav|footer|header|aside).*?</\1>", " ", raw)
        t = html.unescape(re.sub(r"<[^>]+>", " ", t))
    return re.sub(r"\s+", " ", t).strip()[:limit]


def extract_title(raw):
    m = re.search(r"(?is)<title[^>]*>(.*?)</title>", raw)
    return re.sub(r"\s+", " ", html.unescape(m.group(1))).strip()[:200] if m else ""


def _links_from_soup(soup, base):
    for tag in soup(["nav", "footer", "header", "aside", "script", "style", "form"]):
        tag.decompose()
    root = soup.find("article") or soup.find("main") or soup.body or soup
    return _clean_links([a["href"] for a in root.find_all("a", href=True)], base)


def _clean_links(hrefs, base):
    out = []
    for h in hrefs:
        u = _WAYBACK.sub("", urljoin(base, html.unescape(h).split("#")[0]))
        if u.startswith("http") and not any(x in u for x in _BAD_LINK) and u not in out:
            out.append(u)
    return out


def extract_links(raw, base):
    """Outbound links from the main content area (article/main), Wayback rewriting unwrapped."""
    if BeautifulSoup:
        return _links_from_soup(BeautifulSoup(raw, _BS_PARSER), base)
    seg = " ".join(re.findall(r"(?is)<(?:p|li|blockquote|figure)\b.*?</(?:p|li|blockquote|figure)>", raw)) or raw
    return _clean_links([m.group(1) for m in re.finditer(r'(?is)<a\b[^>]*?href=["\']([^"\'#]+)', seg)], base)


# ------------------------------------------------------------------ metadata
_JSONLD = re.compile(r'(?is)<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>')
_META_TAG = re.compile(r"(?is)<meta\b([^>]*)>")
_ATTR = re.compile(r'([\w:.-]+)\s*=\s*(?:"([^"]*)"|\'([^\']*)\')')
_PUBLISHED_KEYS = ("article:published_time", "og:published_time", "datepublished", "article.published",
                   "parsely-pub-date", "sailthru.date", "pubdate", "publishdate", "publish-date", "publish_date",
                   "dc.date.issued", "dc.date", "dcterms.created", "dcterms.date", "citation_publication_date",
                   "citation_date", "originalpublicationdate", "date")
_MODIFIED_KEYS = ("article:modified_time", "og:updated_time", "datemodified", "dcterms.modified", "last-modified")
_AUTHOR_KEYS = ("author", "article:author", "parsely-author", "sailthru.author", "dc.creator", "citation_author")
_ARTICLE_TYPES = {"newsarticle", "article", "reportagenewsarticle", "analysisnewsarticle", "blogposting",
                  "scholarlyarticle", "report", "liveblogposting", "socialmediaposting", "webpage", "claimreview"}


def norm_date(s):
    """Many date spellings -> ISO-8601 UTC string, or None. Rejects implausible values (template dates)."""
    if not s or not isinstance(s, str):
        return None
    s = s.strip()
    d = parse_iso(s)
    if not d:
        m = re.match(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", s) or re.match(r"(\d{4})(\d{2})(\d{2})", s)
        if m:
            try:
                d = datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), tzinfo=UTC)
            except ValueError:
                d = None
    if not d:
        for fmt in ("%B %d, %Y", "%b %d, %Y", "%d %B %Y", "%d %b %Y", "%a, %d %b %Y %H:%M:%S %Z"):
            try:
                d = datetime.strptime(s[:40], fmt).replace(tzinfo=UTC)
                break
            except ValueError:
                pass
    if not d or d.year < 1990 or d > datetime.now(UTC) + timedelta(days=1):
        return None
    return d.astimezone(UTC).isoformat()


def _jsonld_nodes(raw):
    """Every JSON-LD object on the page, flattening lists and @graph containers."""
    for block in _JSONLD.findall(raw)[:20]:
        try:
            data = json.loads(html.unescape(block.strip()), strict=False)
        except ValueError:
            continue
        stack = [data]
        while stack:
            x = stack.pop()
            if isinstance(x, list):
                stack.extend(x)
            elif isinstance(x, dict):
                yield x
                if isinstance(x.get("@graph"), list):
                    stack.extend(x["@graph"])


def _types(d):
    t = d.get("@type")
    return {str(x).lower() for x in (t if isinstance(t, list) else [t]) if x}


def _name(x):
    if isinstance(x, list):
        x = x[0] if x else None
    if isinstance(x, dict):
        return x.get("name") or x.get("alternateName")
    return x if isinstance(x, str) else None


def _urls(x):
    out = []
    for v in (x if isinstance(x, list) else [x]):
        if isinstance(v, str) and v.startswith("http"):
            out.append(v)
        elif isinstance(v, dict):
            u = v.get("url") or v.get("@id")
            if isinstance(u, str) and u.startswith("http"):
                out.append(u)
    return out


def claim_reviews(nodes):
    """schema.org ClaimReview blocks -> [{claim, rating, claimant, claim_date, review_date, appearances}]."""
    out = []
    for d in nodes:
        if "claimreview" not in _types(d):
            continue
        rr = d.get("reviewRating") or {}
        rr = rr[0] if isinstance(rr, list) and rr else rr
        rating = ""
        if isinstance(rr, dict):
            rating = rr.get("alternateName") or rr.get("name") or ""
            if not rating and rr.get("ratingValue") not in (None, ""):
                rating = f"{rr.get('ratingValue')}/{rr.get('bestRating', 5)}"
        item = d.get("itemReviewed") or {}
        item = item[0] if isinstance(item, list) and item else item
        item = item if isinstance(item, dict) else {}
        first = item.get("firstAppearance") if isinstance(item.get("firstAppearance"), dict) else {}
        out.append({
            "claim": str(d.get("claimReviewed") or item.get("name") or "")[:400],
            "rating": str(rating)[:80],
            "claimant": _name(item.get("author")),
            "claim_date": norm_date(item.get("datePublished") or first.get("datePublished")),
            "review_date": norm_date(d.get("datePublished")),
            "appearances": list(dict.fromkeys(_urls(item.get("firstAppearance")) + _urls(item.get("appearance"))))[:10],
        })
    return out


def extract_meta(raw, nodes=None, doc=None):
    """Publication metadata from JSON-LD, <meta> tags, <time>, and Trafilatura's own date detection."""
    nodes = list(_jsonld_nodes(raw)) if nodes is None else nodes
    meta = {}
    for d in nodes:  # JSON-LD of the article itself is the most reliable source
        if not (_types(d) & _ARTICLE_TYPES) or "claimreview" in _types(d):
            continue
        meta.setdefault("published", norm_date(d.get("datePublished") or d.get("dateCreated")))
        meta.setdefault("modified", norm_date(d.get("dateModified")))
        meta.setdefault("author", _name(d.get("author")))
        meta.setdefault("sitename", _name(d.get("publisher")))
        meta.setdefault("headline", d.get("headline") if isinstance(d.get("headline"), str) else None)
    tags = {}
    for attrs in _META_TAG.findall(raw[:300_000]):
        a = {m[0].lower(): m[1] or m[2] for m in _ATTR.findall(attrs)}
        key = (a.get("property") or a.get("name") or a.get("itemprop") or "").lower()
        if key and a.get("content") and key not in tags:
            tags[key] = html.unescape(a["content"]).strip()
    if not meta.get("published"):
        meta["published"] = next((v for v in (norm_date(tags.get(k)) for k in _PUBLISHED_KEYS) if v), None)
    if not meta.get("published"):
        m = re.search(r'(?is)<time\b[^>]*datetime=["\']([^"\']+)', raw[:300_000])
        meta["published"] = norm_date(m.group(1)) if m else None
    if not meta.get("published") and doc is not None and getattr(doc, "date", None):
        meta["published"] = norm_date(doc.date)
        meta["date_source"] = "trafilatura"
    if not meta.get("modified"):
        meta["modified"] = next((v for v in (norm_date(tags.get(k)) for k in _MODIFIED_KEYS) if v), None)
    if not meta.get("author"):
        meta["author"] = next((tags[k] for k in _AUTHOR_KEYS if tags.get(k) and not tags[k].startswith("http")),
                              None) or (getattr(doc, "author", None) if doc is not None else None)
    if not meta.get("sitename"):
        meta["sitename"] = tags.get("og:site_name") or (getattr(doc, "sitename", None) if doc is not None else None)
    m = re.search(r'(?is)<link\b[^>]*rel=["\']canonical["\'][^>]*href=["\']([^"\']+)', raw[:300_000])
    if m:
        meta["canonical"] = html.unescape(m.group(1))
    m = re.search(r'(?is)<html\b[^>]*\blang=["\']([\w-]+)', raw[:5000])
    if m:
        meta["lang"] = m.group(1).lower()
    reviews = claim_reviews(nodes)
    if reviews:
        meta["claim_reviews"] = reviews
    return {k: v for k, v in meta.items() if v}


# ------------------------------------------------------------------ full parse (runs in a worker thread)
def parse_html(raw, url):
    """One pass over a page: text, title, links and metadata."""
    nodes = list(_jsonld_nodes(raw))
    doc, text = None, None
    if trafilatura:
        try:
            # extensive_search=False: only dates the page states in its markup. The default heuristics also
            # guess from dates inside LINKED urls ("/newsroom/2026/09/..."), which corrupts origin timing.
            doc = trafilatura.bare_extraction(raw, url=url, favor_recall=True, include_comments=False,
                                              with_metadata=True,
                                              date_extraction_params={"extensive_search": False,
                                                                      "original_date": True})
            text = getattr(doc, "text", None) if doc is not None else None
        except Exception:
            doc = None
    if not text:
        text = extract_text(raw, url)
    text = re.sub(r"\s+", " ", text or "").strip()[:PAGE_CHARS]
    meta = extract_meta(raw, nodes, doc)
    title = (getattr(doc, "title", None) if doc is not None else None) or meta.get("headline") or extract_title(raw)
    links = extract_links(raw, url)
    return {"text": text, "title": (title or "")[:200], "links": links, "meta": meta}


def parse_pdf(data):
    """Text of the first TRACER_PDF_PAGES pages of a PDF, plus its title and creation date."""
    if not pypdf:
        return {"text": "(PDF document; install pypdf to read it)", "title": "", "links": [], "meta": {}}
    import io
    try:
        rd = pypdf.PdfReader(io.BytesIO(data))
        parts = []
        for pg in rd.pages[:PDF_PAGES]:
            parts.append(pg.extract_text() or "")
            if sum(map(len, parts)) > PAGE_CHARS:
                break
        info = rd.metadata or {}
        raw_date = str(info.get("/CreationDate") or "").removeprefix("D:")
        meta = {"published": norm_date(raw_date[:8]) if raw_date[:8].isdigit() else None,
                "author": str(info.get("/Author") or "") or None, "format": "pdf", "pages": len(rd.pages)}
        return {"text": re.sub(r"\s+", " ", " ".join(parts)).strip()[:PAGE_CHARS],
                "title": str(info.get("/Title") or "")[:200], "links": [],
                "meta": {k: v for k, v in meta.items() if v}}
    except Exception as e:
        return {"text": f"(PDF document; could not be read: {type(e).__name__})", "title": "", "links": [], "meta": {}}


# ------------------------------------------------------------------ fetching
async def render_js(url):
    """Render with headless Chromium. Needs `pip install playwright && playwright install chromium`."""
    from playwright.async_api import async_playwright
    async with _pw_sem, async_playwright() as p:
        b = await p.chromium.launch(args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"])
        try:
            pg = await b.new_page(user_agent=config.BROWSER_UA)
            await pg.goto(url, wait_until="domcontentloaded", timeout=8000)
            await pg.wait_for_timeout(300)
            return pg.url, await pg.content()
        finally:
            await b.close()


async def resolve_redirect(url, c=None):
    """Resolve JS/RSS redirects (e.g. Google News links) to publisher URL (~200ms-1s via batchexecute).
    Decoded links are cached persistently: an article id always decodes to the same URL."""
    if not url:
        return None
    if url in _redirect_cache:
        return _redirect_cache[url]
    if "news.google.com" not in url:
        return url
    hit = cache.get("gnews", url)
    if hit is not cache.MISS and hit:
        _redirect_cache[url] = hit
        return hit

    # 1. Fast Google News decode via batchexecute RPC (~1s vs 17s Playwright)
    if gnews_decoder_async:
        try:
            res = await asyncio.wait_for(gnews_decoder_async(url), 12)
            if isinstance(res, dict) and (res.get("status") or res.get("success")):
                dec = res.get("decoded_url")
                if dec:
                    _redirect_cache[url] = dec
                    cache.put("gnews", url, dec)
                    return dec
        except Exception:
            pass

    # 2. Playwright fallback if enabled
    if not config.USE_PLAYWRIGHT:
        return None
    from playwright.async_api import async_playwright
    try:
        async with _pw_sem, async_playwright() as p:
            b = await p.chromium.launch(args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"])
            try:
                pg = await b.new_page(user_agent=config.BROWSER_UA)
                await pg.goto(url, wait_until="domcontentloaded", timeout=8000)
                await pg.wait_for_url(lambda u: "news.google.com" not in u, timeout=4000)
                final_url = pg.url
                if final_url and "news.google.com" not in final_url:
                    _redirect_cache[url] = final_url
                    cache.put("gnews", url, final_url)
                    return final_url
                return None
            finally:
                await b.close()
    except Exception:
        return None


def _is_pdf(r, url):
    ctype = (getattr(r, "headers", None) or {}).get("content-type", "") or ""
    body = getattr(r, "content", None)
    return "pdf" in ctype.lower() or (isinstance(body, (bytes, bytearray)) and body[:5] == b"%PDF-") \
        or (urlparse(url).path.lower().endswith(".pdf") and isinstance(body, (bytes, bytearray)))


async def _download(c, url):
    try:
        r = await c.get(url, headers={"User-Agent": config.BROWSER_UA, "Accept-Language": "en-US,en;q=0.9"},
                        timeout=PAGE_TIMEOUT)
        r.raise_for_status()
        return r, "live"
    except Exception:
        # Wayback fallback (Reuters / AP / paywalls answer 401/403 to scrapers), short timeout
        r = await c.get("https://web.archive.org/web/2/" + url, timeout=6.0)
        r.raise_for_status()
        return r, "wayback"


async def _fetch_uncached(c, url):
    r, via = await _download(c, url)
    if _is_pdf(r, url):
        parsed = await asyncio.to_thread(parse_pdf, bytes(r.content[:30_000_000]))
        raw = ""
    else:
        raw = (r.text or "")[:MAX_HTML]
        parsed = await asyncio.to_thread(parse_html, raw, url)
    if config.USE_PLAYWRIGHT and via == "live" and raw and len(parsed["text"]) < 300:
        try:
            final, raw2 = await render_js(url)
            p2 = await asyncio.to_thread(parse_html, raw2, final)
            if len(p2["text"]) > len(parsed["text"]):
                raw, parsed, via = raw2, p2, "playwright"
        except Exception:
            pass
    return Page(url=url, html=raw, via=via, **parsed)


async def fetch_page(c, url) -> Page:
    """Download + parse one page (live, then Wayback, then optional Playwright), with a hard deadline so one
    slow server cannot hold up the run. Results are cached in memory and on disk."""
    if url in _page_cache:
        return _page_cache[url]
    hit = cache.get("page", url)
    if hit is not cache.MISS and hit:
        page = Page(url=url, html="", text=hit["text"], title=hit["title"], links=hit["links"],
                    via=hit.get("via", "live"), meta=hit.get("meta", {}))
        page.meta["cached"] = True
        _page_cache[url] = page
        return page
    if cache.get("page_fail", url) is not cache.MISS:
        raise RuntimeError("unreachable (cached failure)")
    try:
        page = await asyncio.wait_for(_fetch_uncached(c, url), PAGE_TIMEOUT + 8)
    except Exception:
        cache.put("page_fail", url, True)
        raise
    _page_cache[url] = page
    d = asdict(page)
    d.pop("html", None)
    cache.put("page", url, d)
    return page
