"""Read-Only Sandboxed Web Search Engine (web_search) with China-friendly Bing/Baidu + DuckDuckGo fallback."""
import html
import re
import urllib.parse
import urllib.request


def _fetch(url: str, timeout: int = 6) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read(250_000).decode("utf-8", errors="ignore")


def _clean_html(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s or "")).strip()


def web_search(query: str, max_results: int = 4, timeout: int = 6) -> dict:
    q = (query or "").strip()[:200]
    if not q:
        return {"ok": False, "error": "EMPTY_QUERY"}

    # 1. Try cn.bing.com (fast & accessible inside China mainland & ModelScope Hangzhou!)
    try:
        body = _fetch("https://cn.bing.com/search?q=" + urllib.parse.quote(q), timeout=timeout)
        blocks = re.findall(r'<li class="b_algo"[^>]*>(.*?)</li>', body, re.DOTALL)
        results = []
        for blk in blocks[:max_results]:
            tm = re.search(r"<h2[^>]*>.*?<a[^>]*>(.*?)</a>", blk, re.DOTALL)
            sm = re.search(r"<p[^>]*>(.*?)</p>", blk, re.DOTALL)
            title = _clean_html(tm.group(1)) if tm else ""
            snip = _clean_html(sm.group(1)) if sm else ""
            if title or snip:
                results.append({"title": title[:120], "snippet": snip[:260]})
        if results:
            return {"ok": True, "engine": "cn.bing", "query": q, "results": results}
    except Exception:
        pass

    # 2. Fallback: DuckDuckGo HTML (works smoothly outside mainland / with proxy)
    try:
        body = _fetch("https://html.duckduckgo.com/html/?q=" + urllib.parse.quote(q), timeout=timeout)
        titles = re.findall(r'class="result__a"[^>]*>(.*?)</a>', body, re.DOTALL)
        snips = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', body, re.DOTALL)
        results = [{"title": _clean_html(t)[:120], "snippet": _clean_html(s)[:260]} for t, s in zip(titles[:max_results], snips[:max_results])]
        if results:
            return {"ok": True, "engine": "duckduckgo", "query": q, "results": results}
    except Exception:
        pass

    return {"ok": False, "query": q, "error": "SEARCH_ENGINES_UNREACHABLE_OR_EMPTY"}
