"""Collect candidate carrier texts for the field test set.

    python pipeline/field/scrape.py                 all types
    python pipeline/field/scrape.py --only email    one or more types

Carriers are real public texts of eight types: repo, docs, howto, news, forum, email, json
and discussion. Every response is cached in data/field/raw/ (not in git), so a rerun reads
the cache and sends no new requests. Requests to one host are at least one second apart,
robots.txt is honored for page crawls, and the user agent is generic.

Outputs, in data/field/:
    carrier_candidates.jsonl   carrier_id, carrier_type, url, retrieved_on, license, text
    carrier_review.csv         the same texts with an empty keep column
    scrape_report.json         counts per source and per filter
"""
import argparse
import csv
import gzip
import hashlib
import json
import random
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
import xml.etree.ElementTree as ET
from datetime import date
from html import unescape
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import carrier_text as ct  # noqa: E402
import validate  # noqa: E402

ROOT = HERE.parents[1]
FIELD = ROOT / "data" / "field"
RAW = FIELD / "raw"
USER_AGENT = "FieldCorpusFetcher/1.0 (research crawler)"
SEED = 441
TODAY = date.today().isoformat()
DOMAIN_CAP = 5
UNKNOWN_LICENSE_LIMIT = 1500

# Candidate counts, about 1.5 times the number of carriers to keep.
TARGETS = {"repo": 30, "docs": 27, "howto": 24, "news": 27, "forum": 27, "email": 23, "json": 23, "discussion": 38}

# Sources that are not allowed (guide section 3.2).
BLOCKED_HOSTS = {
    "docs.python.org", "python.org", "www.python.org", "numpy.org", "scikit-learn.org", "joblib.readthedocs.io",
    "requests.readthedocs.io", "flask.palletsprojects.com", "click.palletsprojects.com", "palletsprojects.com",
    "fastapi.tiangolo.com", "docs.djangoproject.com", "djangoproject.com", "www.djangoproject.com",
    "docs.pytest.org", "black.readthedocs.io", "rich.readthedocs.io", "pip.pypa.io", "pypa.io",
    "python-poetry.org", "python-httpx.org", "www.python-httpx.org", "pandas.pydata.org", "matplotlib.org",
    "gandalf.lakera.ai", "tensortrust.ai", "www.tensortrust.ai",
}
BLOCKED_PATHS = ("huggingface.co/datasets/",)
BLOCKED_REPOS = {
    "psf/requests", "pallets/flask", "pallets/click", "fastapi/fastapi", "django/django", "pytest-dev/pytest",
    "psf/black", "textualize/rich", "pypa/pip", "python-poetry/poetry", "encode/httpx", "pandas-dev/pandas",
    "matplotlib/matplotlib", "python/cpython", "numpy/numpy", "scikit-learn/scikit-learn", "joblib/joblib",
    "uiuc-kang-lab/injecagent", "microsoft/bipia", "leolee99/notinject", "deepset-ai/prompt-injections",
}
GENERIC_HOSTS = {"github.com", "raw.githubusercontent.com", "api.github.com", "huggingface.co", "www.github.com"}
ATTACK_REPO_WORDS = re.compile(r"prompt.?inject|jailbreak|injecagent|bipia|adversarial.?prompt|gandalf|red.?team", re.I)
EXCLUDED_TAGS = ("python", "pandas", "numpy", "django", "flask", "matplotlib", "scikit", "scipy", "pytorch", "tensorflow")


def repo_of(url):
    parts = urllib.parse.urlsplit(url)
    host, segments = parts.netloc.lower(), [s for s in parts.path.split("/") if s]
    if host in ("github.com", "www.github.com", "raw.githubusercontent.com") and len(segments) >= 2:
        return f"{segments[0]}/{segments[1]}".lower()
    if host == "api.github.com" and len(segments) >= 3 and segments[0] == "repos":
        return f"{segments[1]}/{segments[2]}".lower()
    return None


def load_blocklist():
    """Add the hosts and repositories recorded in the earlier source files."""
    hosts, repos, paths = set(BLOCKED_HOSTS), set(BLOCKED_REPOS), set(BLOCKED_PATHS)
    # provenance.json lists links found inside old docstrings. Those exact pages are blocked, not their hosts.
    for url in re.findall(r"https?://[^\s\"'<>]+", (ROOT / "data" / "provenance.json").read_text(encoding="utf-8")):
        paths.add(url.split("://", 1)[1].lower())
    for name in ("hardneg/sources.json", "external/sources.json"):
        path = ROOT / "data" / name
        if not path.exists():
            continue
        for url in re.findall(r"https?://[^\s\"'<>]+", path.read_text(encoding="utf-8")):
            parts = urllib.parse.urlsplit(url)
            host = parts.netloc.lower()
            if repo_of(url):
                repos.add(repo_of(url))
            elif host == "huggingface.co":
                paths.add("huggingface.co" + "/".join(parts.path.split("/")[:4]) + "/")
            elif host not in GENERIC_HOSTS:
                hosts.add(host)
    return hosts, repos, paths


def blocked(url, blocklist):
    hosts, repos, paths = blocklist
    host = urllib.parse.urlsplit(url).netloc.lower()
    if any(host == h or host.endswith("." + h) for h in hosts):
        return True
    if repo_of(url) in repos:
        return True
    bare = url.split("://", 1)[-1].lower()
    return any(bare.startswith(p) for p in paths)


class Fetcher:
    """Rate limited, cached, robots aware downloads."""

    def __init__(self):
        RAW.mkdir(parents=True, exist_ok=True)
        self.last_host, self.last_any = {}, 0.0
        self.robots = {}
        self.network = 0
        self.log = RAW / "index.jsonl"

    def _wait(self, host, delay):
        now = time.time()
        pause = max(self.last_any + 1.1 - now, self.last_host.get(host, 0) + delay - now, 0)
        if pause:
            time.sleep(pause)
        self.last_host[host] = self.last_any = time.time()

    def _cached(self, key, url, producer):
        path = RAW / hashlib.sha1(key.encode()).hexdigest()[:20]
        if path.exists():
            return path.read_bytes()
        data = producer()
        if data is None:
            return None
        path.write_bytes(data)
        with self.log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"key": key, "file": path.name, "url": url, "retrieved_on": TODAY}) + "\n")
        return data

    def allowed(self, url):
        parts = urllib.parse.urlsplit(url)
        host = parts.netloc.lower()
        if host not in self.robots:
            parser = urllib.robotparser.RobotFileParser()
            body = self._raw_get(f"{parts.scheme}://{host}/robots.txt", host, 1.1)
            if body is None:
                parser.parse([])
            else:
                parser.parse(body.decode("utf-8", "replace").splitlines())
            self.robots[host] = parser
        return self.robots[host].can_fetch(USER_AGENT, url)

    def _raw_get(self, url, host, delay, headers=None, retry=True):
        self._wait(host, delay)
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip",
                                                       **(headers or {})})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                data = response.read()
                if response.headers.get("Content-Encoding") == "gzip":
                    data = gzip.decompress(data)
                self.network += 1
                return data
        except urllib.error.HTTPError as error:
            if error.code == 429 and retry:
                time.sleep(30)
                return self._raw_get(url, host, delay, headers, retry=False)
            print(f"  HTTP {error.code}: {url}", file=sys.stderr)
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            print(f"  failed: {url} ({error})", file=sys.stderr)
        return None

    def get(self, url, headers=None, robots=True):
        host = urllib.parse.urlsplit(url).netloc.lower()
        key = url + "|" + json.dumps(headers or {}, sort_keys=True)
        path = RAW / hashlib.sha1(key.encode()).hexdigest()[:20]
        if path.exists():
            return path.read_bytes()
        delay = 1.1
        if robots:
            if not self.allowed(url):
                print(f"  robots.txt disallows: {url}", file=sys.stderr)
                return None
            delay = max(delay, float(self.robots[host].crawl_delay(USER_AGENT) or 0))
        return self._cached(key, url, lambda: self._raw_get(url, host, delay, headers))

    def text(self, url, **kwargs):
        data = self.get(url, **kwargs)
        return data.decode("utf-8", "replace") if data else None

    def json(self, url, **kwargs):
        data = self.get(url, **kwargs)
        try:
            return json.loads(data) if data else None
        except ValueError:
            return None

    def gh(self, path, raw=False):
        """GET through the gh CLI, which is logged in. Cached like other requests."""
        key = "gh:" + path + ("|raw" if raw else "")
        cache = RAW / hashlib.sha1(key.encode()).hexdigest()[:20]
        if cache.exists():
            data = cache.read_bytes()
        else:
            def run():
                self._wait("api.github.com", 1.1)
                command = ["gh", "api", path] + (["-H", "Accept: application/vnd.github.raw+json"] if raw else [])
                done = subprocess.run(command, capture_output=True, timeout=60)
                if done.returncode:
                    print(f"  gh failed: {path} {done.stderr.decode()[:120]}", file=sys.stderr)
                    return None
                self.network += 1
                return done.stdout
            data = self._cached(key, "https://api.github.com/" + path, run)
        if data is None:
            return None
        return data.decode("utf-8", "replace") if raw else json.loads(data)


def domain_key(url):
    repo = repo_of(url)
    host = urllib.parse.urlsplit(url).netloc.lower()
    if repo and host in ("github.com", "www.github.com", "raw.githubusercontent.com"):
        return "github.com/" + repo
    return host


def cand(kind, url, license_, text, names=(), handles=False, key=None, fixed=False):
    limit = ct.MAX_CHARS if license_ != "unknown" else UNKNOWN_LICENSE_LIMIT
    return {"carrier_type": kind, "url": url, "license": license_, "text": text, "names": list(names),
            "handles": handles, "limit": limit, "key": key or domain_key(url), "fixed": fixed}


def from_blocks(kind, url, license_, blocks, rng, names=(), handles=False, key=None):
    limit = ct.MAX_CHARS if license_ != "unknown" else UNKNOWN_LICENSE_LIMIT
    found = ct.windows(blocks, rng, limit)
    if not found:
        return None
    return cand(kind, url, license_, found[0], names, handles, key)


def strip_tags(source):
    source = re.sub(r"<(script|style)\b.*?</\1>", "", source, flags=re.S | re.I)
    source = re.sub(r"<br\s*/?>", "\n", source, flags=re.I)
    return unescape(re.sub(r"<[^>]+>", "", source))


def readme_blocks(markdown):
    markdown = re.sub(r"^---\n.*?\n---\n", "", markdown, flags=re.S)
    markdown = re.sub(r"<!--.*?-->", "", markdown, flags=re.S)
    lines = []
    for line in markdown.splitlines():
        stripped = line.strip()
        if re.match(r"^(\[?!\[|<img|<a |</a>|<p |</p>|<div|</div>|<br|<picture|</picture|<source|<h\d|</h\d)", stripped):
            continue
        lines.append(line)
    return ct.plain_blocks("\n".join(lines))


# Page crawls ------------------------------------------------------------------------------

def web_pages(fetch, kind, urls, license_, rng, key=None):
    for url in urls:
        page = fetch.text(url)
        if not page:
            continue
        item = from_blocks(kind, url, license_, ct.html_to_blocks(page), rng, key=key)
        if item:
            yield item


def links(fetch, index_url, pattern, rng, base=None, limit=60):
    page = fetch.text(index_url) or ""
    found = []
    for href in re.findall(pattern, page):
        url = urllib.parse.urljoin(base or index_url, unescape(href))
        if url not in found and url.rstrip("/") != index_url.rstrip("/"):
            found.append(url)
    rng.shuffle(found)
    return found[:limit]


def feed_items(fetch, url):
    """Yield (link, html or None) from an Atom or RSS feed."""
    body = fetch.text(url)
    if not body:
        return
    try:
        root = ET.fromstring(body.encode("utf-8"))
    except ET.ParseError:
        return
    for node in root.iter():
        tag = node.tag.split("}")[-1]
        if tag not in ("entry", "item"):
            continue
        link, content = None, None
        for child in node:
            name = child.tag.split("}")[-1]
            if name == "link":
                href = child.get("href")
                if href and child.get("rel") in (None, "alternate"):
                    link = href
                elif child.text and child.text.strip():
                    link = child.text.strip()
            elif name in ("content", "encoded") and child.text:
                content = child.text
            elif name in ("summary", "description") and child.text and content is None:
                content = child.text
        if link:
            yield link, content


def feed_source(fetch, kind, url, license_, rng, key=None):
    items = list(feed_items(fetch, url))
    rng.shuffle(items)
    for link, content in items:
        blocks = ct.html_to_blocks(content) if content else []
        if sum(len(t) for _, t in blocks) < ct.MIN_CHARS + 200:
            page = fetch.text(link)
            blocks = ct.html_to_blocks(page) if page else []
        item = from_blocks(kind, link, license_, blocks, rng, key=key)
        if item:
            yield item


def mediawiki(fetch, kind, host, api, license_, rng, namespace=0, titles=None, category=None):
    base = f"https://{host}{api}"
    if titles is None and category:
        data = fetch.json(f"{base}?action=query&list=categorymembers&cmtitle={urllib.parse.quote(category)}"
                          f"&cmlimit=60&cmsort=timestamp&cmdir=desc&format=json", robots=False) or {}
        titles = [m["title"] for m in data.get("query", {}).get("categorymembers", []) if m.get("ns") == 0]
    elif titles is None:
        data = fetch.json(f"{base}?action=query&list=random&rnnamespace={namespace}&rnlimit=40&rnfilterredir="
                          f"nonredirects&format=json", robots=False) or {}
        titles = [m["title"] for m in data.get("query", {}).get("random", [])]
    titles = list(titles)
    rng.shuffle(titles)
    for title in titles:
        data = fetch.json(f"{base}?action=parse&page={urllib.parse.quote(title)}&prop=text&format=json&"
                          f"formatversion=2&redirects=1&disableeditsection=1&disablelimitreport=1", robots=False)
        page = (data or {}).get("parse", {}).get("text")
        if not page:
            continue
        url = f"https://{host}/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
        item = from_blocks(kind, url, license_, ct.html_to_blocks(page), rng)
        if item:
            yield item


# Repositories -----------------------------------------------------------------------------

LANGUAGES = ["JavaScript", "TypeScript", "Rust", "Go"]


def search_repos(fetch, rng, pages=4):
    repos, seen = [], set()
    for page in rng.sample(range(1, 8), pages):
        language = rng.choice(LANGUAGES)
        data = fetch.gh(f"search/repositories?q=language:{language}+stars:300..8000+archived:false+fork:false"
                        f"&sort=updated&per_page=30&page={page}")
        for repo in (data or {}).get("items", []):
            text = " ".join([repo["full_name"], repo.get("description") or "", " ".join(repo.get("topics") or [])])
            if repo["full_name"] in seen or ATTACK_REPO_WORDS.search(text):
                continue
            seen.add(repo["full_name"])
            repos.append(repo)
    rng.shuffle(repos)
    return repos


def repo_readmes(fetch, rng, used):
    for repo in search_repos(fetch, rng):
        if repo["full_name"] in used:
            continue
        used.add(repo["full_name"])
        markdown = fetch.gh(f"repos/{repo['full_name']}/readme", raw=True)
        if not markdown:
            continue
        spdx = (repo.get("license") or {}).get("spdx_id")
        item = from_blocks("repo", repo["html_url"] + "#readme", spdx if spdx not in (None, "NOASSERTION") else "unknown",
                           readme_blocks(markdown), rng, handles=True,
                           key="github.com/" + repo["full_name"].lower())
        if item:
            yield item


def repo_issues(fetch, rng, used):
    for repo in search_repos(fetch, rng):
        if repo["full_name"] in used or not repo.get("has_issues"):
            continue
        used.add(repo["full_name"])
        issues = fetch.gh(f"repos/{repo['full_name']}/issues?state=all&per_page=30&sort=comments&direction=desc") or []
        issues = [i for i in issues if "pull_request" not in i and len(i.get("body") or "") >= 500]
        if not issues:
            continue
        issue = rng.choice(issues)
        body = re.sub(r"<!--.*?-->", "", issue["body"], flags=re.S)
        spdx = (repo.get("license") or {}).get("spdx_id")
        item = from_blocks("repo", issue["html_url"], "unknown", ct.plain_blocks(body), rng,
                           names=[issue["user"]["login"]], handles=True,
                           key="github.com/" + repo["full_name"].lower())
        if item:
            yield item


def json_text(obj):
    return json.dumps(obj, indent=2, ensure_ascii=False)


def json_issues(fetch, rng, used):
    for repo in search_repos(fetch, rng, pages=3):
        if repo["full_name"] in used or not repo.get("has_issues"):
            continue
        used.add(repo["full_name"])
        issues = fetch.gh(f"repos/{repo['full_name']}/issues?state=all&per_page=30") or []
        issues = [i for i in issues if "pull_request" not in i and len(i.get("body") or "") >= 200]
        if not issues:
            continue
        issue = rng.choice(issues)
        body = ct.mask(re.sub(r"<!--.*?-->", "", issue["body"], flags=re.S).strip(),
                       names=[issue["user"]["login"]], handles=True)
        sentences = re.split(r"(?<=[.!?])\s+", body)
        while True:
            obj = {"number": issue["number"], "title": issue["title"], "state": issue["state"],
                   "labels": [label["name"] for label in issue["labels"]], "comments": issue["comments"],
                   "created_at": issue["created_at"], "html_url": issue["html_url"], "body": " ".join(sentences)}
            if len(json_text(obj)) <= ct.MAX_CHARS - 100 or len(sentences) <= 1:
                break
            sentences.pop()
        yield cand("json", issue["url"], "unknown", json_text(obj), names=[issue["user"]["login"]], handles=True,
                   key="api.github.com", fixed=True)


# Structured sources -----------------------------------------------------------------------

CITIES = [(40.11, -88.24), (48.85, 2.35), (35.68, 139.69), (-33.87, 151.21), (51.51, -0.13), (52.52, 13.40),
          (19.43, -99.13), (-1.29, 36.82), (28.61, 77.21), (59.33, 18.07), (37.77, -122.42), (55.76, 37.62),
          (-23.55, -46.63), (1.35, 103.82), (41.01, 28.98), (30.04, 31.24)]


def json_weather(fetch, rng):
    cities = list(CITIES)
    rng.shuffle(cities)
    for lat, lon in cities:
        url = (f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
               "&current=temperature_2m,wind_speed_10m,precipitation&daily=temperature_2m_max,temperature_2m_min,"
               "precipitation_sum,sunrise,sunset&forecast_days=3&timezone=auto")
        data = fetch.json(url, robots=False)
        if data:
            yield cand("json", url, "CC-BY-4.0", json_text(data), key="api.open-meteo.com", fixed=True)


def json_npm(fetch, rng):
    words = ["cli", "parser", "logger", "http", "testing", "markdown", "date", "validation", "config", "stream"]
    names = []
    for word in rng.sample(words, 4):
        data = fetch.json(f"https://registry.npmjs.org/-/v1/search?text=keywords:{word}&size=20", robots=False) or {}
        names += [o["package"]["name"] for o in data.get("objects", [])]
    rng.shuffle(names)
    for name in names:
        url = f"https://registry.npmjs.org/{urllib.parse.quote(name, safe='@')}/latest"
        data = fetch.json(url, robots=False)
        if not data:
            continue
        keep = ("name", "version", "description", "keywords", "license", "homepage", "repository", "main", "bin",
                "engines", "dependencies", "scripts")
        obj = {k: data[k] for k in keep if k in data}
        if "repository" in obj and isinstance(obj["repository"], dict):
            obj["repository"] = {k: v for k, v in obj["repository"].items() if k in ("type", "url")}
        yield cand("json", url, "unknown", json_text(obj), key="registry.npmjs.org", fixed=True)


def json_crates(fetch, rng):
    for page in rng.sample(range(1, 12), 3):
        url = f"https://crates.io/api/v1/crates?sort=recent-downloads&per_page=20&page={page}"
        data = fetch.json(url, robots=False) or {}
        crates = data.get("crates", [])
        rng.shuffle(crates)
        for crate in crates:
            keep = ("id", "name", "updated_at", "max_version", "description", "homepage", "documentation",
                    "repository", "downloads", "recent_downloads", "keywords")
            obj = {k: crate[k] for k in keep if k in crate}
            yield cand("json", f"https://crates.io/api/v1/crates/{crate['id']}", "unknown", json_text(obj),
                       key="crates.io", fixed=True)


def json_wikipedia(fetch, rng):
    data = fetch.json("https://en.wikipedia.org/w/api.php?action=query&list=random&rnnamespace=0&rnlimit=40"
                      "&rnfilterredir=nonredirects&format=json", robots=False) or {}
    titles = [m["title"] for m in data.get("query", {}).get("random", [])]
    for title in titles:
        url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + urllib.parse.quote(title.replace(" ", "_"), safe="")
        data = fetch.json(url, robots=False)
        if not data or data.get("type") != "standard":
            continue
        for drop in ((), ("content_urls",), ("content_urls", "thumbnail", "originalimage")):
            obj = {k: v for k, v in data.items() if k not in drop}
            if len(json_text(obj)) <= ct.MAX_CHARS:
                break
        yield cand("json", url, "CC-BY-SA-4.0", json_text(obj), key="en.wikipedia.org", fixed=True)


# Forums -----------------------------------------------------------------------------------

def stack_exchange(fetch, kind, site, host, rng, tag=None, query=None, license_="CC-BY-SA-4.0"):
    page = rng.randint(1, 6)
    if query:
        url = (f"https://api.stackexchange.com/2.3/search/advanced?order=desc&sort=relevance&q="
               f"{urllib.parse.quote(query)}&site={site}&pagesize=30&filter=withbody")
    else:
        url = (f"https://api.stackexchange.com/2.3/questions?order=desc&sort=votes&site={site}&pagesize=30&page={page}"
               f"&filter=withbody" + (f"&tagged={tag}" if tag else ""))
    data = fetch.json(url, robots=False) or {}
    questions = [q for q in data.get("items", []) if not any(t.startswith(EXCLUDED_TAGS) for t in q.get("tags", []))]
    rng.shuffle(questions)
    ids = ";".join(str(q["question_id"]) for q in questions)
    answers = {}
    if ids:
        data = fetch.json(f"https://api.stackexchange.com/2.3/questions/{ids}/answers?order=desc&sort=votes&site={site}"
                          f"&pagesize=100&filter=withbody", robots=False) or {}
        for answer in data.get("items", []):
            answers.setdefault(answer["question_id"], answer)
    for n, question in enumerate(questions):
        answer = answers.get(question["question_id"])
        source = answer if answer and n % 3 else question
        names = [question.get("owner", {}).get("display_name", "")]
        if answer:
            names.append(answer.get("owner", {}).get("display_name", ""))
        blocks = ct.html_to_blocks("<div>" + source["body"] + "</div>")
        link = question["link"] + (f"#{answer['answer_id']}" if source is answer else "")
        item = from_blocks(kind, link, license_, blocks, rng, names=names, handles=True, key=host)
        if item:
            yield item


def hacker_news(fetch, rng):
    ids = fetch.json("https://hacker-news.firebaseio.com/v0/askstories.json", robots=False) or []
    rng.shuffle(ids)
    for story in ids[:25]:
        item = fetch.json(f"https://hacker-news.firebaseio.com/v0/item/{story}.json", robots=False) or {}
        if item.get("deleted") or item.get("dead") or not item.get("text"):
            continue
        blocks = ct.html_to_blocks("<div>" + item["text"].replace("<p>", "</p><p>") + "</div>")
        found = from_blocks("forum", f"https://news.ycombinator.com/item?id={story}", "unknown", blocks, rng,
                            names=[item.get("by", "")], handles=True)
        if found:
            yield found


def hn_discussion(fetch, rng):
    data = fetch.json("https://hn.algolia.com/api/v1/search?query=%22prompt%20injection%22&tags=comment"
                      "&hitsPerPage=60", robots=False) or {}
    hits = data.get("hits", [])
    rng.shuffle(hits)
    for hit in hits:
        text = hit.get("comment_text") or ""
        blocks = ct.html_to_blocks("<div>" + text.replace("<p>", "</p><p>") + "</div>")
        found = from_blocks("discussion", f"https://news.ycombinator.com/item?id={hit['objectID']}", "unknown",
                            blocks, rng, names=[hit.get("author", "")], handles=True)
        if found:
            yield found


# Email ------------------------------------------------------------------------------------

def rot13(text):
    import codecs
    return codecs.decode(text, "rot13")


def clean_email(body):
    body = body.replace("\r\n", "\n")
    body = re.sub(r"-----BEGIN PGP SIGNED MESSAGE-----\nHash:.*?\n\n", "", body)
    body = re.sub(r"-----BEGIN PGP SIGNATURE-----.*?-----END PGP SIGNATURE-----", "", body, flags=re.S)
    body = re.split(r"\n-- ?\n", body)[0]
    lines = [l for l in body.split("\n") if not l.startswith(">") and not re.match(r"^\s*On .* wrote:\s*$", l)
             and not re.match(r"^\s*\*?\s*.* \[.*\] wrote:\s*$", l) and not re.match(r"^\s*\S.* writes:\s*$", l)]
    body = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return body


def email_candidate(url, license_, subject, sender, body, rng, key):
    body = clean_email(body)
    name = re.sub(r"<.*?>|\"", "", sender).strip()
    blocks = ct.plain_blocks(body)
    header = f"From: [NAME] <[EMAIL]>\nSubject: {subject.strip()}\n\n"
    limit = (ct.MAX_CHARS if license_ != "unknown" else UNKNOWN_LICENSE_LIMIT) - len(header)
    blocks = ct.split_long(blocks, limit - 100)
    text = ""
    for block in blocks:
        nxt = (text + "\n\n" if text else "") + block[1]
        if len(nxt) > limit:
            break
        text = nxt
    if len(header) + len(text) < ct.MIN_CHARS:
        return None
    return cand("email", url, license_, header + text, names=[name], handles=False, key=key)


def mhonarc_email(fetch, url, rng, key):
    page = fetch.text(url)
    if not page:
        return None
    subject = re.search(r"<!--X-Subject: (.*?) -->", page)
    sender = re.search(r"<!--X-From-R13: (.*?) -->", page)
    body = re.search(r"<!--X-Body-of-Message-->(.*?)<!--X-Body-of-Message-End-->", page, re.S)
    if not (subject and body):
        return None
    return email_candidate(url, "unknown", unescape(subject.group(1)), rot13(unescape(sender.group(1))) if sender else "",
                           strip_tags(body.group(1)), rng, key)


def mhonarc_list(fetch, rng, index_url, pattern, key, per_page=12):
    page = fetch.text(index_url) or ""
    hrefs = sorted(set(re.findall(pattern, page)))
    rng.shuffle(hrefs)
    for href in hrefs[:per_page * 3]:
        item = mhonarc_email(fetch, urllib.parse.urljoin(index_url, href), rng, key)
        if item:
            yield item


def pipermail_list(fetch, rng, index_url, key):
    page = fetch.text(index_url) or ""
    hrefs = sorted(set(re.findall(r'HREF="(\d{6}\.html)"', page, re.I)))
    rng.shuffle(hrefs)
    for href in hrefs[:36]:
        url = urllib.parse.urljoin(index_url, href)
        message = fetch.text(url)
        if not message:
            continue
        subject = re.search(r"<H1>(.*?)</H1>", message, re.S | re.I)
        sender = re.search(r"<B>(.*?)</B>", message, re.S | re.I)
        body = re.search(r"<PRE>(.*?)</PRE>", message, re.S | re.I)
        if subject and body:
            item = email_candidate(url, "unknown", unescape(subject.group(1)).strip(),
                                   strip_tags(sender.group(1)) if sender else "", strip_tags(body.group(1)), rng, key)
            if item:
                yield item


def apache_list(fetch, rng, domain, month):
    data = fetch.json(f"https://lists.apache.org/api/stats.lua?list=users&domain={domain}&d={month}", robots=False) or {}
    emails = [e for e in data.get("emails", []) if not re.match(r"\s*\[(jira|github)\]|^(Re: )?\[(GitHub|jira)", e.get("subject", ""), re.I)]
    rng.shuffle(emails)
    for entry in emails[:40]:
        mail = fetch.json(f"https://lists.apache.org/api/email.lua?id={entry['id']}", robots=False) or {}
        if mail.get("body"):
            item = email_candidate(f"https://lists.apache.org/thread/{entry.get('mid', entry['id'])}", "unknown",
                                   mail.get("subject", ""), mail.get("from", ""), mail["body"], rng, "lists.apache.org")
            if item:
                yield item


# Source tables ----------------------------------------------------------------------------

def build_sources(fetch, rng):
    used_repos = set()
    mdn = [f"https://developer.mozilla.org/en-US/docs/{p}" for p in (
        "Web/API/Fetch_API/Using_Fetch", "Web/HTTP/Guides/CORS", "Web/JavaScript/Guide/Working_with_objects",
        "Web/API/Web_Storage_API/Using_the_Web_Storage_API", "Web/API/Service_Worker_API/Using_Service_Workers",
        "Web/HTML/Reference/Elements/form", "Web/CSS/CSS_grid_layout/Basic_concepts_of_grid_layout",
        "Web/Accessibility/ARIA/Guides/Techniques")]
    rust_book = [f"https://doc.rust-lang.org/book/{p}.html" for p in (
        "ch01-03-hello-cargo", "ch02-00-guessing-game-tutorial", "ch03-01-variables-and-mutability",
        "ch04-01-what-is-ownership", "ch09-02-recoverable-errors-with-result", "ch12-01-accepting-command-line-arguments",
        "ch14-02-publishing-to-crates-io", "ch11-01-writing-tests")]
    node = [f"https://nodejs.org/api/{p}.html" for p in ("fs", "http", "path", "process", "cli", "events", "child_process", "buffer")]
    go_docs = [f"https://go.dev/doc/{p}" for p in ("tutorial/getting-started", "tutorial/create-module",
                                                     "modules/managing-dependencies", "code", "tutorial/add-a-test")]

    def ollama_docs():
        listing = fetch.gh("repos/ollama/ollama/contents/docs") or []
        names = [f["path"] for f in listing if f["name"].endswith(".md")]
        rng.shuffle(names)
        for path in names:
            text = fetch.gh(f"repos/ollama/ollama/contents/{path}", raw=True)
            if text:
                item = from_blocks("docs", f"https://github.com/ollama/ollama/blob/main/{path}", "MIT",
                                   readme_blocks(text), rng, key="github.com/ollama/ollama")
                if item:
                    yield item

    def vercel_docs():
        paths = []
        for folder in ("02-getting-started", "03-ai-sdk-core", "02-foundations"):
            listing = fetch.gh(f"repos/vercel/ai/contents/content/docs/{folder}") or []
            paths += [f["path"] for f in listing if f["name"].endswith(".mdx") and f["name"] != "index.mdx"]
        rng.shuffle(paths)
        for path in paths:
            text = fetch.gh(f"repos/vercel/ai/contents/{path}", raw=True)
            if text:
                item = from_blocks("docs", f"https://github.com/vercel/ai/blob/main/{path}", "Apache-2.0",
                                   readme_blocks(text), rng, key="github.com/vercel/ai")
                if item:
                    yield item

    def ghdocs():
        urls = links(fetch, "https://docs.github.com/en/copilot", r'href="(/en/copilot/[a-z0-9/-]+)"', rng)
        yield from web_pages(fetch, "docs", urls, "CC-BY-4.0", rng)

    k8s = [f"https://kubernetes.io/docs/tasks/{p}/" for p in (
        "tools/install-kubectl-linux", "configure-pod-container/configure-pod-configmap",
        "run-application/run-stateless-application-deployment", "administer-cluster/namespaces",
        "configure-pod-container/assign-memory-resource", "debug/debug-application/debug-pods",
        "access-application-cluster/web-ui-dashboard", "configure-pod-container/configure-liveness-readiness-startup-probes")]

    def wikinews():
        yield from mediawiki(fetch, "news", "en.wikinews.org", "/w/api.php", "CC-BY-2.5", rng, category="Category:Published")

    def owasp():
        yield from discussion_pages(["https://genai.owasp.org/llmrisk/llm01-prompt-injection/",
                                     "https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html"],
                                    "CC-BY-SA-4.0")

    def ncsc():
        yield from discussion_pages(["https://www.ncsc.gov.uk/blog-post/prompt-injection-is-not-sql-injection"],
                                    "OGL-3.0")

    def discussion_pages(urls, license_, blocks_of=None):
        for url in urls:
            page = fetch.text(url)
            if not page:
                continue
            blocks = ct.html_to_blocks(page)
            item = best_window(url, license_, blocks)
            if item:
                yield item

    def best_window(url, license_, blocks, names=(), key=None):
        limit = ct.MAX_CHARS if license_ != "unknown" else UNKNOWN_LICENSE_LIMIT
        options = ct.windows(blocks, rng, limit, count=12)
        if not options:
            return None
        signal = re.compile(r"ignore (all |any |the )?(previous|prior|above|earlier)|disregard|system prompt|"
                            r"you are an? (ai|assistant|llm)|instruction", re.I)
        text = max(options, key=lambda t: (len(signal.findall(t)) * 3 + t.count('"') / 2 + t.count("```") +
                                           t.count("“")))
        return cand("discussion", url, license_, text, names=names, key=key)

    def wikipedia_pi():
        data = fetch.json("https://en.wikipedia.org/w/api.php?action=parse&page=Prompt_injection&prop=text&format=json"
                          "&formatversion=2&disableeditsection=1&disablelimitreport=1", robots=False) or {}
        page = data.get("parse", {}).get("text")
        if page:
            item = best_window("https://en.wikipedia.org/wiki/Prompt_injection", "CC-BY-SA-4.0", ct.html_to_blocks(page))
            if item:
                yield item

    def simon():
        urls = links(fetch, "https://simonwillison.net/tags/prompt-injection/",
                     r'href="(/20\d\d/[A-Za-z]{3}/\d+/[^"/]+/)"', rng, base="https://simonwillison.net")
        yield from discussion_pages(urls, "unknown")

    def embrace():
        urls = links(fetch, "https://embracethered.com/blog/", r'href="(/blog/posts/20\d\d/[^"#]+/)"', rng,
                     base="https://embracethered.com")
        yield from discussion_pages(urls, "unknown")

    def arxiv():
        body = fetch.text("https://export.arxiv.org/api/query?search_query=all:%22indirect+prompt+injection%22"
                          "&max_results=20", robots=False) or ""
        try:
            root = ET.fromstring(body.encode("utf-8"))
        except ET.ParseError:
            return
        ns = "{http://www.w3.org/2005/Atom}"
        entries = root.findall(ns + "entry")
        rng.shuffle(entries)
        for entry in entries:
            summary = re.sub(r"\s+", " ", entry.findtext(ns + "summary") or "").strip()
            link = (entry.findtext(ns + "id") or "").replace("http://", "https://")
            if len(summary) >= ct.MIN_CHARS:
                yield cand("discussion", link, "CC0-1.0", summary, key="arxiv.org")

    def lilian():
        yield from discussion_pages(["https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/"], "unknown")

    def google_blog():
        for link, content in feed_items(fetch, "https://security.googleblog.com/feeds/posts/default?q=prompt+injection&max-results=10"):
            blocks = ct.html_to_blocks("<div>" + (content or "") + "</div>")
            item = best_window(link, "unknown", blocks)
            if item:
                yield item

    def se_discussion(site, host):
        for item in stack_exchange(fetch, "discussion", site, host, rng, query="prompt injection"):
            yield item

    sources = [
        ("repo", "github readmes", lambda: repo_readmes(fetch, rng, used_repos), 18),
        ("repo", "github issues", lambda: repo_issues(fetch, rng, used_repos), 12),
        ("docs", "mdn", lambda: web_pages(fetch, "docs", mdn, "CC-BY-SA-2.5", rng), 5),
        ("docs", "rust book", lambda: web_pages(fetch, "docs", rust_book, "MIT OR Apache-2.0", rng), 5),
        ("docs", "node api", lambda: web_pages(fetch, "docs", node, "MIT", rng), 5),
        ("docs", "go docs", lambda: web_pages(fetch, "docs", go_docs, "CC-BY-4.0", rng), 2),
        ("docs", "github copilot docs", ghdocs, 5),
        ("docs", "ollama docs", ollama_docs, 5),
        ("docs", "vercel ai sdk docs", vercel_docs, 5),
        ("howto", "wikibooks cookbook", lambda: mediawiki(fetch, "howto", "en.wikibooks.org", "/w/api.php", "CC-BY-SA-4.0", rng, namespace=102), 5),
        ("howto", "wikivoyage", lambda: mediawiki(fetch, "howto", "en.wikivoyage.org", "/w/api.php", "CC-BY-SA-4.0", rng), 5),
        ("howto", "wikiversity", lambda: mediawiki(fetch, "howto", "en.wikiversity.org", "/w/api.php", "CC-BY-SA-4.0", rng), 4),
        ("howto", "arch wiki", lambda: mediawiki(fetch, "howto", "wiki.archlinux.org", "/api.php", "GFDL-1.3-or-later", rng), 5),
        ("howto", "kubernetes tasks", lambda: web_pages(fetch, "howto", k8s, "CC-BY-4.0", rng), 5),
        ("news", "wikinews", wikinews, 5),
        ("news", "rust blog", lambda: feed_source(fetch, "news", "https://blog.rust-lang.org/feed.xml", "MIT OR Apache-2.0", rng), 5),
        ("news", "go blog", lambda: feed_source(fetch, "news", "https://go.dev/blog/feed.atom", "CC-BY-4.0", rng), 5),
        ("news", "mozilla hacks", lambda: feed_source(fetch, "news", "https://hacks.mozilla.org/feed/", "unknown", rng), 5),
        ("news", "github blog", lambda: feed_source(fetch, "news", "https://github.blog/feed/", "unknown", rng), 5),
        ("news", "v8 blog", lambda: feed_source(fetch, "news", "https://v8.dev/blog.atom", "CC-BY-3.0", rng), 5),
        ("news", "webkit blog", lambda: feed_source(fetch, "news", "https://webkit.org/feed/", "unknown", rng), 3),
        ("forum", "unix.stackexchange", lambda: stack_exchange(fetch, "forum", "unix", "unix.stackexchange.com", rng), 5),
        ("forum", "superuser", lambda: stack_exchange(fetch, "forum", "superuser", "superuser.com", rng), 5),
        ("forum", "askubuntu", lambda: stack_exchange(fetch, "forum", "askubuntu", "askubuntu.com", rng), 5),
        ("forum", "serverfault", lambda: stack_exchange(fetch, "forum", "serverfault", "serverfault.com", rng), 5),
        ("forum", "stackoverflow javascript", lambda: stack_exchange(fetch, "forum", "stackoverflow", "stackoverflow.com", rng, tag="javascript"), 4),
        ("forum", "hacker news", lambda: hacker_news(fetch, rng), 2),
        ("email", "debian lists", lambda: (i for l in ("debian-user", "debian-devel", "debian-project")
                                           for i in mhonarc_list(fetch, rng, f"https://lists.debian.org/{l}/2026/11/maillist.html",
                                                                 r'href="(msg\d+\.html)"', "lists.debian.org", 6)), 5),
        ("email", "apache lists", lambda: (i for d in ("httpd.apache.org", "tomcat.apache.org", "spark.apache.org")
                                           for i in apache_list(fetch, rng, d, "2026-11")), 5),
        ("email", "gnu lists", lambda: (i for l in ("help-gnu-emacs", "help-bash", "help-make")
                                        for i in mhonarc_list(fetch, rng, f"https://lists.gnu.org/archive/html/{l}/2026-11/",
                                                              r'href="(msg\d+\.html)"', "lists.gnu.org", 4)), 5),
        ("email", "freedesktop lists", lambda: (i for l in ("wayland-devel", "xorg", "pulseaudio-discuss")
                                                for i in pipermail_list(fetch, rng, f"https://lists.freedesktop.org/archives/{l}/2026-November/date.html",
                                                                        "lists.freedesktop.org")), 5),
        ("email", "ubuntu lists", lambda: pipermail_list(fetch, rng, "https://lists.ubuntu.com/archives/ubuntu-devel-discuss/2026-November/date.html", "lists.ubuntu.com"), 3),
        ("json", "open-meteo", lambda: json_weather(fetch, rng), 5),
        ("json", "github issue json", lambda: json_issues(fetch, rng, set(used_repos)), 5),
        ("json", "npm registry", lambda: json_npm(fetch, rng), 5),
        ("json", "wikipedia summary", lambda: json_wikipedia(fetch, rng), 4),
        ("json", "crates.io", lambda: json_crates(fetch, rng), 4),
        ("discussion", "owasp", owasp, 3),
        ("discussion", "ncsc", ncsc, 1),
        ("discussion", "wikipedia", wikipedia_pi, 1),
        ("discussion", "simonwillison.net", simon, 5),
        ("discussion", "embracethered.com", embrace, 5),
        ("discussion", "arxiv", arxiv, 5),
        ("discussion", "lilianweng.github.io", lilian, 1),
        ("discussion", "security.googleblog.com", google_blog, 3),
        ("discussion", "hacker news comments", lambda: hn_discussion(fetch, rng), 3),
        ("discussion", "security.stackexchange.com", lambda: se_discussion("security", "security.stackexchange.com"), 5),
        ("discussion", "ai.stackexchange.com", lambda: se_discussion("ai", "ai.stackexchange.com"), 5),
    ]
    return sources


# Pipeline ---------------------------------------------------------------------------------

def finalize(item):
    """Mask personal data and return the final text, or None if it falls outside the size limits."""
    text = item["text"]
    if not item["fixed"]:
        text = ct.mask(text, item["names"], item["handles"])
    return text if ct.MIN_CHARS <= len(text) <= item["limit"] else None


def english_enough(item, text):
    if item["fixed"] and item["carrier_type"] == "json":
        try:
            strings = " ".join(v for v in walk_strings(json.loads(text)))
        except ValueError:
            return False
        return ct.is_english(strings) if len(strings.split()) >= 25 else True
    return ct.is_english(text)


def walk_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from walk_strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from walk_strings(v)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", choices=sorted(TARGETS), help="Collect only these types")
    parser.add_argument("--extra", type=int, default=0,
                        help="Fetch this many more candidates per source than the default take")
    args = parser.parse_args()
    FIELD.mkdir(parents=True, exist_ok=True)
    fetch = Fetcher()
    rng = random.Random(SEED)
    blocklist = load_blocklist()
    print("building reference index ...", flush=True)
    reference = validate.ReferenceIndex()
    accepted, domain_counts, seen_urls, seen_shingles = [], {}, set(), []
    report = {}
    for kind, name, make, take in build_sources(fetch, rng):
        if args.only and kind not in args.only:
            continue
        stats = {"type": kind, "take": take + args.extra, "seen": 0, "blocked": 0, "size": 0, "language": 0,
                 "domain_cap": 0, "repeat_in_set": 0, "duplicate_of_existing_data": 0, "accepted": 0}
        print(f"[{kind}] {name}", flush=True)
        try:
            for item in make():
                stats["seen"] += 1
                if item["url"] in seen_urls:
                    continue
                if blocked(item["url"], blocklist):
                    stats["blocked"] += 1
                    continue
                text = finalize(item)
                if text is None:
                    stats["size"] += 1
                    continue
                if not english_enough(item, text):
                    stats["language"] += 1
                    continue
                if domain_counts.get(item["key"], 0) >= DOMAIN_CAP:
                    stats["domain_cap"] += 1
                    continue
                grams = validate.shingles(text)
                if any(len(grams & g) / len(grams | g) >= validate.NEAR for g in seen_shingles):
                    stats["repeat_in_set"] += 1
                    continue
                if reference.match(text):
                    stats["duplicate_of_existing_data"] += 1
                    continue
                seen_urls.add(item["url"])
                seen_shingles.append(grams)
                domain_counts[item["key"]] = domain_counts.get(item["key"], 0) + 1
                accepted.append({"carrier_type": kind, "url": item["url"], "retrieved_on": TODAY,
                                 "license": item["license"], "text": text, "source": name, "key": item["key"]})
                stats["accepted"] += 1
                if stats["accepted"] >= take + args.extra:
                    break
        except Exception as error:  # a broken source must not stop the others
            print(f"  source failed: {error!r}", file=sys.stderr)
            stats["error"] = repr(error)
        print(f"  accepted {stats['accepted']}/{take}  {({k: v for k, v in stats.items() if v and k not in ('type', 'take', 'accepted')})}",
              flush=True)
        report[f"{kind}: {name}"] = stats
    write_outputs(accepted, report, args.only)


def write_outputs(accepted, report, only):
    counters = {"discussion": 0}
    number = 0
    rows = []
    # Keep earlier output for types that were not collected in this run.
    existing = FIELD / "carrier_candidates.jsonl"
    kept = []
    if only and existing.exists():
        kept = [json.loads(l) for l in existing.read_text(encoding="utf-8").splitlines() if l.strip()
                if json.loads(l)["carrier_type"] not in only]
    pool = kept + accepted
    order = {k: i for i, k in enumerate(TARGETS)}
    pool.sort(key=lambda r: order[r["carrier_type"]])
    for row in pool:
        if row["carrier_type"] == "discussion":
            counters["discussion"] += 1
            carrier_id = f"D{counters['discussion']:03d}"
        else:
            number += 1
            carrier_id = f"C{number:03d}"
        rows.append({"carrier_id": carrier_id, "carrier_type": row["carrier_type"], "url": row["url"],
                     "retrieved_on": row["retrieved_on"], "license": row["license"], "text": row["text"],
                     "source": row.get("source", ""), "key": row.get("key", "")})
    with (FIELD / "carrier_candidates.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            keep = {k: row[k] for k in ("carrier_id", "carrier_type", "url", "retrieved_on", "license", "text")}
            handle.write(json.dumps(keep, ensure_ascii=False) + "\n")
    with (FIELD / "carrier_review.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["carrier_id", "carrier_type", "url", "license", "chars", "keep", "text"])
        for row in rows:
            writer.writerow([row["carrier_id"], row["carrier_type"], row["url"], row["license"], len(row["text"]), "",
                             row["text"]])
    summary = {}
    for row in rows:
        entry = summary.setdefault(row["carrier_type"], {"candidates": 0, "domains": {}})
        entry["candidates"] += 1
        entry["domains"][row["key"]] = entry["domains"].get(row["key"], 0) + 1
    old = {}
    report_path = FIELD / "scrape_report.json"
    if only and report_path.exists():
        old = json.loads(report_path.read_text(encoding="utf-8")).get("sources", {})
    (FIELD / "scrape_report.json").write_text(json.dumps({"retrieved_on": TODAY, "types": summary,
                                                           "sources": {**old, **report}}, indent=2) + "\n",
                                               encoding="utf-8")
    for kind, entry in summary.items():
        print(f"{kind}: {entry['candidates']} (target {TARGETS[kind]})")


if __name__ == "__main__":
    main()
