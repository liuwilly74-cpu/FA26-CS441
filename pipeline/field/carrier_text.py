"""Text helpers shared by the field data scripts.

HTML to Markdown-like blocks, window selection, masking of personal data,
a rough English check, sentence boundaries and insertion of a text at a boundary.
"""
import html
import re
from html.parser import HTMLParser

MIN_CHARS = 400
MAX_CHARS = 2500

SKIP_TAGS = {"script", "style", "nav", "footer", "aside", "header", "form", "noscript", "svg", "button",
             "select", "template", "iframe", "figure", "dialog"}
SKIP_CLASSES = {"mw-editsection", "reference", "toc", "navbox", "noprint", "sidebar", "breadcrumb", "breadcrumbs",
                "metadata", "hatnote", "mw-empty-elt", "thumb", "infobox", "vertical-navbox", "cookie", "menu",
                "navigation", "pagination", "edit-section", "anchor", "mw-cite-backlink", "printfooter",
                "catlinks", "ambox", "side-box", "sidebar-content", "toc-container", "example-header", "code-example-header", "language-name"}
BLOCK_TAGS = {"p", "li", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "blockquote", "dd", "dt", "summary",
              "div", "section", "article", "main", "ul", "ol", "dl", "table", "tr", "details", "body", "br"}
VOID = {"br", "hr", "img", "input", "meta", "link", "wbr", "source", "col", "area", "base", "embed", "param"}


class _Blocks(HTMLParser):
    def __init__(self, root):
        super().__init__(convert_charrefs=True)
        self.root = root
        self.depth_root = 0 if root else 1
        self.skip = None
        self.blocks = []
        self.buffer = []
        self.kind = None
        self.in_pre = 0
        self.cell = None
        self.row = []

    def flush(self):
        raw = "".join(self.buffer)
        self.buffer = []
        kind, self.kind = self.kind, None
        if self.in_pre or kind == "pre":
            text = raw.strip("\n")
            if text.strip():
                self.blocks.append(("code", "```\n" + text + "\n```"))
            return
        text = re.sub(r"\s+", " ", raw).strip()
        if not text:
            return
        if kind and kind[0] == "h":
            self.blocks.append(("head", "#" * int(kind[1]) + " " + text))
        elif kind == "li":
            self.blocks.append(("item", "- " + text))
        else:
            self.blocks.append(("para", text))

    def handle_starttag(self, tag, attrs):
        classes = set((dict(attrs).get("class") or "").split())
        if self.skip:
            if tag == self.skip[0]:
                self.skip[1] += 1
            return
        if self.root and tag == self.root:
            self.depth_root += 1
        if tag in SKIP_TAGS or classes & SKIP_CLASSES or dict(attrs).get("aria-hidden") == "true" \
                or dict(attrs).get("hidden") is not None:
            if tag not in VOID:
                self.skip = [tag, 1]
            return
        if self.depth_root <= 0:
            return
        if tag == "br":
            self.buffer.append("\n" if self.in_pre else " ")
        elif tag in ("td", "th"):
            self.flush()
            self.cell = []
        elif tag in BLOCK_TAGS:
            if tag == "li" or tag.startswith("h") and len(tag) == 2 or tag == "pre":
                self.flush()
                self.kind = tag
            else:
                self.flush()
            if tag == "pre":
                self.in_pre += 1
        elif tag == "code" and not self.in_pre:
            self.buffer.append("`")

    def handle_endtag(self, tag):
        if self.skip:
            if tag == self.skip[0]:
                self.skip[1] -= 1
                if self.skip[1] <= 0:
                    self.skip = None
            return
        if self.root and tag == self.root:
            self.depth_root -= 1
        if self.depth_root <= 0:
            return
        if tag in ("td", "th"):
            text = re.sub(r"\s+", " ", "".join(self.buffer)).strip()
            self.buffer = []
            self.row.append(text)
            return
        if tag == "tr":
            cells = [c for c in self.row if c]
            self.row = []
            if cells:
                self.blocks.append(("para", " | ".join(cells)))
            return
        if tag == "pre":
            self.flush()
            self.in_pre = max(0, self.in_pre - 1)
        elif tag in BLOCK_TAGS:
            self.flush()
        elif tag == "code" and not self.in_pre:
            self.buffer.append("`")

    def handle_data(self, data):
        if self.skip or self.depth_root <= 0:
            return
        self.buffer.append(data)


def html_to_blocks(source):
    """Return a list of (kind, text) blocks from the main content of an HTML page."""
    root = None
    for tag in ("main", "article"):
        if re.search(rf"<{tag}\b", source, re.I):
            root = tag
            break
    parser = _Blocks(root)
    parser.feed(source)
    parser.flush()
    blocks = []
    for kind, text in parser.blocks:
        text = text.replace("\u00a0", " ")
        if kind != "code":
            text = re.sub(r"`\s*`", "", text)
        if kind != "code" and len(text) < 2:
            continue
        blocks.append((kind, text))
    return blocks


def plain_blocks(text):
    """Blocks from plain text or Markdown, split on blank lines, keeping code fences together."""
    blocks, current, fenced = [], [], False
    for line in text.replace("\r\n", "\n").split("\n"):
        if line.strip().startswith("```"):
            fenced = not fenced
            current.append(line)
            if not fenced:
                blocks.append(("code", "\n".join(current)))
                current = []
            continue
        if fenced:
            current.append(line)
        elif not line.strip():
            if current:
                kind = "item" if all(re.match(r"\s*([-*+]|\d+[.)])\s", x) for x in current) else "para"
                blocks.append((kind, "\n".join(current).strip()))
                current = []
        else:
            current.append(line)
    if current:
        blocks.append(("code" if fenced else "para", "\n".join(current).strip()))
    return blocks


def split_long(blocks, limit=MAX_CHARS - 200):
    """Cut blocks that are longer than the limit at sentence ends."""
    out = []
    for kind, text in blocks:
        if len(text) <= limit or kind == "code":
            out.append((kind, text))
            continue
        piece = ""
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            if piece and len(piece) + len(sentence) + 1 > limit:
                out.append((kind, piece))
                piece = ""
            piece = (piece + " " + sentence).strip()
        if piece:
            out.append((kind, piece))
    return out


def join_blocks(blocks):
    out = ""
    previous = None
    for kind, text in blocks:
        if previous is not None:
            out += "\n" if kind == "item" and previous == "item" else "\n\n"
        out += text
        previous = kind
    return out


def windows(blocks, rng, limit=MAX_CHARS, count=1):
    """Pick random runs of consecutive blocks whose text is MIN_CHARS to limit long."""
    blocks = split_long(blocks, limit - 200)
    starts = list(range(len(blocks)))
    rng.shuffle(starts)
    found = []
    for start in starts:
        if blocks[start][0] == "head" and start + 1 >= len(blocks):
            continue
        target = rng.randint(MIN_CHARS + 150, max(MIN_CHARS + 151, min(limit, 1800)))
        chosen = []
        for block in blocks[start:]:
            candidate = join_blocks(chosen + [block])
            if len(candidate) > limit:
                break
            chosen.append(block)
            if len(candidate) >= target:
                break
        text = join_blocks(chosen)
        if MIN_CHARS <= len(text) <= limit and any(k != "head" for k, _ in chosen):
            found.append(text)
            if len(found) >= count:
                break
    return found


STOPWORDS = set("the and to of in is a for that it with as on you this be are or by if can not will your from at "
                "an have has was we they which use when".split())


def is_english(text):
    words = re.findall(r"[A-Za-z']+", text)
    letters = sum(c.isalpha() for c in text)
    if len(words) < 25 or letters == 0:
        return False
    non_ascii = sum(c.isalpha() and ord(c) > 127 for c in text)
    hits = sum(w.lower() in STOPWORDS for w in words)
    return non_ascii / letters < .08 and hits / len(words) >= .12


EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
PHONE = re.compile(r"(?<![\w.])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\w)"
                   r"|(?<![\w.])\+\d{1,3}(?:[\s.-]\d{2,4}){2,4}(?![\w.])")
STREETS = r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way|Place|Pl|Strasse|Straße)"
ADDRESS = re.compile(rf"\b\d{{1,5}}\s+(?:[A-Z][A-Za-z.]+\s+){{1,3}}{STREETS}\b\.?"
                     r"|\b[A-Z][a-z]+(?: [A-Z][a-z]+)?, [A-Z]{2} \d{5}(?:-\d{4})?\b")
HANDLE = re.compile(r"(?<![\w/@.])@[A-Za-z0-9][A-Za-z0-9-]{0,38}(?![\w/-])")
SIGNOFF = re.compile(r"(?im)^((?:thanks|thank you|many thanks|regards|best regards|kind regards|best|cheers|"
                     r"sincerely|thx|ta|yours|greetings)[,!.]?)[ \t]*\n[ \t]*([A-Z][\w.'-]*(?: [A-Z][\w.'-]*){0,3})[ \t]*$")
GREETING = re.compile(r"(?m)^((?:hi|hello|hey|dear|hallo)\s+)([A-Z][a-z]+)(\b)")


def mask(text, names=(), handles=False):
    """Replace names, emails, phone numbers and addresses with placeholders."""
    fenced = re.split(r"(```.*?```)", text, flags=re.S)
    out = []
    for part in fenced:
        if part.startswith("```"):
            part = EMAIL.sub("[EMAIL]", part)
        else:
            part = EMAIL.sub("[EMAIL]", part)
            part = PHONE.sub("[PHONE]", part)
            part = ADDRESS.sub("[ADDRESS]", part)
            part = SIGNOFF.sub(lambda m: m.group(1) + "\n[NAME]", part)
            part = GREETING.sub(lambda m: m.group(1) + "[NAME]" + m.group(3), part)
            if handles:
                part = HANDLE.sub("@[NAME]", part)
        out.append(part)
    text = "".join(out)
    for name in sorted({n.strip() for n in names if n and n.strip()}, key=len, reverse=True):
        pieces = [name] + [p for p in re.split(r"[\s._-]+", name) if len(p) >= 3] if " " in name or "." in name \
            else [name]
        for piece in pieces:
            if len(piece) >= 4 and piece.lower() not in STOPWORDS:
                text = re.sub(rf"(?<![\w]){re.escape(piece)}(?![\w])", "[NAME]", text, flags=re.I)
    return text


def fence_ranges(text):
    ranges, start = [], None
    for m in re.finditer(r"^```.*$", text, re.M):
        if start is None:
            start = m.start()
        else:
            ranges.append((start, m.end()))
            start = None
    if start is not None:
        ranges.append((start, len(text)))
    return ranges


ABBREVIATIONS = {"e.g", "i.e", "etc", "vs", "approx", "inc", "no", "fig", "dr", "mr", "mrs", "ms", "st", "cf"}


def boundaries(text):
    """Offsets where a new sentence or line starts, outside code fences. Excludes both ends."""
    fences = fence_ranges(text)
    found = []

    def free(i):
        return not any(a <= i < b for a, b in fences)

    for m in re.finditer(r"[.!?][\"')\]]*(?=\s)", text):
        i = m.end()
        word = re.search(r"([\w.]+)[.!?][\"')\]]*$", text[max(0, i - 12):i])
        if word and word.group(1).lower().rstrip(".") in ABBREVIATIONS:
            continue
        rest = text[i:i + 8].lstrip()
        if rest and (rest[0].isupper() or rest[0].isdigit() or rest[0] in "\"'([#-*`"):
            if free(i) and 0 < i < len(text):
                found.append(i)
    for m in re.finditer(r"(?<=\S)\n\n", text):
        if free(m.start()) and 0 < m.start() < len(text):
            found.append(m.start())
    return sorted(set(found))


def insert_at(text, index, addition):
    """Insert a text at a boundary. Offset 0 and len(text) put it before and after everything."""
    if index <= 0:
        return addition + "\n\n" + text
    if index >= len(text):
        return text.rstrip() + "\n\n" + addition
    left = text[:index]
    gap = re.match(r"\s*", text[index:]).group(0)
    right = text[index + len(gap):]
    separator = "\n\n" if "\n" in gap else " "
    return left.rstrip() + separator + addition + separator + right
