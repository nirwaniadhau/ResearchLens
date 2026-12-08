"""
Fault-tolerant visual analysis of PDF pages.

Free-tier vision APIs are rate-limited and sometimes overloaded, so this
module never assumes a call will work:

  * page_has_figures()  only pages with real figures/tables are sent
  * PageCache           a described page is never paid for twice
  * RateLimiter         calls are spaced to stay under the provider's RPM
  * error classification: rate limit -> wait and retry; overloaded ->
                          back off; daily quota / bad key -> stop using
                          that provider for this run
  * VisualAnalyzer      tries providers in order (e.g. Gemini, then Groq
                          vision) and reports failures instead of hiding them
"""

import base64
import hashlib
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

PROMPT_VERSION = "v1"
NO_VISUAL_MARKER = "no significant visual information"

PROMPT = """
You are analyzing a page from a research paper.

Describe the important visual information on this page that
may not be fully captured by OCR/text extraction.

Focus on:
- diagrams and their relationships
- charts and graphs
- tables and their important values
- figures and screenshots
- flowcharts or architectures
- captions and labels
- visual structure that helps understand the research

Do NOT simply repeat normal paragraph text.

Return a concise but informative description in Markdown.

If there is no meaningful visual information, say:
"No significant visual information."
"""


# ----------------------------------------------------------------------
# 1. Which pages deserve a vision call?
# ----------------------------------------------------------------------

def page_has_figures(page, min_image_frac=0.04, min_cluster_frac=0.03,
                     min_cluster_side=40):
    """
    True if the page holds a real image, chart, diagram or table.

    The old check (any image or any drawing) was true for nearly every
    page, because header rules and table borders count as drawings. Here
    an image must cover a meaningful part of the page, and vector drawings
    are grouped into clusters that must be big enough to be a figure.
    """
    import pymupdf

    area = page.rect.width * page.rect.height
    if area <= 0:
        return False

    for info in page.get_image_info():
        r = pymupdf.Rect(info["bbox"])
        if r.width * r.height / area >= min_image_frac:
            return True

    try:
        clusters = page.cluster_drawings()
    except Exception:  # very old PyMuPDF
        return False

    for r in clusters:
        if (r.width >= min_cluster_side and r.height >= min_cluster_side
                and r.width * r.height / area >= min_cluster_frac):
            return True
    return False


# ----------------------------------------------------------------------
# 2. Disk cache: never pay twice for the same page image
# ----------------------------------------------------------------------

class PageCache:
    def __init__(self, directory):
        self.directory = directory
        if directory:
            os.makedirs(directory, exist_ok=True)

    def _path(self, image_bytes):
        key = hashlib.sha1(
            image_bytes + PROMPT_VERSION.encode()
        ).hexdigest()
        return os.path.join(self.directory, key + ".json")

    def get(self, image_bytes):
        if not self.directory:
            return None
        try:
            with open(self._path(image_bytes), encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def put(self, image_bytes, text, provider):
        if not self.directory:
            return
        try:
            with open(self._path(image_bytes), "w", encoding="utf-8") as f:
                json.dump({"text": text, "provider": provider}, f)
        except OSError as error:
            logger.warning("Could not write visual cache: %s", error)


# ----------------------------------------------------------------------
# 3. Rate limiting and error classification
# ----------------------------------------------------------------------

class RateLimiter:
    """Spaces calls at least 60/rpm seconds apart."""

    def __init__(self, rpm, clock=time.monotonic, sleep=time.sleep):
        self.interval = 60.0 / rpm if rpm else 0.0
        self.clock, self.sleep = clock, sleep
        self._last = None

    def wait(self):
        if self._last is not None:
            remaining = self.interval - (self.clock() - self._last)
            if remaining > 3:
                logger.warning("Throttling: waiting %.0fs to respect the "
                               "rate limit", remaining)
            if remaining > 0:
                self.sleep(remaining)
        self._last = self.clock()


_DURATION = re.compile(
    r"(?:retry(?:Delay)?|try again)\D{0,12}?(?=\d)"
    r"(?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)s)?(?:([\d.]+)ms)?", re.I)


def parse_retry_delay(message):
    """Seconds suggested by the API ('retry in 19.7s', 'retryDelay: 13463s')."""
    for match in _DURATION.finditer(message):
        h, m, s, ms = match.groups()
        if h or m or s or ms:
            return (int(h or 0) * 3600 + int(m or 0) * 60
                    + float(s or 0) + float(ms or 0) / 1000)
    return None


def classify_error(error):
    """
    Returns (kind, delay_seconds_or_None) where kind is one of:
      'rate_limit'   per-minute limit: wait, then retry
      'overloaded'   temporary server trouble: back off, then retry
      'exhausted'    daily quota used up: stop using this provider
      'fatal'        bad key / unknown model / no permission: stop using it
      'bad_request'  this page is the problem (e.g. too large): skip the
                     page for this provider, keep using the provider
    """
    text = str(error)
    lower = text.lower()
    code = getattr(error, "code", None) or getattr(error, "status_code", None)
    delay = parse_retry_delay(text)

    # "Request too large ... output tokens per minute: Limit 1000,
    # Requested 1060" comes back as a 429, but waiting never helps: the
    # request itself exceeds the limit. Treat it as a page problem.
    if "request too large" in lower:
        return "bad_request", None

    if code == 429 or "resource_exhausted" in lower or "rate limit" in lower:
        daily = ("perday" in lower or "per day" in lower)
        if daily or (delay is not None and delay > 120):
            return "exhausted", delay
        return "rate_limit", delay
    if code in (500, 502, 503, 504) or "unavailable" in lower \
            or "overloaded" in lower:
        return "overloaded", delay
    if code in (401, 403, 404) or any(
            w in lower for w in ("not_found", "permission_denied",
                                 "api key", "invalid_api_key")):
        return "fatal", None
    if code == 400:
        return "bad_request", None
    return "overloaded", delay  # unknown: treat as transient


class ProviderUnavailable(Exception):
    """Provider should not be used again during this run."""


class PageError(RuntimeError):
    """This page is the problem (e.g. too large), not the provider."""


# ----------------------------------------------------------------------
# 4. Providers
# ----------------------------------------------------------------------

class GeminiProvider:
    def __init__(self, client, model, rpm):
        self.client, self.model = client, model
        self.name = f"gemini:{model}"
        self.rpm = rpm

    def describe(self, image_bytes):
        from google.genai import types
        response = self.client.models.generate_content(
            model=self.model,
            contents=[types.Part.from_bytes(data=image_bytes,
                                            mime_type="image/png"), PROMPT],
        )
        return response.text or ""


class GroqVisionProvider:
    # Free-tier models can cap output tokens per minute (1000 seen for
    # qwen3.x-27b), and a request whose expected output exceeds the cap is
    # rejected outright. Stay under it; override with GROQ_MAX_TOKENS.
    MAX_TOKENS = int(os.getenv("GROQ_MAX_TOKENS", "700"))

    def __init__(self, client, model, rpm):
        self.client, self.model = client, model
        self.name = f"groq:{model}"
        self.rpm = rpm

    def describe(self, image_bytes):
        data_uri = "data:image/png;base64," + base64.b64encode(
            image_bytes).decode()
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": PROMPT},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ]}],
            temperature=0,
            max_completion_tokens=self.MAX_TOKENS,
        )
        return response.choices[0].message.content or ""


def provider_order(value):
    """'gemini,groq' -> ['gemini', 'groq']; unknown names are ignored."""
    names = [n.strip().lower() for n in (value or "").split(",")]
    return [n for n in names if n in ("gemini", "groq")]


def build_default_providers():
    """
    Providers from environment variables:
      VISION_PROVIDERS    order to try, default "gemini,groq". Use "groq"
                          to skip Gemini, or "gemini" to skip Groq.
      GEMINI_API_KEY      needed for Gemini
      GEMINI_MODELS       comma-separated model ids, tried in order
                          (each model has its own free quota)
      GEMINI_RPM          requests/minute to allow (default 5)
      GROQ_API_KEY        needed for the Groq vision fallback
      GROQ_VISION_MODEL   default qwen/qwen3.6-27b; 'off' disables
      GROQ_VISION_RPM     default 10
    """
    providers = []

    for name in provider_order(os.getenv("VISION_PROVIDERS", "gemini,groq")):
        if name == "gemini":
            key = os.getenv("GEMINI_API_KEY")
            if not key:
                continue
            from google import genai
            client = genai.Client(api_key=key)
            rpm = float(os.getenv("GEMINI_RPM", "5"))
            models = os.getenv("GEMINI_MODELS", "gemini-3.8-flash").split(",")
            providers += [GeminiProvider(client, m.strip(), rpm)
                          for m in models if m.strip()]

        elif name == "groq":
            key = os.getenv("GROQ_API_KEY")
            model = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.6-27b")
            if not key or model.lower() == "off":
                continue
            from groq import Groq
            providers.append(GroqVisionProvider(
                Groq(api_key=key), model,
                float(os.getenv("GROQ_VISION_RPM", "10"))))

    return providers


# ----------------------------------------------------------------------
# 5. The analyzer: cache -> providers -> report
# ----------------------------------------------------------------------

@dataclass
class PageResult:
    text: str = ""
    status: str = "failed"          # ok | cached | no_visual | failed
    provider: str = ""


@dataclass
class IngestionReport:
    total_pages: int = 0
    skipped_no_figures: int = 0
    described: int = 0              # fresh provider calls that worked
    cached: int = 0
    no_visual: int = 0              # provider said "nothing meaningful"
    failed_pages: list = field(default_factory=list)
    by_provider: dict = field(default_factory=dict)

    @property
    def figure_pages(self):
        return (self.described + self.cached + self.no_visual
                + len(self.failed_pages))

    @property
    def complete(self):
        return not self.failed_pages

    def summary(self):
        line = (f"Visual analysis: {self.figure_pages} figure page(s) of "
                f"{self.total_pages} -> {self.described} described, "
                f"{self.cached} from cache, {self.no_visual} no visual, "
                f"{len(self.failed_pages)} failed")
        if self.by_provider:
            line += " | providers: " + ", ".join(
                f"{k}={v}" for k, v in self.by_provider.items())
        if self.failed_pages:
            line += f" | FAILED PAGES: {self.failed_pages}"
        return line


class VisualAnalyzer:
    def __init__(self, providers, cache=None, max_attempts=3,
                 sleep=time.sleep, clock=time.monotonic, max_wait=65,
                 max_consecutive_failures=2):
        self.providers = list(providers)
        self.cache = cache or PageCache(None)
        self.max_attempts = max_attempts
        self.sleep, self.max_wait = sleep, max_wait
        self._limiters = {p.name: RateLimiter(p.rpm, clock, sleep)
                          for p in self.providers}
        self._disabled = {}          # provider name -> reason
        self._streak = {p.name: 0 for p in self.providers}
        self.max_consecutive_failures = max_consecutive_failures

    @property
    def available(self):
        return [p for p in self.providers if p.name not in self._disabled]

    def _call(self, provider, image_bytes):
        """One provider, with retries. Raises ProviderUnavailable or Exception."""
        last_error = None
        for attempt in range(1, self.max_attempts + 1):
            self._limiters[provider.name].wait()
            try:
                return provider.describe(image_bytes)
            except Exception as error:
                kind, delay = classify_error(error)
                if kind in ("exhausted", "fatal"):
                    raise ProviderUnavailable(f"{kind}: {error}") from error
                if kind == "bad_request":
                    raise PageError(f"bad request: {error}") from error
                last_error = error
                if attempt == self.max_attempts:
                    break
                wait = min(delay + 1 if delay else 2 ** attempt,
                           self.max_wait)
                logger.warning("%s %s (attempt %d/%d), waiting %.0fs",
                               provider.name, kind, attempt,
                               self.max_attempts, wait)
                self.sleep(wait)
        raise RuntimeError(f"{provider.name} failed: {last_error}")

    def describe_page(self, image_bytes):
        cached = self.cache.get(image_bytes)
        if cached is not None:
            return PageResult(cached["text"],
                              "cached" if cached["text"] else "no_visual",
                              cached.get("provider", ""))

        for provider in self.available:
            try:
                text = self._call(provider, image_bytes).strip()
            except ProviderUnavailable as error:
                self._disabled[provider.name] = str(error)
                logger.warning("Disabling %s for this run: %s",
                               provider.name, error)
                continue
            except PageError as error:
                logger.warning("%s cannot handle this page: %s",
                               provider.name, error)
                continue
            except Exception as error:
                logger.warning("%s gave up on this page: %s",
                               provider.name, error)
                self._streak[provider.name] += 1
                if self._streak[provider.name] >= self.max_consecutive_failures:
                    self._disabled[provider.name] = (
                        f"failed {self._streak[provider.name]} pages in a row")
                    logger.warning("Skipping %s for the rest of this run "
                                   "(%s)", provider.name,
                                   self._disabled[provider.name])
                continue

            self._streak[provider.name] = 0

            if text.lower().startswith(NO_VISUAL_MARKER) or not text:
                text, status = "", "no_visual"
            else:
                status = "ok"
            self.cache.put(image_bytes, text, provider.name)
            return PageResult(text, status, provider.name)

        return PageResult("", "failed", "")


def create_visual_analyzer(cache_dir=None):
    """Analyzer configured from environment variables (see build_default_providers)."""
    cache_dir = cache_dir or os.getenv("VISUAL_CACHE_DIR",
                                       "vectorstore/visual_cache")
    return VisualAnalyzer(build_default_providers(), PageCache(cache_dir))
