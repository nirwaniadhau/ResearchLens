import pytest

from app.ingestion.visual_analyzer import (
    IngestionReport, PageCache, RateLimiter, VisualAnalyzer,
    classify_error, page_has_figures, parse_retry_delay,
)


class APIError(Exception):
    def __init__(self, message, code=None):
        super().__init__(message)
        self.code = code


class FakeProvider:
    """Plays back a script of results/exceptions, one per call."""

    def __init__(self, name, script, rpm=0):
        self.name, self.script, self.rpm = name, list(script), rpm
        self.calls = 0

    def describe(self, image_bytes):
        self.calls += 1
        step = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(step, Exception):
            raise step
        return step


def analyzer(*providers, cache=None):
    sleeps = []
    a = VisualAnalyzer(providers, cache=cache, sleep=sleeps.append,
                       clock=lambda: 0.0)
    return a, sleeps


# --- error classification, using the real messages from the failed run ---

def test_parse_retry_delay_formats():
    assert parse_retry_delay("Please retry in 19.7s.") == pytest.approx(19.7)
    assert parse_retry_delay("'retryDelay': '13463s'") == 13463
    assert parse_retry_delay("retry in 3h44m23s") == 3 * 3600 + 44 * 60 + 23
    assert parse_retry_delay("try again in 500ms") == pytest.approx(0.5)
    assert parse_retry_delay("nothing useful") is None


def test_classify_real_gemini_errors():
    per_minute = APIError("429 RESOURCE_EXHAUSTED GenerateRequestsPerMinute"
                          "PerProjectPerModel-FreeTier Please retry in 19.7s", 429)
    per_day = APIError("429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProject"
                       "PerModel-FreeTier 'retryDelay': '13463s'", 429)
    assert classify_error(per_minute) == ("rate_limit", pytest.approx(19.7))
    assert classify_error(per_day)[0] == "exhausted"
    assert classify_error(APIError("503 UNAVAILABLE high demand", 503))[0] == "overloaded"
    assert classify_error(APIError("404 NOT_FOUND model", 404))[0] == "fatal"
    assert classify_error(APIError("400 API key not valid", 400))[0] == "fatal"
    assert classify_error(APIError("400 INVALID_ARGUMENT image too large", 400))[0] == "bad_request"


# --- throttling ---

def test_rate_limiter_spaces_calls():
    now, slept = [0.0], []
    limiter = RateLimiter(5, clock=lambda: now[0],
                          sleep=lambda s: (slept.append(s), now.__setitem__(0, now[0] + s)))
    limiter.wait()            # first call: no wait
    limiter.wait()            # second must wait 60/5 = 12s
    assert slept == [pytest.approx(12.0)]


# --- analyzer behaviour ---

def test_success_is_cached_and_never_called_twice(tmp_path):
    p = FakeProvider("gemini:a", ["A flowchart of the pipeline."])
    a, _ = analyzer(p, cache=PageCache(str(tmp_path)))
    first = a.describe_page(b"page1")
    second = a.describe_page(b"page1")
    assert first.status == "ok" and second.status == "cached"
    assert second.text == "A flowchart of the pipeline." and p.calls == 1


def test_overloaded_then_success_backs_off():
    p = FakeProvider("g", [APIError("503 UNAVAILABLE", 503),
                           APIError("503 UNAVAILABLE", 503), "described"])
    a, sleeps = analyzer(p)
    result = a.describe_page(b"x")
    assert result.status == "ok" and p.calls == 3 and sleeps == [2, 4]


def test_rate_limit_waits_for_server_hint():
    p = FakeProvider("g", [APIError("429 RESOURCE_EXHAUSTED retry in 19.7s", 429),
                           "ok text"])
    a, sleeps = analyzer(p)
    assert a.describe_page(b"x").status == "ok"
    assert sleeps and sleeps[0] == pytest.approx(20.7)


def test_daily_quota_disables_provider_and_falls_back():
    gemini = FakeProvider("gemini", [APIError(
        "429 GenerateRequestsPerDayPerProjectPerModel 'retryDelay': '13463s'", 429)])
    groq = FakeProvider("groq", ["table of results"])
    a, sleeps = analyzer(gemini, groq)
    r1 = a.describe_page(b"p1")
    r2 = a.describe_page(b"p2")
    assert (r1.status, r1.provider) == ("ok", "groq")
    assert gemini.calls == 1          # never retried, never touched again
    assert r2.provider == "groq" and sleeps == []


def test_all_providers_failing_returns_failed_not_exception():
    p = FakeProvider("g", [APIError("503 UNAVAILABLE", 503)])
    a, _ = analyzer(p)
    assert a.describe_page(b"x").status == "failed"


def test_bad_request_skips_page_but_keeps_provider():
    p = FakeProvider("g", [APIError("400 INVALID_ARGUMENT too large", 400), "fine"])
    a, _ = analyzer(p)
    assert a.describe_page(b"bad").status == "failed"
    assert a.describe_page(b"good").status == "ok"     # provider still enabled


def test_no_visual_marker_becomes_empty_text():
    p = FakeProvider("g", ["No significant visual information."])
    a, _ = analyzer(p)
    r = a.describe_page(b"x")
    assert r.status == "no_visual" and r.text == ""


def test_failed_pages_are_not_cached(tmp_path):
    cache = PageCache(str(tmp_path))
    bad = FakeProvider("g", [APIError("503 UNAVAILABLE", 503)])
    a, _ = analyzer(bad, cache=cache)
    assert a.describe_page(b"x").status == "failed"
    assert cache.get(b"x") is None


# --- report ---

def test_report_complete_flag_and_summary():
    r = IngestionReport(total_pages=10, described=2, cached=1, failed_pages=[4])
    assert not r.complete and r.figure_pages == 4
    assert "FAILED PAGES: [4]" in r.summary()
    assert IngestionReport(total_pages=3, described=1).complete


# --- page filter, on generated PDFs ---

pymupdf = pytest.importorskip("pymupdf")


def _pdf(draw):
    doc = pymupdf.open()
    page = doc.new_page()
    draw(page)
    return page


def test_text_only_page_with_header_rule_is_not_a_figure():
    def draw(page):
        page.insert_text((72, 100), "Plain paragraph text. " * 5)
        page.draw_line((72, 60), (500, 60))          # header rule
    assert page_has_figures(_pdf(draw)) is False


def test_large_diagram_is_detected():
    def draw(page):
        for i in range(4):
            page.draw_rect(pymupdf.Rect(80 + i * 110, 200, 160 + i * 110, 300))
        page.draw_line((160, 250), (190, 250))
    assert page_has_figures(_pdf(draw)) is True


def test_embedded_image_is_detected():
    def draw(page):
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 150), False)
        pix.clear_with(120)
        page.insert_image(pymupdf.Rect(100, 200, 400, 420), pixmap=pix)
    assert page_has_figures(_pdf(draw)) is True


# --- circuit breaker and provider order ---

def test_provider_failing_twice_in_a_row_is_skipped_afterwards():
    gemini = FakeProvider("gemini", [APIError("503 UNAVAILABLE", 503)])
    groq = FakeProvider("groq", ["ok text"])
    a, _ = analyzer(gemini, groq)
    for page in (b"p1", b"p2", b"p3", b"p4"):
        assert a.describe_page(page).provider == "groq"
    # 2 pages x 3 attempts, then never touched again
    assert gemini.calls == 6


def test_success_resets_failure_streak():
    gemini = FakeProvider("gemini", [
        APIError("503", 503), APIError("503", 503), APIError("503", 503),
        "fine",
        APIError("503", 503), APIError("503", 503), APIError("503", 503),
        "fine again"])
    groq = FakeProvider("groq", ["from groq"])
    a, _ = analyzer(gemini, groq)
    providers = [a.describe_page(b"p%d" % i).provider for i in range(3)]
    assert providers[0] == "groq"        # page 1 failed over to groq
    assert "gemini" in providers[1]      # gemini was not disabled yet


def test_bad_page_does_not_count_against_provider_health():
    gemini = FakeProvider("gemini", [APIError("400 INVALID_ARGUMENT too large", 400)])
    a, _ = analyzer(gemini)
    for i in range(4):
        a.describe_page(b"bad%d" % i)
    assert [p.name for p in a.available] == ["gemini"]


def test_provider_order_parsing():
    from app.ingestion.visual_analyzer import provider_order
    assert provider_order("groq") == ["groq"]
    assert provider_order("Gemini, groq ,bogus") == ["gemini", "groq"]
    assert provider_order("") == []


def test_request_too_large_is_not_retried_as_rate_limit():
    err = RuntimeError(
        "Error code: 429 - Request too large for model `qwen/qwen3.8-27b` "
        "on output tokens per minute (OTPM): Limit 1000, Requested 1060.")
    err.status_code = 429
    assert classify_error(err) == ("bad_request", None)
