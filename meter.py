"""Per-call counters. Never retain messages, credentials, responses or exception text."""
from contextlib import contextmanager
from decimal import Decimal
from math import ceil
from threading import Lock
from time import perf_counter


def tokens(usage):
    if not isinstance(usage, dict):
        return None
    prompt, output = usage.get("prompt_tokens"), usage.get("completion_tokens")
    details = usage.get("prompt_tokens_details")
    hit = usage.get("prompt_cache_hit_tokens", details.get("cached_tokens") if isinstance(details, dict) else None)
    if not all(type(n) is int and n >= 0 for n in (prompt, output)):
        return None
    if hit is not None and (type(hit) is not int or not 0 <= hit <= prompt):
        return None
    return prompt, output, hit


def price(counts, rates):
    """Unit rates per million (input, output, optional discounted cached input)."""
    if counts is None or rates is None:
        return None
    prompt, output, cached = counts
    normal, generated, discount = rates
    if discount is not None and cached is None:
        return None
    hits = cached or 0
    return ((prompt - hits)*normal + hits*(normal if discount is None else discount)
            + output*generated) / Decimal(1_000_000)


def percentile(values, p):
    return sorted(values)[ceil(len(values)*p)-1] if values else None


class Meter:
    def __init__(self, rates=None):
        self.rates = None
        if rates is not None:
            normal, output, cached = rates
            self.rates = (Decimal(str(normal)), Decimal(str(output)),
                          None if cached is None else Decimal(str(cached)))
            if any(not r.is_finite() or r < 0 for r in self.rates if r is not None):
                raise ValueError("Rates must be finite and non-negative")
        self._records = []
        self._lock = Lock()

    @contextmanager
    def call(self):
        start = perf_counter()
        record = {}
        ok = False
        try:
            yield record
            ok = True
        finally:
            elapsed = round((perf_counter()-start)*1000, 3)
            with self._lock:
                self._records.append((ok, elapsed, tokens(record.get("usage"))))

    def summary(self):
        with self._lock:
            rows = self._records.copy()
        elapsed = [r[1] for r in rows]
        known = [r[2] for r in rows if r[2] is not None]
        prices = [price(r[2], self.rates) for r in rows]
        complete = self.rates is not None and None not in prices
        return dict(calls=len(rows), failed=sum(not r[0] for r in rows),
                    p50_ms=percentile(elapsed, .5), p95_ms=percentile(elapsed, .95),
                    missing_usage=len(rows)-len(known),
                    known_prompt_tokens=sum(t[0] for t in known),
                    known_completion_tokens=sum(t[1] for t in known),
                    estimated_cost=str(sum(prices, Decimal(0))) if complete else None)
