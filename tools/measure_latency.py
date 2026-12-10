"""
Measure end to end latency of a deployed /score endpoint.

  python tools/measure_latency.py https://<app>.<region>.azurecontainerapps.io -n 100
  python tools/measure_latency.py http://localhost:8000 -n 100

Reports client side latency (what a caller sees, includes network and TLS) and
server side processing time (X-Process-Time-Ms header), so the two can be told
apart. The first request is timed separately: run the script after the app has
been idle long enough to scale to zero and that number is the cold start.
Writes a JSON summary to assets/latency_<label>.json.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import httpx

SAMPLES = [
    {"customer": "C1093826151", "merchant": "M348934600", "age": "4", "gender": "M",
     "category": "es_transportation", "amount": 4.55},
    {"customer": "C352968107", "merchant": "M348934600", "age": "2", "gender": "M",
     "category": "es_transportation", "amount": 39.68},
    {"customer": "C2113737065", "merchant": "M480139044", "age": "2", "gender": "F",
     "category": "es_health", "amount": 466.35},
    {"customer": "C1760492708", "merchant": "M1823072687", "age": "3", "gender": "F",
     "category": "es_transportation", "amount": 12.0},
]


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base_url")
    ap.add_argument("-n", type=int, default=100)
    ap.add_argument("--label", default="run")
    a = ap.parse_args()
    url = a.base_url.rstrip("/")

    with httpx.Client(timeout=120) as c:
        t0 = time.perf_counter()
        first = c.get(f"{url}/health")
        first_ms = (time.perf_counter() - t0) * 1000
        first.raise_for_status()

        client_ms, server_ms = [], []
        for i in range(a.n):
            payload = {"step": 180 + i // 10, **SAMPLES[i % len(SAMPLES)]}
            t0 = time.perf_counter()
            r = c.post(f"{url}/score", json=payload)
            client_ms.append((time.perf_counter() - t0) * 1000)
            r.raise_for_status()
            server_ms.append(float(r.headers.get("x-process-time-ms", "nan")))

    out = {
        "url": url, "requests": a.n,
        "first_request_ms": round(first_ms, 1),
        "client_median_ms": round(statistics.median(client_ms), 1),
        "client_p95_ms": round(pct(client_ms, 0.95), 1),
        "server_median_ms": round(statistics.median(server_ms), 2),
        "server_p95_ms": round(pct(server_ms, 0.95), 2),
    }
    print(json.dumps(out, indent=2))
    Path("assets").mkdir(exist_ok=True)
    Path(f"assets/latency_{a.label}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
