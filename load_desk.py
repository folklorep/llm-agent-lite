"""End-to-end HTTP probe. Loopback, temporary database, no external inference."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPConnection
import json
from math import ceil
from pathlib import Path
import platform
import socket
import sqlite3
from tempfile import TemporaryDirectory
import threading
from time import monotonic, perf_counter, sleep

import uvicorn
from desk import create_app

CASES = [
    ("怎么删除草稿？", "OPS-06"), ("怎么保存草稿？", None),
    ("How do I update my phone number?", "OPS-03"), ("Delete my receipt", None),
    ("申请进度怎么查", "OPS-02"), ("编辑草稿", None),
    ("Export an electronic receipt", "OPS-05"), ("Keep my draft", None),
]


@contextmanager
def service(path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(create_app(path), log_level="error",
                                               access_log=False, loop="asyncio", http="h11"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            end = monotonic() + 15
            while not server.started:
                if not thread.is_alive() or monotonic() > end:
                    raise RuntimeError("Local server failed to start")
                sleep(0.02)
            yield port
        finally:
            server.should_exit = True
            thread.join(timeout=10)
            if thread.is_alive():
                raise RuntimeError("Local server failed to stop")


def post(conn, key, question):
    data = json.dumps(dict(request_id=key, question=question), ensure_ascii=False).encode()
    conn.request("POST", "/v1/tickets", data, {"Content-Type": "application/json"})
    response = conn.getresponse()
    body = response.read()
    if response.status != 200:
        raise RuntimeError(f"HTTP {response.status} for {key}")
    result = json.loads(body)
    if result["request_id"] != key:
        raise ValueError("Response ID mismatch")
    return result


def measure(port, count, users, replay=False):
    if users < 1 or count < users or count % users:
        raise ValueError("Request count must be a positive multiple of users")
    prefix = f"load-{users}-{int(replay)}"
    start = []
    barrier = threading.Barrier(users, action=lambda: start.append(perf_counter()), timeout=20)

    def worker(index):
        conn = HTTPConnection("127.0.0.1", port, timeout=10)
        records = []
        try:
            post(conn, f"warm-{prefix}-{index}", CASES[0][0])
            barrier.wait()
            for i in range(index, count, users):
                item = 0 if replay else i
                question, expected = CASES[item % len(CASES)]
                t = perf_counter()
                r = post(conn, f"{prefix}-{item}", question)
                end = perf_counter()
                if (r["source"] or {}).get("id") != expected or r["status"] != (
                        "draft" if expected else "review"):
                    raise ValueError(f"Unexpected routing at {i}")
                records.append(((end-t)*1000, r["trace_id"], end))
        finally:
            conn.close()
        return records

    with ThreadPoolExecutor(users) as pool:
        calls = [r for block in pool.map(worker, range(users)) for r in block]
    elapsed = max(r[2] for r in calls) - start[0]
    times = sorted(r[0] for r in calls)
    traces = len({r[1] for r in calls})
    if len(times) != count or traces != (1 if replay else count):
        raise ValueError("Unexpected number of unique responses")
    return dict(scenario="same_id" if replay else "unique_ids", clients=users,
                requests=count, http_200=count, unique_traces=traces,
                requests_per_second=round(count/elapsed, 2),
                latency_ms={f"p{p}": round(times[ceil(p*count/100)-1], 3) for p in (50, 95, 99)})


def benchmark(count):
    with TemporaryDirectory() as folder:
        db = Path(folder) / "probe.db"
        with service(db) as port:
            runs = [measure(port, count, 1), measure(port, count, 8), measure(port, count, 8, True)]
        conn = sqlite3.connect(db)
        try:
            rows = conn.execute("SELECT COUNT(*) FROM tickets WHERE request_id LIKE 'load-%'").fetchone()[0]
        finally:
            conn.close()
        if rows != count * 2 + 1:
            raise ValueError(f"Unexpected persisted row count {rows}")
    return {"transport": "HTTP/1.1 loopback, keep-alive, one warm-up per client per run",
            "mode": "local extraction, single Uvicorn process, temporary SQLite, no model",
            "system": platform.system(), "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version, "uvicorn": uvicorn.__version__,
            "runs": runs, "persisted_excluding_warmups": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=160, help="Per run, divisible by eight")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    report = json.dumps(benchmark(args.count), indent=2)
    print(report)
    if args.save:
        Path(__file__).with_name("results").joinpath("load.json").write_text(
            report + "\n", encoding="utf8", newline="\n")
