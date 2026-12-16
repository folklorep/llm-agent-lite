"""Run a repeatable ASGI concurrency and routing probe without any external model."""
import json
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from fastapi.testclient import TestClient
from desk import create_app

PROBES = [
    ("我不想删除草稿，怎么恢复？", "review"),
    ("I cannot upload missing documents", "review"),
    ("导出电子回单一直失败", "review"),
    ("How do I cancel a phone number update?", "review"),
    ("我想撤销已经上传的资料", "review"),
    ("I deleted my draft by mistake", "review"),
    ("我想补交材料", "OPS-01"),
    ("Check application status", "OPS-02"),
    ("我想更新联系方式", "OPS-03"),
    ("Download a blank form", "OPS-04"),
    ("如何导出电子回单", "OPS-05"),
    ("Delete my unsent draft", "OPS-06"),
]


class Stub:
    def __init__(self):
        self.calls = 0
        self.lock = threading.Lock()

    def chat(self, messages, temperature=0):
        with self.lock:
            self.calls += 1
        time.sleep(0.35)
        evidence = json.loads(messages[-1]["content"])
        return {"content": json.dumps({k: evidence[k] for k in ("id", "quote")})}


def measure():
    with tempfile.TemporaryDirectory() as tmp:
        stub = Stub()
        path = Path(tmp) / "cases.db"
        with TestClient(create_app(path, stub)) as api:
            start = threading.Barrier(12, timeout=15)
            def send(_):
                start.wait()
                r = api.post("/v1/tickets", json=dict(request_id="same-id", question="如何导出电子回单"))
                r.raise_for_status()
                return r.json()
            with ThreadPoolExecutor(max_workers=12) as pool:
                rows = list(pool.map(send, range(12)))
            assert all(r['reason'] == 'verified_extract' for r in rows)
        with TestClient(create_app(path)) as api:
            cases = []
            for i, (q, target) in enumerate(PROBES):
                r = api.post("/v1/tickets", json=dict(request_id=f"probe-{i}", question=q))
                r.raise_for_status()
                row = r.json()
                actual = row["source"]["id"] if row["source"] else row["status"]
                cases.append(dict(question=q, expected=target, actual=actual, reason=row["reason"]))
            cmd = dict(request_id="replay", question="补件后多久到账")
            api.post("/v1/tickets", json=cmd).raise_for_status()
            api.post("/v1/review/replay/resolve").raise_for_status()
            replay = api.post("/v1/tickets", json=cmd).json()["status"]
    return dict(concurrent_requests=len(rows), simulated_calls=stub.calls,
                unique_traces=len({r["trace_id"] for r in rows}), replay_after_close=replay,
                matched=sum(r["expected"] == r["actual"] for r in cases), probes=cases)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true")
    result = measure()
    data = json.dumps(result, indent=2, ensure_ascii=False)
    if parser.parse_args().save:
        Path(__file__).with_name("results").joinpath("desk_after.json").write_text(
            data + "\n", encoding="utf8", newline="\n")
    print(data)
