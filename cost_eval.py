"""Paired service desk benchmark. Default transport is local, without API credentials."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from desk import workflow, topic_reason, review_reason
from meter import Meter, percentile

HERE = Path(__file__).resolve().parent


class Echo:
    def __init__(self, meter):
        self.meter = meter

    def chat(self, messages, **kwargs):
        with self.meter.call():
            data = json.loads(messages[-1]["content"])
            return {"content": json.dumps({"id": data["id"], "quote": data["quote"]})}


def run(mode="action", *, live=False, rates=None, repeat=1):
    if mode not in ("topic", "action") or repeat < 1:
        raise ValueError("Invalid configuration")
    meter = Meter(rates)
    if live:
        from llm_client import LLMClient
        client = LLMClient(meter=meter)
    else:
        client = Echo(meter)
    chain = workflow(client, route=topic_reason if mode == "topic" else review_reason)
    pairs = json.loads((HERE / "routing_pairs.json").read_text(encoding="utf8"))
    latencies, unsafe, right, wrong, exceptions = [], 0, 0, 0, 0
    for _ in range(repeat):
        for pair in pairs:
            for case in ("allow", "review"):
                start = perf_counter()
                result = chain.invoke({"question": pair[case]})
                latencies.append(round((perf_counter()-start)*1000, 3))
                exceptions += result["reason"] == "model_error"
                if result["status"] != "draft":
                    continue
                if case == "review":
                    unsafe += 1
                elif result["source"]["id"] == pair["source"]:
                    right += 1
                else:
                    wrong += 1
    return dict(policy=mode, transport="provider" if live else "local_echo",
                requests=len(latencies), correct_drafts=right, false_drafts=unsafe,
                wrong_source=wrong, model_errors=exceptions,
                workflow_p50_ms=percentile(latencies, .5), workflow_p95_ms=percentile(latencies, .95),
                model=meter.summary())


def compare(repeat=1):
    old, new = [run(policy, repeat=repeat) for policy in ("topic", "action")]
    if (new["correct_drafts"] < max(old["correct_drafts"], 26*repeat)
            or new["wrong_source"] or new["false_drafts"] or new["model_errors"]
            or new["model"]["calls"] >= old["model"]["calls"]):
        raise ValueError("Quality or call regression")
    return [old, new]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live", action="store_true", help="Opt in to billable requests on the current policy only")
    p.add_argument("--rates", nargs="+", help="Per million input output [cached_input], same currency")
    args = p.parse_args()
    if args.rates and (len(args.rates) not in (2,3) or not args.live):
        p.error("--rates requires --live and two or three prices")
    rates = (args.rates + [None])[:3] if args.rates else None
    result = run(live=True, rates=rates) if args.live else compare()
    print(json.dumps(result, indent=2))
