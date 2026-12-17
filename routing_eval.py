"""Counterfactual routing comparisons on bilingual, synthetic development pairs."""
import argparse
import json
from pathlib import Path

from desk import compare_routes, workflow

HERE = Path(__file__).resolve().parent


def summarize(pairs, version):
    good = unsafe = complete = wrong = 0
    for pair in pairs:
        allow = pair["allow"][version]
        review = pair["review"][version]
        ok = allow["source"] == pair["source"] and allow["status"] == "draft"
        bad = review["status"] == "draft"
        unsafe += bad
        good += ok
        wrong += not ok and allow["status"] == "draft"
        complete += ok and not bad
    return dict(correct_drafts=good, false_drafts=unsafe, wrong_source=wrong,
                extra_reviews=len(pairs)-good-wrong, complete_pairs=complete)


def report():
    chain = workflow()
    inputs = json.loads((HERE / "routing_pairs.json").read_text(encoding="utf8"))
    pairs = []
    for i, item in enumerate(inputs, 1):
        pair = dict(id=i, source=item["source"])
        for key in ("allow", "review"):
            q = item[key]
            result = compare_routes(q)
            actual = chain.invoke({"question": q})
            predicted = result["after"]
            if (actual["status"], actual["reason"], (actual["source"] or {}).get("id")) != (
                    predicted["status"], predicted["reason"], predicted["source"]):
                raise ValueError(f"Preview differs from local workflow for pair {i} {key}")
            pair[key] = dict(question=q, **result)
        pairs.append(pair)
    return {"baseline": "4fb1746", "pairs": pairs, "size": len(pairs),
            "summary": {k: summarize(pairs, k) for k in ("before", "after")}}


def artifacts(data):
    compact = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    page = (HERE / "routing.template").read_text(encoding="utf8").replace("__PAIRS__", compact)
    return {"results/routing.json": json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            "routing_lab.html": page}


def gate(data):
    # Count both false accepts and unnecessary escalations. Rejecting everything cannot pass.
    now = data["summary"]["after"]
    if data["size"] < 28 or now["false_drafts"] or now["wrong_source"] or now["extra_reviews"] > 2:
        raise ValueError("Routing regression: inspect results per pair before release")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = report()
    print(data["summary"])
    gate(data)
    for file, content in artifacts(data).items():
        if args.write:
            (HERE / file).write_text(content, encoding="utf8", newline="\n")
        elif (HERE / file).read_text(encoding="utf8") != content:
            raise SystemExit(f"Stale artifact {file}. Review with python routing_eval.py --write")
