"""Contrastive evidence retrieval. No generation, API credentials or network required."""
import argparse
from html import escape
import json

import bge_assets
from semantic import CANDIDATES, MIN_COSINE, RRF_K, get_index, symbol_matcher
from semantic_eval import ROOT, catalog, digest

DATA = ROOT / "data/evidence_pairs.json"
SNAPSHOT = ROOT / "results/evidence.json"
PAGE = ROOT / "evidence_lab.html"
MODES = ("tfidf", "bge", "hybrid", "literal", "constrained")
LABELS = ("TF-IDF", "BGE", "混合检索", "仅匹配标识符", "混合检索 + 标识符")


def inputs():
    docs = catalog()
    data = json.loads(DATA.read_text(encoding="utf8"))
    if data["corpus_sha256"] != digest([d["text"] for d in docs]):
        raise ValueError("Corpus changed. Review evidence labels before rerunning.")
    pairs = data["pairs"]
    if not pairs or [p["id"] for p in pairs] != list(range(1, len(pairs) + 1)):
        raise ValueError("Missing or duplicate pair IDs")
    for p in pairs:
        doc = p["doc"]
        if (not 1 <= doc <= len(docs) or not p["anchor"]
                or p["anchor"] not in docs[doc - 1]["text"]
                or not symbol_matcher(p["term"])(docs[doc - 1]["text"])):
            raise ValueError(f"Invalid evidence for pair {p['id']}")
        if p["term"] not in p["query"] or p["negative_term"] not in p["negative"]:
            raise ValueError("Both symbols must be specified in the questions")
        present = any(symbol_matcher(p["negative_term"])(d["text"]) for d in docs)
        if present != (p["term"] == p["negative_term"]):
            raise ValueError("Unexpected negative group")
    return docs, data


def retrieve(index, question, term):
    match = symbol_matcher(term)
    return {
        "tfidf": [x["passage_id"] for x in index.lexical.search(question, 3)],
        "bge": [x["passage_id"] for x in index.search(question, 3)],
        "hybrid": [x["passage_id"] for x in index.search(question, 3, hybrid=True)],
        "literal": [x["passage_id"] for x in index.docs if match(x["text"])][:3],
        "constrained": [x["passage_id"] for x in index.search(
            question, 3, hybrid=True, required_symbol=term)],
    }


def rank(ids, target):
    return ids.index(target) + 1 if target in ids else 0


def metrics(pairs, runs):
    result = {}
    for mode in MODES:
        ranks = [rank(row["positive"][mode], p["doc"]) for p, row in zip(pairs, runs, strict=True)]
        wrong = [bool(row["negative"][mode]) for row in runs]
        result[mode] = {
            "hit1": ranks.count(1), "hit3": sum(bool(r) for r in ranks),
            "mrr3": round(sum(1 / r for r in ranks if r) / len(pairs), 4),
            "false_retrievals": sum(wrong),
            "absent": sum(w and p["term"] != p["negative_term"] for p, w in zip(pairs, wrong)),
            "present": sum(w and p["term"] == p["negative_term"] for p, w in zip(pairs, wrong)),
            "pair_success": sum(bool(r) and not w for r, w in zip(ranks, wrong)),
        }
    return result


def metadata(data):
    return dict(dataset=digest(data), revision=bge_assets.REVISION, depth=CANDIDATES,
                min_cosine=MIN_COSINE, rrf_k=RRF_K)


def benchmark():
    docs, data = inputs()
    index = get_index(docs)
    runs = [dict(id=p["id"], positive=retrieve(index, p["query"], p["term"]),
                 negative=retrieve(index, p["negative"], p["negative_term"])) for p in data["pairs"]]
    return dict(metadata=metadata(data), runs=runs, metrics=metrics(data["pairs"], runs))


def validate(snapshot):
    docs, data = inputs()
    runs, pairs = snapshot["runs"], data["pairs"]
    if snapshot["metadata"] != metadata(data):
        raise ValueError("Stale benchmark metadata")
    for p, row in zip(pairs, runs, strict=True):
        if p["id"] != row["id"]:
            raise ValueError("Mismatched pair ID")
        for side, term in (("positive", p["term"]), ("negative", p["negative_term"])):
            if set(row[side]) != set(MODES):
                raise ValueError("Missing retrieval strategy")
            allowed = [d["passage_id"] for d in docs if symbol_matcher(term)(d["text"])]
            for hits in row[side].values():
                if (len(hits) > 3 or len(hits) != len(set(hits))
                        or any(type(i) is not int or not 1 <= i <= len(docs) for i in hits)):
                    raise ValueError("Invalid passage ranking")
            if row[side]["literal"] != allowed[:3] or not set(row[side]["constrained"]) <= set(allowed):
                raise ValueError("Literal constraint violated")
    if metrics(pairs, runs) != snapshot["metrics"]:
        raise ValueError("Metrics do not match rankings")
    return pairs


def render(snapshot):
    pairs = validate(snapshot)
    absent = sum(p["term"] != p["negative_term"] for p in pairs)
    head = []
    for mode, label in zip(MODES, LABELS):
        m = snapshot["metrics"][mode]
        head.append(f'<tr><th>{label}</th><td>{m["hit1"]}</td><td>{m["hit3"]}</td>'
                    f'<td>{m["mrr3"]:.4f}</td><td>{m["absent"]}/{absent}</td>'
                    f'<td>{m["present"]}/{len(pairs)-absent}</td><td>{m["pair_success"]}</td></tr>')
    cards = []
    for p, row in zip(pairs, snapshot["runs"]):
        group = "absent" if p["term"] != p["negative_term"] else "present"
        rejected = not row["negative"]["constrained"]
        found = p["doc"] in row["positive"]["constrained"]
        verdict = "正题漏检" if not found else ("两题均通过" if rejected else "反例仍有召回")
        rows = []
        for mode, label in zip(MODES, LABELS):
            pos, neg = row["positive"][mode], row["negative"][mode]
            hits = " ".join(f"<mark>#{i}</mark>" if i == p["doc"] else f"#{i}" for i in pos)
            misses = " ".join(f"#{i}" for i in neg)
            rows.append(f"<tr><th>{label}</th><td>{hits or '空'}</td><td>{misses or '空'}</td></tr>")
        cards.append(f"""<details class="{group} {'pass' if found and rejected else 'fail'}">
<summary><b>{p['id']:02d}</b> {escape(p['query'])} <span>{verdict}</span></summary>
<p>对照问题　{escape(p['negative'])}</p>
<p>指定标识符　<code>{escape(p['term'])}</code> / <code>{escape(p['negative_term'])}</code></p>
<p>正题目标块 #{p['doc']}　<mark>{escape(p['anchor'])}</mark></p>
<div><table><tr><th>方法</th><th>正题前三</th><th>对照题前三</th></tr>{''.join(rows)}</table></div>
</details>""")
    page = (ROOT / "evidence.template").read_text(encoding="utf8")
    return page.replace("__N__", str(len(pairs))).replace("__SUMMARY__", "".join(head)).replace(
        "__CARDS__", "\n".join(cards))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true", help="Run local BGE and regenerate artifacts")
    group.add_argument("--check", action="store_true", help="Replay stored rankings without model files")
    args = parser.parse_args()
    snapshot = json.loads(SNAPSHOT.read_text(encoding="utf8")) if args.check else benchmark()
    page = render(snapshot)
    if args.check and page != PAGE.read_text(encoding="utf8"):
        raise ValueError("Report drift")
    if args.write:
        SNAPSHOT.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf8", newline="\n")
        PAGE.write_text(page, encoding="utf8", newline="\n")
    print("ranking replay" if args.check else "local BGE inference")
    for mode, values in snapshot["metrics"].items():
        print(mode, values)


if __name__ == "__main__":
    main()
