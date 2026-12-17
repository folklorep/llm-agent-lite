"""Reproduce the four local retrieval runs, or compare one free-text query."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import bge_assets
from eval_retrieval import load_corpus, load_questions, retrieve_keyword
from semantic import (CANDIDATES, MAX_TOKENS, MIN_COSINE, OVERLAP, RRF_K, Encoder,
                      LocalIndex, get_index)

ROOT = Path(__file__).resolve().parent
ENGINES = ("keyword", "vector", "semantic", "hybrid")
PROBES = (
    "如何腌制四川泡菜？", "广州下周会下雨吗？", "怎么把照片背景换成蓝色？",
    "护照到期要去哪里办理？", "吉他标准调弦是哪几个音？", "洗衣机排水管怎么换？",
    "帮我规划两天的杭州旅游路线", "咖啡豆适合在什么温度烘焙？",
    "唐代有哪些著名的边塞诗人？", "地球和月球之间相距多远？",
    "两数之和的作者是哪位教授？", "这份笔记是谁在什么时间出版的？",
)


def display_heading(doc):
    """Shorten headings for the report only, preserving the text being scored."""
    name = re.split(r"（|⭐| —— |：✅", doc["heading"], maxsplit=1)[0]
    name = re.sub(r"^[^\w]+", "", name)
    name = re.sub(r"^(?:第 [0-9]+ [讲课](?:补充)?|项目 L?\d+|[六七八])[:：、]\s*|^\d+\.\s*", "", name)
    if name.startswith("目标校更新"):
        name = "目标校更新"
    return name.strip() or f"文档块 {doc['passage_id']}"


def catalog():
    return [dict(doc, passage_id=i) for i, doc in enumerate(load_corpus(), 1)]


def compare(index, query):
    # Keep the same baseline as eval_retrieval.py, including its tokenizer.
    return {
        "keyword": retrieve_keyword(query, index.docs, 3),
        "vector": index.lexical.search(query, 3),
        "semantic": index.search(query, 3),
        "hybrid": index.search(query, 3, hybrid=True),
    }


def evaluate_one(index, row, number):
    target = row["keyword"]
    eligible = [doc["passage_id"] for doc in index.docs if target in doc["text"]]
    if not eligible:
        raise ValueError(f"Label missing from corpus at question {number}")
    runs = {}
    for mode, hits in compare(index, row["question"]).items():
        ids = [h["passage_id"] for h in hits]
        rank = next((r for r, i in enumerate(ids, 1) if i in eligible), 0)
        runs[mode] = {"rank": rank, "ids": ids}
        if mode == "hybrid":
            runs[mode]["ranks"] = [h["ranks"] for h in hits]
    return dict(row, id=number, eligible=eligible, runs=runs)


def summarize(rows, mode):
    ranks = [r["runs"][mode]["rank"] for r in rows]
    return {
        "total": len(rows),
        "hit1": ranks.count(1),
        "hit3": sum(bool(n) for n in ranks),
        "mrr3": round(sum(1 / n for n in ranks if n) / len(rows), 4),
        "misses": [r["id"] for r, n in zip(rows, ranks) if not n],
    }


def digest(data):
    canonical = json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf8")
    return hashlib.sha256(canonical).hexdigest()


def benchmark():
    import onnxruntime
    import tokenizers

    docs, questions = catalog(), load_questions()
    if not docs or not questions:
        raise ValueError("Empty corpus or evaluation set")
    encoder = Encoder()
    with TemporaryDirectory() as cache:
        cold = LocalIndex(docs, encoder, cache)
        index = LocalIndex(docs, encoder, cache)
        if index.reused != len(docs) or not (cold.matrix == index.matrix).all():
            raise RuntimeError("Cold and cached indexes differ")
    rows = [evaluate_one(index, q, i) for i, q in enumerate(questions, 1)]
    summary = {"全部": {m: summarize(rows, m) for m in ENGINES}}
    for kind in dict.fromkeys(r["kind"] for r in rows):
        group = [r for r in rows if r["kind"] == kind]
        summary[kind] = {m: summarize(group, m) for m in ENGINES}
    probes = []
    for query in PROBES:
        top = index.search(query, 1, min_cosine=-1.0)[0]
        probes.append({"question": query, "cosine": top["score"],
                       "rejected": not index.search(query, 3, hybrid=True)})
    return {
        "model": bge_assets.REPO, "revision": bge_assets.REVISION,
        "runtime": {"onnxruntime": onnxruntime.__version__, "tokenizers": tokenizers.__version__},
        "parameters": {"rrf_k": RRF_K, "depth": CANDIDATES, "limit": MAX_TOKENS,
                       "overlap": OVERLAP, "min_cosine": MIN_COSINE},
        "corpus_sha256": digest([d["text"] for d in docs]),
        "questions_sha256": digest(questions),
        "passages": [display_heading(d) for d in docs],
        "windows": len(index.parents),
        "split_passages": sum(n > 1 for n in Counter(index.parents).values()),
        "cache_hits": index.reused,
        "summary": summary, "rows": rows, "probes": probes,
    }


def render(data):
    template = (ROOT / "semantic.template").read_text(encoding="utf8")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    if template.count("__REPORT__") != 1:
        raise ValueError("Expected one report placeholder")
    return template.replace("__REPORT__", payload)


def show(index, question):
    names = {"keyword": "关键词", "vector": "TF-IDF", "semantic": "BGE 语义", "hybrid": "混合检索"}
    for mode, hits in compare(index, question).items():
        print(f"\n[{names[mode]}]")
        if not hits:
            print("  未检出匹配资料")
        for n, h in enumerate(hits, 1):
            extra = ""
            if mode == "hybrid":
                ranks = h["ranks"]
                extra = f"  (TF-IDF #{ranks.get('tfidf', '—')} / BGE #{ranks.get('semantic', '—')})"
            print(f"  {n}. {display_heading(h)}  {h['score']}{extra}")


def interactive():
    print("本地检索对照实验  /  仅检索笔记，不调用大模型生成答案。")
    print("正在加载 BGE 模型和本地笔记…", flush=True)
    index = get_index(catalog())
    print(f"已加载 {len(index.docs)} 个文本块、{len(index.matrix)} 个窗口。")
    print("各方法的分数尺度不同，请比较返回的章节和顺序。")
    while True:
        try:
            query = input("\n输入问题，回车试用示例，输入 q 退出 > ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if query.lower() in ("q", "quit", "exit"):
            return
        query = query or "RAG 的三个环节分别是什么"
        print("问题 ·", query)
        try:
            show(index, query)
        except ValueError as error:
            print(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--interactive", action="store_true", help="Try multiple queries offline")
    mode.add_argument("--query", help="Run all four methods, without changing report files")
    mode.add_argument("--write", action="store_true", help="Refresh JSON and offline HTML")
    args = parser.parse_args()
    if args.interactive:
        return interactive()
    if args.query is not None:
        if not args.query.strip():
            parser.error("Use --query with non-empty text.")
        return show(get_index(catalog()), args.query)
    data = benchmark()
    for mode, s in data["summary"]["全部"].items():
        print(f"{mode:10} Hit@1 {s['hit1']}/{s['total']}   Hit@3 {s['hit3']}/{s['total']}"
              f"   MRR@3 {s['mrr3']:.4f}   misses {s['misses']}")
    print("Rejected probes", sum(p["rejected"] for p in data["probes"]), "/", len(data["probes"]))
    if args.write:
        page = render(data)
        out = ROOT / "results" / "semantic.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf8", newline="\n")
        (ROOT / "semantic_lab.html").write_text(page, encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
