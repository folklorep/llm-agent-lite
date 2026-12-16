"""Repeatable retrieval-only comparison. No LLM client is instantiated."""
from pathlib import Path
from time import perf_counter_ns
import math, json, platform, random
from eval_retrieval import load_corpus, load_questions, retrieve_keyword, evaluate
from vector_store import VectorStore
from rag import _doc_tokens, _retrieve_keyword, corpus
from reference import _uncached_keyword


def run():
    docs, questions = load_corpus(), load_questions()
    store = VectorStore()
    store.add(docs)
    metrics = [evaluate(fn, docs, questions, 3, name) for name, fn in [
        ("keyword", retrieve_keyword), ("tfidf", lambda q, _, k: store.search(q, k))]]
    data = corpus()
    assert len(data) == len(docs) and len(questions) == 50
    variants = [_uncached_keyword, _retrieve_keyword]
    _doc_tokens.cache_clear()
    for q in questions:
        assert variants[0](q["question"], data, 3) == variants[1](q["question"], data, 3)
    latencies = [[], []]
    rand = random.Random(7)
    for i in range(10):
        rand.shuffle(questions)
        for j, q in enumerate(questions):
            for v in ([0, 1] if (i+j) % 2 else [1, 0]):
                t = perf_counter_ns()
                variants[v](q["question"], data, 3)
                latencies[v].append((perf_counter_ns() - t) / 1e6)
    def stats(values):
        return {f"p{p}_ms": round(sorted(values)[math.ceil(p*len(values)/100)-1], 3)
                for p in [50, 95, 99]}
    report = dict(corpus_blocks=len(data), query_count=len(questions), quality=metrics,
                  runtime=platform.platform()+" / Python "+platform.python_version(),
                  timing=dict(scope="rag._retrieve_keyword only, warm, sequential, no HTTP/LLM",
                              n_each=len(latencies[0]), parity=len(questions),
                              before=stats(latencies[0]), after=stats(latencies[1]),
                              raw_ms=latencies))
    path = Path(__file__).parent / "results"
    path.mkdir(exist_ok=True)
    (path/"bench.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print("Top3", [(m["name"], m["hit"], m["n"]) for m in metrics])
    print("Warm lookup", stats(latencies[0]), "=>", stats(latencies[1]))


if __name__ == "__main__":
    run()
