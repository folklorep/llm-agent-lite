"""Retrieval for the Agent. Only rerank uses a remote model for ranking.

The semantic and hybrid modes load a verified encoder lazily. Auto selects
hybrid when the local assets and packages are present, keyword otherwise.
No model downloads are triggered by requests.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import bge_assets
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from chunker import chunk_markdown
from config import config

DOCS_DIR = Path(__file__).parent / "data" / "docs"
KNOWLEDGE_FILE = Path(__file__).parent / "data" / "knowledge.txt"

# 最低相关度阈值：低于它的结果直接丢弃。
# 为什么需要：中文二元组分词会产生单字命中（"字典"命中"字"），
# 这种弱匹配如果返回给模型，反而会诱导它基于无关内容瞎编 —— 宁可返回空。
MIN_SCORE = 0.35

# 模块级缓存：语料和向量索引只建一次
_corpus: List[Dict[str, Any]] = []
_store: Optional[Any] = None          # VectorStore 实例，延迟构建


# ============================================================ 语料加载
def _load_from_docs() -> List[Dict[str, Any]]:
    """从 data/docs/*.md 加载：按标题切块。"""
    items: List[Dict[str, Any]] = []
    if not DOCS_DIR.exists():
        return items
    for path in sorted(DOCS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8-sig")
        for c in chunk_markdown(text, source=path.name):
            items.append(
                {
                    "text": c["text"],
                    "tag": c["heading"] or path.stem,
                    "source": path.name,
                }
            )
    return items


def _load_from_knowledge_txt() -> List[Dict[str, Any]]:
    """兼容早期格式：每行 `标签 | 内容`。"""
    items: List[Dict[str, Any]] = []
    if not KNOWLEDGE_FILE.exists():
        return items
    for line in KNOWLEDGE_FILE.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tag, _, text = line.partition("|")
        items.append({"text": text.strip() or tag.strip(), "tag": tag.strip(), "source": "knowledge.txt"})
    return items


def _fallback() -> List[Dict[str, Any]]:
    """内置兜底，保证 demo 永远能跑。"""
    return [
        {"tag": "两数之和", "text": "两数之和用字典记下标，关键是「先查后登记」，防止自己配自己。", "source": "内置"},
        {"tag": "有效的括号", "text": "有效的括号用栈，三道防线：空栈、栈顶不匹配、最后清点栈是否为空。", "source": "内置"},
        {"tag": "梯度下降", "text": "梯度下降核心公式 w = w - lr * grad。学习率太大会发散，太小会收敛慢。", "source": "内置"},
    ]


def corpus() -> List[Dict[str, Any]]:
    """返回检索语料（带缓存）。"""
    global _corpus
    if _corpus:
        return _corpus
    _corpus = _load_from_docs() or _load_from_knowledge_txt() or _fallback()
    return _corpus


# ============================================================ 分词
def _tokenize(text: str) -> set:
    """英文按单词，中文按单字 + 二元组。

    二元组的作用：中文单字区分度太低（"栈"和"字典"里的"典"都可能命中），
    二元组保留了一点词序信息，在不引入分词库的前提下效果好不少。
    """
    lowered = text.lower()
    words = set(re.findall(r"[a-z0-9_]+", lowered))
    han = re.findall(r"[\u4e00-\u9fff]", text)
    words |= {han[i] + han[i + 1] for i in range(len(han) - 1)}
    words |= set(han)
    return words


# ============================================================ 检索实现
@lru_cache(maxsize=512)
def _doc_tokens(text: str) -> frozenset:
    """Bounded, content-keyed cache. User queries are never cached."""
    return frozenset(_tokenize(text))


def _retrieve_keyword(query: str, items: List[Dict], top_k: int) -> List[Dict]:
    """模式一：关键词重合度打分。

    两处设计（都是被实测数据逼出来的）：

    ① **标题和正文分开算权重**（标题 ×0.3）
       原因：实测发现问"红烧肉"时，某块的**标题**里含这几个字，
       于是标题命中被算成了满分 1.0 —— 但它正文里根本没有红烧肉的做法。
       标题只是"这一节叫什么"，不代表正文内容，所以给的权重应该低。

    ② **最低分阈值过滤**
       原因：中文二元组分词会产生单字命中（比如"字典"命中"字"），
       这种弱匹配得分 0.1-0.2，返回给模型纯属噪声 —— 反而容易让它瞎编。
       低于 MIN_SCORE 的直接丢掉，宁可不返回。
    """
    q_tokens = _tokenize(query)
    if not q_tokens:
        return []

    scored = []
    for item in items:
        # 标题单独算，权重压低 —— 标题是"章节名"，不代表正文内容
        tag_tokens = _doc_tokens(item["tag"])
        body_tokens = _doc_tokens(item["text"])

        body_hit = len(q_tokens & body_tokens)
        tag_hit = len(q_tokens & tag_tokens)
        # 正文命中权重 1.0，标题命中权重 0.3，且不重复计入正文
        weighted = body_hit + 0.3 * len(q_tokens & tag_tokens - body_tokens)

        if weighted <= 0:
            continue
        score = weighted / len(q_tokens)
        if score < MIN_SCORE:
            continue          # 弱匹配，丢掉
        scored.append({**item, "score": round(score, 3)})

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def _get_store():
    """延迟构建向量索引（第一次用到才建，避免拖慢启动）。"""
    global _store
    if _store is None:
        from vector_store import VectorStore

        _store = VectorStore()
        _store.add(corpus())
    return _store


def _retrieve_vector(query: str, items: List[Dict], top_k: int) -> List[Dict]:
    """模式二：词袋向量 + TF-IDF + 余弦相似度。"""
    return _get_store().search(query, top_k)


def _retrieve_rerank(query: str, items: List[Dict], top_k: int) -> List[Dict]:
    """模式三：粗排召回 + LLM 精排。

    候选多于 top_k 时会发起一次模型请求。
    精排失败时自动退回粗排结果 —— 不能让检索环节把整个工具调用搞崩。
    """
    from llm_client import LLMClient

    recall_n = max(config.recall_n(), top_k)
    recall = _retrieve_keyword(query, items, recall_n)
    if len(recall) <= top_k:
        return recall      # 候选本来就少，不用精排

    listing = "\n\n".join(f"[{i}] {c['text'][:400]}" for i, c in enumerate(recall))
    prompt = (
        f"用户的问题：\n{query}\n\n"
        f"以下是 {len(recall)} 个候选资料块（编号 + 内容）：\n\n{listing}\n\n"
        f"请判断哪几个块最可能包含回答这个问题的信息。\n"
        f"只输出编号，按相关度从高到低，用逗号分隔，最多 {top_k} 个。"
        f"不要任何解释。如果都不相关，输出：无"
    )
    try:
        resp = LLMClient().chat([{"role": "user", "content": prompt}])
        raw = (resp.get("content") or "").strip()
        if raw == "无":
            return []
        # Only a complete list of IDs may override the coarse order.
        if re.fullmatch(r"[0-9]+(?:\s*[,，]\s*[0-9]+)*", raw):
            order = list(dict.fromkeys(int(x) for x in re.split("[,，]", raw)))
            if all(i < len(recall) for i in order):
                return [recall[i] for i in order[:top_k]]
    except Exception:  # noqa: BLE001 —— 精排是增强，失败不能影响主流程
        pass
    return recall[:top_k]


_MODES = {
    "keyword": _retrieve_keyword,
    "vector": _retrieve_vector,
    "rerank": _retrieve_rerank,
}


_selection = ContextVar("retrieval_mode", default=None)


def resolve_mode(mode=None):
    mode = mode or _selection.get() or config.RETRIEVAL_MODE
    if mode == "auto":
        return "hybrid" if bge_assets.ready() else "keyword"
    if mode in _MODES or mode in ("semantic", "hybrid"):
        return mode
    return "keyword"


@contextmanager
def use_mode(mode):
    """Scope the selection to a single chat turn, including its tool calls."""
    token = _selection.set(mode)
    try:
        yield
    finally:
        _selection.reset(token)


def retrieve(query: str, top_k: int = 3, *, mode=None, required_symbol=None) -> List[Dict[str, Any]]:
    """Return the original text, tag, source and score for each result."""
    if top_k <= 0 or not query.strip():
        return []
    engine = resolve_mode(mode)
    if engine in ("semantic", "hybrid"):
        if not bge_assets.ready():
            raise RuntimeError("请安装 requirements-semantic.txt 并运行 python bge_assets.py")
        from semantic import get_index
        return get_index(corpus()).search(query, top_k, hybrid=engine == "hybrid",
                                          required_symbol=required_symbol)
    if required_symbol is not None:
        raise ValueError("required_symbol requires semantic or hybrid mode")
    return _MODES[engine](query, corpus(), top_k)


def stats() -> Dict[str, Any]:
    """给界面/调试用的统计信息。"""
    items = corpus()
    return {
        "mode": resolve_mode(),
        "chunks": len(items),
        "sources": sorted({i.get("source", "?") for i in items}),
        "total_chars": sum(len(i["text"]) for i in items),
    }


if __name__ == "__main__":
    import sys

    print("=" * 68)
    print("  检索层自检")
    print("=" * 68)
    s = stats()
    print(f"\n  模式：{s['mode']}")
    print(f"  语料：{s['chunks']} 块，共 {s['total_chars']} 字")
    print(f"  来源：{s['sources']}")

    q = sys.argv[1] if len(sys.argv) > 1 else "两数之和怎么解"
    print(f"\n  查询：{q}\n")
    for i, r in enumerate(retrieve(q, 3), 1):
        preview = r["text"].replace("\n", " ")[:70]
        print(f"    {i}. [score={r['score']}] {r['tag'][:36]}")
        print(f"       {preview}...")
    print("\n" + "=" * 68)
