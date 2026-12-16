"""Original keyword retrieval for benchmark comparisons only."""
from typing import List, Dict
from rag import _tokenize, MIN_SCORE

def _uncached_keyword(query: str, items: List[Dict], top_k: int) -> List[Dict]:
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
        tag_tokens = _tokenize(item["tag"])
        body_tokens = _tokenize(item["text"])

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
