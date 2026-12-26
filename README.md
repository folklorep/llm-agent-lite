# LLM Agent Lite

**[技术问答检索实验](EVIDENCE_LAB.md) · [24 组配对题](data/evidence_pairs.json) · [离线交互报告](evidence_lab.html)**

同一份笔记里有函数名，却没有它的实测性能。对比五种方法，指定标识符后，混合检索在 24 道无依据对照题上的误召回由 24 道降到 10 道。报告保留误召回和漏检案例。

**[工单调用成本与质量对照](COST.md) · [计量实现](meter.py) · [工作区预览接口](scoped.py)**

在 56 条中英文自建用例上对比两种分流策略，模型替身调用从 49 次降至 26 次，正确草稿保持 26 条。运行 `python cost_eval.py` 可复现，默认不需要密钥。

用 Python 实现工具调用、多轮会话和知识库检索。双语工单助手复用项目的 TF-IDF 检索模块，通过 LangChain Core 编排检索和分流，使用 FastAPI 与 SQLite 管理复核队列。

**[双语工单助手与运行指南](SERVICE_DESK.md) · [工作流代码](desk.py) · [接口测试](test_desk.py) · [检索实验数据](results/bench.json)**

## 手册换版后，旧回复还能用吗？

[版本核验与联调步骤](EVIDENCE.md) · [预览接口](grounded.py) · [跨服务实验](https://github.com/folklorep/doc-ingest/blob/main/EVIDENCE.md)

将工单助手与异步文档服务连接。回复预览附修订号、PDF 页码和原文。手册换版、引用被改、资料撤回或文档服务不可用时，核验接口返回人工复核。可用两份模拟 PDF 回放整个过程，无需 API Key。

## 当用户想保存草稿，助手却建议删除

在六条虚构流程中，旧规则会把“怎么保存草稿？”匹配到删除步骤。新版在生成前核对请求的动作和状态。可直接打开离线对照页，或启动服务后在 `/compare` 输入新问题。

**[分流实验与压测报告](ROUTING.md) · [下载离线回放](https://raw.githubusercontent.com/folklorep/llm-agent-lite/main/routing_lab.html) · [自动检查](https://github.com/folklorep/llm-agent-lite/actions/workflows/desk.yml)**

28 组中英文开发样例中，应复核却生成步骤的情况从 23/28 降至 0/28，常规请求的正确草稿数保持 26/28。保留了两条因证据偏弱转人工的英文问题。这些数据只描述自建样例。使用 `docker compose up --build --wait` 启动本机工单服务。

## 本地语义检索 · Retrieval Lab

用同一组 50 道题比较关键词、TF-IDF、BGE 与混合排序。相较 TF-IDF，混合检索首条命中从 **31/50 提升到 38/50**，前三条命中从 **44/50 提升到 46/50**。另外 12 道无答案问题中有 3 道误召回。指标按标注词匹配，衡量检索表现。

**[安装与复现](SEMANTIC.md) · [离线回放页](semantic_lab.html) · [逐题排名](results/semantic.json) · [核心实现](semantic.py)**

下载后双击 `semantic_lab.html` 查看 Q28 找回和 Q48 退步的原因。安装本地模型后运行 `python semantic_eval.py --interactive`，可用自己的问题实时比较，无需生成模型密钥。

## 双语工单助手 · Bilingual Service Desk

| 用户问题 | 处理结果 | 依据 |
| --- | --- | --- |
| 理赔申请还需要补交材料，在哪里上传？ | 返回带编号的操作步骤 | OPS-01 补交材料 |
| How do I update my phone number? | Draft a reply in English | OPS-03 Contact details |
| 我不想删除草稿，怎么恢复？ | 转交人工核对 | 首条候选虽为删除流程，但问题包含否定和恢复意图 |
| 补件后多久到账？ | 进入人工复核队列 | 补件流程没有提供到账时限 |

这是一套虚构流程，默认在本地提取原文，无需 API Key。下载仓库后打开 [desk.html](desk.html) 可回放样例。启动服务后可以自行提交问题。**仅用于演示，请勿提交真实客户资料。**

- **分流策略**　检查意图是否唯一、首条证据是否匹配、相似度及候选分差。涉及赔付承诺或时效预测时交给人工复核。可选模型分支还会核验引文与原文是否完全一致。
- **异常处理**　22 项接口与工作流测试覆盖 30 个中英文样例、模拟模型超时、无效引用和服务重启。并发提交 12 次相同请求号仅保留一条工单。样例参与过规则调试，不能用来估计生产准确率。
- **检索优化**　在原学习笔记语料上，缓存文档分词结果后，本机关键词检索 P95 从 4.286 ms 降至 0.185 ms。预热后各测 500 次，50 题的 Top 3 结果和分数一致。仅计检索时间，不含网络和模型推理。[复现实验](benchmark.py)

### 复核与并发实验

在 [离线演示](desk.html) 对比“删除草稿”和“我不想删除草稿，怎么恢复？”。前者显示操作说明，后者进入复核队列。可以填写备注、确认办结和查看记录。下载并打开 HTML 即可体验，在线模式通过 API 持久化到 SQLite。

| 同一组本机实验 | 旧版 21376bf | 当前版本 |
| --- | --- | --- |
| 12 个同号并发请求触发的模拟模型调用 | 12 次 | 1 次 |
| 办结后重放同号请求 | 显示待复核 | 显示已办结 |
| 12 条路由回归样例符合预期 | 6 条 | 12 条 |

[实验脚本](compare_desk.py) · [旧版结果](results/desk_before.json) · [新版结果](results/desk_after.json) · [处理权与故障恢复](ticket_store.py)

测试客户端模拟 350 ms 响应延迟。回归样例由 6 个常规问题和 6 个异常问法组成，参与规则调试。当前实现通过短事务和限时处理权减少重复推理，进程崩溃或处理权超时后仍可能重新请求模型。

快速体验（Python 3.12，建议使用独立虚拟环境）

```bash
python -m pip install -r requirements-desk.txt
python -m unittest -v test_desk test_workflow
python desk.py
```

浏览器打开 http://127.0.0.1:8765 ，接口文档位于 /docs。

## 多工具 Agent

核心 Agent 自行实现模型协议、工具注册与编排循环。工单扩展使用 LangChain Core 实现确定性分流。原有 Streamlit、MCP、FastAPI 会话服务与运行方法保留如下。

## ✨ 特性

| 能力 | 说明 |
|---|---|
| 多轮对话 | 自行维护 `history`，支持滑动窗口裁剪控制 token 成本 |
| 系统人设 | `system` prompt 定义角色与行为边界 |
| 工具调用 | Function Calling，模型返回结构化 `tool_calls`，由本地代码真实执行 |
| **多工具自动循环** | 模型可连续调用多个工具，并根据中间结果决定下一步（带轮次上限保护）|
| **可评测的 RAG** | 关键词、TF-IDF、BGE、混合检索与可选 LLM 精排，附 50 题评测和库外样例 |
| **MCP 服务器** | 工具按 MCP 协议暴露，任何 MCP 客户端（Claude Desktop / Cursor）可直接调用 |
| **会话持久化** | 历史存 SQLite，服务重启后不丢；表设计为「独立列 + JSON 快照」混合方案 ↓ |
| 异常兜底 | API 错误、非法 JSON 参数、工具内部异常均被捕获并回传给模型 |
| 调用轨迹 | `--debug` 或 `/trace` 可查看每轮工具调用与返回结果 |

## 🏗 架构

```
main.py          CLI 入口（参数解析、交互循环、命令）
api.py           HTTP 服务（FastAPI：/chat、/chat/stream SSE、会话管理、/sessions）
ui_app.py        网页界面（Streamlit，可切换检索模式对比效果）
mcp_server.py    MCP 服务器（手写 JSON-RPC 2.0，把工具按协议暴露给外部客户端）
  └── agent.py   编排层：推理-行动循环、上下文裁剪、异常兜底   ← 核心
        ├── llm_client.py  协议层：HTTP 请求、tool_calls 解析、流式输出
        ├── tools.py       工具层：注册表 + Schema + 执行分发
        ├── storage.py     存储层：SQLite 会话持久化（表设计 / 索引 / 参数化查询）
        └── rag.py         检索层：keyword / vector / semantic / hybrid / rerank
              ├── chunker.py       切块：按 Markdown 标题切，带上下文
              └── vector_store.py  向量库：词袋 + TF-IDF + 余弦相似度
                    └── data/docs/*.md  语料（切块后 35 块 / 1.9 万字）
config.py       配置层：环境变量集中管理
```

**分层原则**：协议层只管通信，工具层只管干活，编排层只管决策，存储层只管存取。
换模型平台只改 `config.py`，加工具只加一个装饰器函数，换数据库只改 `storage.py`。

**四个入口共用同一个 `Agent`**：CLI、HTTP、网页、MCP 只是四种"壳"，核心逻辑只有一份。

**两次"只改一个文件就完成升级"的记录**（这是分层的回报）：

| 升级 | 改了什么 | 调用方 |
|---|---|---|
| 检索层：关键词 → 向量 → 两段式精排 | 只改 `rag.py` 内部（`retrieve` 契约不变）| `tools.py` 一行没改 |
| 会话存储：内存字典 → SQLite | 只加 `storage.py` + 给 `Agent` 传回调 | `agent.py` 主循环一行没改 |

## 🚀 快速开始

```bash
# 1. 安装依赖
python -m pip install -r requirements.txt

# 2. 配置密钥
copy .env.example .env      # Windows
# 然后编辑 .env，填入你的 LLM_API_KEY

# 3. 运行
python main.py              # 交互模式
python main.py --debug      # 显示工具调用轨迹
python main.py --once "帮我算 128乘37加15"   # 单次提问
```

## 💬 效果示例

```
你 > 帮我算 128乘37加15
  ↳ 调用 calculator({"expression": "128*37+15"}) => 128*37+15 = 4751
AI > 128 × 37 + 15 = 4751

你 > 什么是两数之和的解法？
  ↳ 调用 search_knowledge({"query": "两数之和"}) => 用字典记录「数 → 下标」...
AI > 两数之和的解法是：用字典记录「数 → 下标」，边遍历边查 target - nums[i]
     是否出现过。关键顺序是先查后登记，防止自己配自己。

你 > 红烧肉怎么做？
  ↳ 调用 search_knowledge({"query": "红烧肉"}) => 知识库中没有找到相关内容。
AI > 抱歉，我的知识库中没有红烧肉的做法，无法回答。   ← 防幻觉生效
```

## 🧠 四个值得讲的设计决策

1. **为什么核心 Agent 采用自定义编排？**
   框架把协议层和编排层都封装了，出问题难以定位。自己实现一遍后，
   能清楚说出 `tool_calls` 的消息协议、`role=tool` 回传的格式要求、
   以及为什么必须原样保留 assistant 的 `tool_calls` 消息。

2. **为什么要有轮次上限？**
   模型可能陷入"反复调用同一工具"的循环，无上限会持续烧 token。
   `MAX_TOOL_ROUNDS` 是成本与能力的折中。
   **实测**：上限设成 1 时，模型调完工具就停了 —— 因为它**看不到工具结果**，
   没机会做下一步决策。所以上限不能太小。

3. **检索层为什么要抽成函数接口？**
   一期用关键词打分就能跑通全链路，二期换向量检索时调用方一行不改。
   先跑通链路再优化单点，比一开始就上向量库更容易交付。
   **实际验证过两次**：关键词 → 向量 → 两段式精排，`tools.py` 一行没改。

4. **为什么存储层用回调注入，而不是让 Agent 直接依赖？**
   ```python
   def __init__(self, ..., on_turn_end=None):
       self.on_turn_end = on_turn_end      # 每轮结束把 history 交给外部
   ```
   这样 Agent 不知道数据存在哪（SQLite / Redis / 文件都行），
   **测试时传 `None` 或换成 `:memory:` 就完全不碰真实数据**。
   **这个设计帮我逮到一个真实问题**：最初把 `_STORE` 写死在模块 import 时创建，
   结果测试创建的上百个会话全写进了真实数据库。改成可注入后才隔离干净。

## 🧪 测试

```bash
python test_agent.py        # Agent 主循环（34 个断言）
python test_edge_cases.py   # 边界场景：最后一轮调工具、中文返回值（5）
python test_imports.py      # 导入链路 + 路由 + 会话管理（22）
python test_rag.py          # 检索层接口契约（27）
python test_storage.py      # SQLite 持久化层（21）
python test_mcp_stdio.py    # MCP stdio 传输（18）
python test_config_priority.py  # 配置读取优先级（7）
python smoke_test.py        # 冒烟
```

**合计 134 个断言，全部不消耗 API 额度、不需要 API key。**
做法是用**依赖注入**把 `LLMClient` 换成假模型（`FakeClient`），
用 `sys.modules` 打桩顶替 fastapi / pydantic / streamlit，
存储层则注入 `:memory:` 内存库。

> ⚠️ **跑测试时务必检查退出码**，不要只看断言计数。
> 我踩过一次：桩对象接口不匹配导致测试**中途崩溃**，
> 但因为崩溃前已经打印了 12 个 `[PASS]`，汇总时看起来像"少跑了几条"，
> 实际是 10 个断言根本没执行。
> 正确做法：`if ($LASTEXITCODE -ne 0) { 报错 }`。

### 测试抓到的四个真实缺陷

| # | 缺陷 | 怎么发现的 |
|---|---|---|
| 1 | **上下文裁剪时机错误**：`_trim_history()` 在追加用户消息**之前**执行，导致每次发出去的 payload 比上限多 2 条，长对话下持续漂移、token 成本失控 | `test_agent.py` 用例 7 断言"payload 长度 ≤ 上限" |
| 2 | **503 错误处理是失效的**：`except RuntimeError` 写在 `/chat` 路由里，但 `Agent()` 是在 `_get_agent()` **内部**构造的，异常在到达路由前就抛出去了 → 缺 key 实际返回 500 而非 503 | `test_imports.py` 断言**异常类型**时抓到（只断言"抛异常了"会漏掉）|
| 3 | **测试断言硬编码工具数量**：`len(tools) == 4`，新增一个工具就误报 | 加 `bmi` 工具后测试失败 —— 属"测实现细节而非契约"的脆弱断言 |
| 4 | **桩对象未跟随接口变化**：`Agent` 新增 `history` / `on_turn_end` 参数后，`FakeAgent.__init__()` 不接受，直接 `TypeError` 崩溃 | 加上退出码校验后才发现（断言计数看不出崩溃）|

> **教训**：
> ① 断言要断言**具体的东西** —— 第 1 个缺陷是断言了精确数值才暴露；
> 第 2 个如果只写 `assertRaises(Exception)` 就永远发现不了。
> ② 断言要测**契约**而不是**实现细节** —— 第 3 个缺陷是 `== 4` 造成的。
> ③ **"断言全绿" ≠ "测试跑完"** —— 第 4 个缺陷要求统计时必须看退出码。

## 💾 会话持久化（SQLite）

**解决什么问题**：原实现把会话存在内存字典（`_SESSIONS = {}`）里，
进程一重启对话就全丢 —— 这是 `api.py` 注释里自己承认的局限。

**现在的效果**：历史写进 SQLite 文件，重启后能读回来。

```
进程 1：用户说"我叫小明"  → 写进 data/sessions.db
        ↓ 杀掉进程
进程 2：全新进程（内存缓存 = 0）→ 用原 session_id 追问
        → 正确回答"你叫小明"
```

### 表设计：独立列 + JSON 快照的混合方案

| 列 | 用途 |
|---|---|
| `session_id` / `role` / `content` | **拆成独立列** → 支持分页、统计、按角色过滤、全文搜索 |
| `payload` | **存整条 message 的 JSON** → 原样还原 `tool_calls` 等嵌套结构 |

**为什么两边都要**：
- 只存整段 JSON → 上面那些查询全得先捞出来解析
- 只拆成列 → `tool_calls` 这种嵌套结构拆不清（一条消息可能有多个工具调用）

**这是经过实测验证的**：5 条含 `tool_calls` 的消息，存进去再读出来
`json.loads(json.dumps(x)) == x` 成立，**原样往返一致**。

### 一个设计选择：用回调注入，而不是直接 import

```python
# Agent 构造函数
def __init__(self, ..., on_turn_end=None):
    self.on_turn_end = on_turn_end
```

**为什么不直接在 Agent 里 `import storage`**：
① 解耦 —— Agent 不用知道数据存哪（SQLite / Redis / 文件都行）
② **可测** —— 测试时传 `None` 或换成 `:memory:`，完全不碰真实数据

**这个设计帮我逮到一个真实问题**：
最初我把 `_STORE = SessionStore()` 写死在模块 import 时创建，
结果跑测试时创建的上百个会话**全写进了真实数据库**（积了 110 个垃圾会话）。
改成可注入之后，测试用 `:memory:`，跑完就没了。

### 已知局限

- **覆盖写**：每轮都重写全部消息。消息多时会慢，
  更优是"增量写"，但要处理裁剪导致的不一致 —— 复杂度换性能，暂未做。
- **单机**：SQLite 是单文件，多实例部署需要换 PostgreSQL 或 Redis。

## 🔬 RAG 检索优化：一次完整的实验记录

**每一步都有量化数据**，包括被证伪的假设和负面结果。

### 实验设计

- **语料**：`data/docs/学习笔记.md`（3.1 万字），按标题切成 **35 块**，平均 496 字
- **测试集**：`data/eval_questions.txt`，**50 题**（17 题原词问 + 33 题同义改写问）
- **质检**：`validate_eval.py` 三道检查（关键词是否在语料里 / 是否太泛 / 答案块排第几）
- **指标**：Hit@3（前三条中至少一条含标注词）

> **为什么要分"原词/改写"两组**：原词题（问法和语料用词一样）关键词检索也能命中；
> 改写题才是关键词检索的弱点。**不分组的评测证明不了任何事。**

### 早期 LLM 精排实验（50 题）

| 方案 | 总命中率 | 原词 | 改写 |
|---|---|---|---|
| ① 纯关键词粗排（基线）| 41/50 = **82%** | 16/17 | 25/33 |
| ② 精排（召回 10，纯关键词）| 45/50 = **90%** | 17/17 | 28/33 |
| ③ **精排（召回 20，纯关键词）** | **46/50 = 92%** ⭐ | 17/17 | 29/33 |
| ④ 精排（召回 10，混合召回）| 44/50 = 88% | 17/17 | 27/33 |
| ⑤ 精排（召回 20，混合召回）| 45/50 = 90% | 16/17 | 29/33 |

**最佳：③ 召回 20 + 纯关键词 + LLM 精排 → 92%（基线 82%，+10 分）**

### 五个被数据证实或推翻的判断

**① "测试集 20 题就够了" —— 被证伪（这一条最重要）**

20 题时，关键词检索和向量检索**都是 85%，完全一样**，我据此得出
"词袋向量与关键词本质同源"的结论。**扩到 50 题后结论变了**：

| | 20 题 | 50 题 |
|---|---|---|
| 关键词 | 85% | 82% |
| 向量（词袋+TF-IDF+余弦）| 85%（无差别）| **88%（+6 分）** |

**样本太小，真实差异会被噪声吃掉。** 这是本次实验最大的方法论教训。

**② "加真实向量检索就能解决语义匹配" —— 部分成立但受限**

词袋向量 + TF-IDF + 余弦相似度做到 88%（+6 分），主要收益来自改写题。
但**它仍不是语义匹配** —— 词完全不重合时一样失败。
后续用 ONNX Runtime 加载本地 BGE，单路 43/50，融合后 46/50。[查看新版实验](SEMANTIC.md)

**③ "瓶颈在打分公式" —— 被证伪**

试了三种关键词打分：原始词频、按长度归一化、IDF 加权 + 归一化。
在 20 题集上**三种都是 85%**，纹丝不动。说明瓶颈不在公式，在"字面匹配"这个范式本身。

**④ "长块会污染检索" —— 被证实**

诊断发现：语料里最大的块（1156 字）在 20 题里**有 6 次排第一**（它只占 1/35）。
按长度归一化后降到 **1 次**。典型的"长文档偏向"。

**⑤ ⚠️ "混合召回会更好" —— 被证伪（反直觉的负面结果）**

我原以为"关键词 + 向量"两种来源合并会比单一方法好。**实测反而更差**：

```
③ 纯关键词 + 召回 20   → 92%   ← 最好
⑤ 混合召回 + 召回 20   → 90%   ← 差 2 分
④ 混合召回 + 召回 10   → 88%   ← 比纯关键词同配置还差
```

推测原因：混合召回把候选池从 20 扩大到 40，**精排要处理的噪声变多**，
或者是我那个"交替插入"的合并策略不合理。

### 核心结论：决定成败的是召回深度

对比 ②③：召回 10 → 90%，召回 20 → 92%。
逐题查证后发现（`validate_eval.py` 的检查 3）：

```
50 题里 41 题的答案块位于关键词排序前 3 名
        6 题位于 4-10 名
        3 题位于 11-20 名   ← 召回 10 时看不到它们
        0 题位于 20 名之后
```

> **这就是 RAG 里最经典的坑：召回失败（recall failure）。**
> 候选池里没有正确答案时，精排再强也救不回来 —— 它只能从给定候选里挑。

### 可复现的命令

```bash
python validate_eval.py                   # 测试集质检（跑评测前先跑这个）
python chunker.py data/docs/学习笔记.md   # 切块结果与统计
python eval_retrieval.py                  # 关键词 vs 向量 对比
python compare_retrievers.py              # 三种关键词打分策略对比
python eval_rerank.py --sweep             # 召回深度 × 混合召回 对照组
```

> ⚠️ **诚实的局限**：语料只有 35 块 / 3.1 万字，仍然偏小；
> 92% 这个数字未必能外推到真实文档规模。50 题也还不算多
> （工业界的检索评测通常几百到几千条 query）。

## 🔌 接入 MCP 客户端

`mcp_server.py` 把项目里的工具按 **MCP（Model Context Protocol）** 标准暴露成服务器。
接好之后，**任何支持 MCP 的客户端都能直接调用这些工具**，不需要改客户端代码。

### 为什么写它（和 Function Calling 的区别）

Function Calling 是"每家一套写法"：OpenAI 一套、Anthropic 一套、通义/智谱又各自不同。
**MCP 把这件事标准化** —— 类比：Function Calling 是各家自己的充电口，MCP 是 USB-C。

### 实现了什么

| 方法 | 作用 |
|---|---|
| `initialize` | 握手：交换协议版本、声明能力 |
| `tools/list` | 客户端问"你有哪些工具" |
| `tools/call` | 客户端说"帮我调用某个工具" |
| `notifications/initialized` | 通知（按协议不产生响应）|

**底层是手写的 JSON-RPC 2.0，没有依赖官方 SDK。**

### ⚠️ 一个实际踩到的坑：stdio 有两种帧格式

| 格式 | 样子 | 出现在 |
|---|---|---|
| ① 每行一个 JSON | `{"jsonrpc":...}\n` | 当前规范，主流客户端 |
| ② Content-Length 头 | `Content-Length: 123\r\n\r\n{...}` | 早期规范（仿 LSP）|

**本实现两种都支持**（读到 `Content-Length` 就走 ②，否则逐行解析）。
不这么做的话，遇到用旧格式的客户端会直接卡死，而且报错信息很难懂。

另一个必须守的规矩：**日志只能写 stderr**。stdout 是协议通道，
混进任何非 JSON 内容都会让客户端解析失败。

### 试一下

```bash
python mcp_server.py --selftest    # 协议分发自检（16 项）
python test_mcp_stdio.py           # stdio 传输测试（16 项，含两种帧格式和脏输入）
python mcp_server.py --config      # 打印接入 Claude Desktop 的配置片段

# 手动喂一条请求
echo {"jsonrpc":"2.0","id":1,"method":"tools/list"} | python mcp_server.py
```

### 接入 Claude Desktop

跑 `python mcp_server.py --config` 会打印现成的配置 JSON，
合并进 `%APPDATA%\Claude\claude_desktop_config.json`，然后**完全退出再重开** Claude Desktop。

## 🛣 路线图

- [x] P1 工程化拆分（config / llm_client / tools / rag / agent / cli）
- [x] P2 多工具自动循环 + 轮次上限 + 异常兜底
- [x] P4 FastAPI 服务化（`api.py`：/chat、/chat/stream SSE、会话管理、/sessions）
- [x] P5 部署上线（Streamlit Cloud），拿到公网 URL
- [x] **P3 检索优化**：切块 + 评测框架 + 粗排精排两段式检索（见上节实验记录）
- [x] **P7 MCP 服务器**：手写 JSON-RPC 2.0，工具可被外部 MCP 客户端调用
- [x] **P9 会话持久化**：内存字典 → SQLite，重启不丢（见上节）
- [x] P6 测试（7 个文件，134 断言，全部正常退出）
- [x] P3-续 本地 BGE 语义检索、TF-IDF 排名融合与逐题评测
- [x] P10 工单服务容器化与 Compose 持久化验证脚本
- [ ] P8 自主检索循环（检索 → 模型判断资料是否够 → 不够就改写查询再检索）
- [x] P6-续 GitHub Actions 执行回归检查、HTTP 压测和容器重建验证

## 🧭 我是怎么学这个项目的

除了代码，仓库里还有一份 `项目笔记.md`（约 1400 行），记录的是**学习过程**而不是代码说明：

- **13 个实验**：每个都是「改一点 → 跑 → 看差异」，比如把 `MAX_TOOL_ROUNDS` 从 5 改成 1、
  给工具加一个 BMI 计算、把会话迁到 SQLite
- **17 条「我原本以为 X，实际是 Y」**：比如我以为"关键词检索更准"（实测向量更准）、
  以为"多轮对话成本是指数增长"（实际是平方）、以为"工具层兜底是为了防崩"
  （真正价值是**保留模型的自我纠正机会**）
- **被推翻的假设**：检索优化里有两个自己的假设被实测证伪，
  这些负面结果也留在 README 的实验记录里

**为什么写它**：`README` 说明"代码是什么"，实验记录说明"我怎么验证它是对的"。

## ⚠️ 踩坑记录

| 问题 | 现象 | 解决 |
|---|---|---|
| 模型名过期 | 旧模型名仍可调用但行为退化 | 始终以官方文档当前模型名为准，配置化 |
| prompt 锁死工具 | "严格根据资料不要编造"导致模型不敢调工具 | prompt 需明确"介绍工具 + 说明使用时机" |
| 模型"演"工具调用 | 不返回 JSON 协议，而是输出文本标签 | prompt 明确禁止输出标记文本；代码只认标准 `tool_calls` |
| 多 Python 版本 | 装了库但运行时报 `ModuleNotFoundError` | 统一用 `python -m pip install`，保证装进当前解释器 |
| **UTF-8 BOM** | `.env` 第一个变量永远读不到 | 用 `encoding="utf-8-sig"` 读取（PowerShell / 记事本保存的 UTF-8 带 BOM）|
| **类属性被实例属性遮蔽** | 测试里 `config.API_KEY = "x"` 设了值，`validate()` 仍报缺 key | `validate()` 是 `@classmethod`，读的是 `cls.API_KEY`；实例赋值只是遮住类属性。改类属性才对 |
| **except 写错层级** | 缺 key 时返回 500 而不是设计的 503 | 异常在**被调用函数内部**抛出时，兜底必须写在该函数里，写在调用方是失效的 |

## 🚀 启动 Web 服务 / 界面（需要额外依赖）

```bash
# HTTP 接口（自带交互式文档）
python -m pip install fastapi uvicorn
python -m uvicorn api:app --reload --port 8000
# 接口文档：http://127.0.0.1:8000/docs

# 网页界面（最适合演示）
python -m pip install streamlit
python -m streamlit run ui_app.py
```

## 📄 License

MIT
