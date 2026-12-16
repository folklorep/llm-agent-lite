# Bilingual Service Desk · 双语工单助手

在 llm-agent-lite 基础上增加 LangChain Core 工作流、FastAPI 工单接口、SQLite 复核队列和检索性能对照实验。项目只使用虚构操作流程。不要录入客户资料。本地演示服务缺少生产鉴权和租户隔离。

## 看演示

双击 desk.html 查看 5 条本地接口记录。运行后端后，在浏览器打开 http://127.0.0.1:8765 可自行提交虚构问题。建议依次测试“在哪里补交材料？”、“补件后多久到账？”和“How do I update my phone number?”。API 文档在 /docs。

使用 Python 3.12，在解压后的项目目录运行以下 PowerShell 命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-desk.txt
.\.venv\Scripts\python.exe desk.py
```

## 业务流程

1. 复用 vector_store.py 的 TF-IDF 余弦检索，检索六条双语流程。desk.py 以 RunnableLambda 和 RunnableBranch 组合检索、校验、分流和草稿生成。
2. 只有单一意图与首条文档一致，分数和分差达到手设阈值，且不涉及赔付、时效承诺等问题时才允许生成草稿。默认直接提取原文。模糊或越界问题进入本地复核队列。
3. POST /v1/tickets 接收 request_id 和 question。同号同内容重放原响应，同号异内容返回 409。并发唯一约束防止重复建单，不能保证并发时只请求一次模型。
4. GET /v1/review 查看最近 100 条待复核问题，POST /v1/review/{request_id}/resolve 标记办结。只在本地保存工单，不外发回复。关闭服务后重启可复核原记录。
5. 选配模型模式需在本地设置 LLM_API_KEY、LLM_MODEL 和可信 LLM_BASE_URL 并以 desk.py --model 启动。该模式向模型发送问题和候选原文，要求其选择原文或拒答。引用不一致、超时或不可解析时转人工。本次用模拟响应测试此分支，未发起付费调用。原多工具 Agent 接口保留在 api.py 中，另行启动，需要模型配置。

## 验证与局限

在虚拟环境里运行以下命令。benchmark.py 会用本机数据更新 results/bench.json，render_demo.py 会刷新案例和网页。

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_desk
.\.venv\Scripts\python.exe benchmark.py
.\.venv\Scripts\python.exe render_demo.py
```

- test_desk.py 包括 11 项测试。18 条中英文样例是自建回归集，含 12 条有依据的问法和 6 条复核样例。它们参与过规则调试，不能当成独立测试集估计线上准确率。模型分支使用 mock。
- results/bench.json 评测的是原项目学习笔记，独立于工单语料。原词 17 题、改写 33 题。Hit@3 以返回的前三条包含目标关键词为命中。原项目历史大模型重排结果见 historical.md。
- reference.py 是缓存前的业务检索函数。rag.py 按文档内容缓存词集合，最多保留 512 项。查询文本不进入该缓存。分别预热并逐题验证前三条和分数一致，然后以固定种子乱序、交替先后各跑 500 次，采用最近秩 P95。耗时仅覆盖关键词检索，未计入网络和模型。
- 后续评测应冻结阈值，引入独立的多意图、否定句和跨语言盲测集，统计错误自动回复率及人工复核负担。

## English summary

This prototype turns six fictional service procedures into a bilingual review workflow. A customer can ask how to upload documents and receive a draft with a source ID. A question about when money will arrive is queued for a reviewer. The demo runs locally. The optional model adapter was tested with simulated responses.
