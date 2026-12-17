# Bilingual Service Desk · 双语工单助手

在 llm-agent-lite 基础上增加 LangChain Core 工作流、FastAPI 工单接口、SQLite 复核队列和检索性能对照实验。项目只使用虚构操作流程。不要录入客户资料。本地演示服务缺少生产鉴权和租户隔离。

## 操作校验与新旧分流对照

[查看 28 组成对问题、写入延迟取舍与 Docker 快速启动](ROUTING.md)。打开 `routing_lab.html` 回放样例，或在服务启动后访问 `/compare`。只读接口 `POST /v1/preview` 不写入工单。正式分流在原有主题检查通过后还需核对动作与状态。

## 看演示

双击 desk.html 回放 6 个接口样例。比较“删除草稿”和“我不想删除草稿，怎么恢复？”，观察首条候选与处理规则。试着在人工复核台录入备注、办结和重置。离线变更只保存在当前页面。运行后端后，在浏览器打开 http://127.0.0.1:8765 可自行提交虚构问题。建议依次测试“在哪里补交材料？”、“补件后多久到账？”和“How do I update my phone number?”。API 文档在 /docs。

使用 Python 3.12，在解压后的项目目录运行以下 PowerShell 命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-desk.txt
.\.venv\Scripts\python.exe desk.py
```

## 业务流程

1. 复用 vector_store.py 的 TF-IDF 余弦检索，检索六条双语流程。desk.py 以 RunnableLambda 和 RunnableBranch 组合检索、校验、分流和草稿生成。
2. 只有单一意图与首条文档一致，分数和分差达到手设阈值，且不涉及赔付、时效承诺等问题时才允许生成草稿。默认直接提取原文。模糊、否定、操作失败、撤销和越界问题进入本地复核队列。分数和候选分差仅用于路由，不能当作模型置信度。
3. POST /v1/tickets 接收 request_id 和 question。同号同内容返回最新状态，同号异内容返回 409。处理中等待约 2 秒后仍未就绪则返回 202。使用 GET /v1/tickets/{request_id} 查看结果。状态为 retry_required 时请用相同请求号和问题重新提交。
4. GET /v1/review 查看排队最久的 100 条问题。POST /v1/review/{request_id}/resolve 提交可选的 {"note":"已核对流程"} 备注。两个复核人同时办结时只有一个成功。GET /v1/review?state=closed 按建单时间倒序显示最多 100 条办结记录。重启服务后仍可查看。不发送消息给客户。
5. 选配模型模式需在本地设置 LLM_API_KEY、LLM_MODEL 和可信 LLM_BASE_URL 并以 desk.py --model 启动。该模式向模型发送问题和候选原文，要求其选择原文或拒答。引用不一致、超时或不可解析时转人工。本次用模拟响应测试此分支，未发起付费调用。原多工具 Agent 接口保留在 api.py 中，另行启动，需要模型配置。

## 为什么要在模型调用之前处理并发

旧版只在写入结果时用唯一键去重，同号请求可能同时调用模型。新版先用 SQLite 短事务登记请求号、问题摘要、处理者标识和 120 秒有效期，然后释放数据库锁再运行工作流。重复请求等待已有结果，其他请求号可以并行执行。提交结果时再次匹配处理者标识，避免旧进程覆盖接管者的结果。办结记录和工单状态同事务更新，兼容旧版数据库中 JSON 仍为 review 的情况。

这项保证适用于共享同一 SQLite 文件且处理权仍有效的情况。如果进程在外部调用后、写库前崩溃，或运行时间超过有效期，重新提交可能再次触发模型调用。超时记录需要同号重试来接管。此原型没有后台清理、自动续期或跨机协调。复核问题和备注以明文留在本机，演示后应妥善管理数据库。

## 验证与局限

在虚拟环境里运行以下命令。benchmark.py 会用本机数据更新 results/bench.json，render_demo.py 会刷新案例和网页。

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_desk test_workflow
.\.venv\Scripts\python.exe compare_desk.py
.\.venv\Scripts\python.exe benchmark.py
.\.venv\Scripts\python.exe render_demo.py
```

- test_desk.py 与 test_workflow.py 共 22 项测试，涵盖多实例并发、崩溃后接管、过期写入、办结竞争、重启和旧数据读取。results/cases.json 记录 30 个自建案例，均参与了回归调试。
- [旧版记录](results/desk_before.json) 与 [新版记录](results/desk_after.json) 对比相同的 12 个并发请求、办结重放和 12 条路由样例。使用 350 ms 延迟的模拟客户端，旧版为提交 21376bf 加入同一份 compare_desk.py 后测试。只统计调用次数，不推算真实费用。运行 compare_desk.py 可查看当前结果，附加 --save 才更新新版快照。
- results/bench.json 评测的是原项目学习笔记，独立于工单语料。原词 17 题、改写 33 题。Hit@3 以返回的前三条包含目标关键词为命中。原项目历史大模型重排结果见 historical.md。
- reference.py 是缓存前的业务检索函数。rag.py 按文档内容缓存词集合，最多保留 512 项。查询文本不进入该缓存。分别预热并逐题验证前三条和分数一致，然后以固定种子乱序、交替先后各跑 500 次，采用最近秩 P95。耗时仅覆盖关键词检索，未计入网络和模型。
- 后续评测应冻结阈值，引入独立的多意图、否定句和跨语言盲测集，统计错误自动回复率及人工复核负担。

## English summary

This prototype turns six fictional service procedures into a bilingual review workflow. A customer can ask how to upload documents and receive a draft with a source ID. A question about when money will arrive is queued for a reviewer. The demo runs locally. The optional model adapter was tested with simulated responses.
