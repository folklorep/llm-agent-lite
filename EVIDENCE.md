# 如何发现一份回复草稿已经过期

用户问如何导出回单。旧手册在第 2 页写着从 History 导出，新手册在第 3 页改成从 Documents 下载。两条信息都能通过关键词检索。助手需要核对当前发布的版本。

**[两服务回放与运行说明](https://github.com/folklorep/doc-ingest/blob/main/EVIDENCE.md) · [逐步结果](https://github.com/folklorep/doc-ingest/blob/main/replay.json) · [Agent 实现](grounded.py)**

### 运行

把本仓库和 [doc-ingest](https://github.com/folklorep/doc-ingest) 放在同一父目录。Python 3.12 环境执行以下命令，两个服务使用临时端口和临时数据库，使用生成的虚构 PDF，不需要密钥。

```bash
python -m pip install -r requirements-desk.txt -r ../doc-ingest/requirements.txt
python ../doc-ingest/replay.py
```

### 接口边界

- 本机运行 `python desk.py --evidence` 后，新增的两个预览接口只向 127.0.0.1:8010 请求已发布的流程编号和语言对应的文档。请求路径由服务确定。默认关闭文档连接。原有工单和复核路径保持独立。
- `POST /v1/grounded/preview` 接收 question。先判断请求动作、状态和检索依据，再按流程编号与语言读取经人工选取的原文。没有当前版本、来源下线或服务异常时返回 review，不发出草稿。不会调用生成模型。
- `POST /v1/grounded/check` 接收 question、draft 和 source，重新请求当前版本并对比修订号、来源、页码、摘要和原文。即使重新发布相同内容，修订号仍应递增。校验通过返回 verified，表示检查瞬间引文一致。
- 这条路径不创建工单，不向用户发送消息，也不验证业务内容本身合法或适用。没有跨服务原子提交，检查后仍可能发生换版。模拟发布没有身份鉴别，仅限本地虚构资料。

### 常见误差

[预览测试](test_grounded.py)覆盖草稿来源被修改、服务超时、错误语言、无效载荷及不应外发请求的场景。[既有动作校验](ROUTING.md)仍先执行。真实业务需要权限、发布审批、不可篡改审计及发送时再次检查。

## 月度指标核验

假设回单服务 11 月的 P95 延迟为 125 毫秒，另一个月的请求量恰好也是 125。检索到数字不能说明指标正确。工作区版 `scoped:app` 提供只读接口 `POST /v1/grounded/verify-metric`。调用方提交一条明确的断言，不能传入来源地址、引文或工作区名称。

```json
{"topic":"MET-05.en","revision":1,"month":"2026-11","metric":"p95_latency","value":"125.00","unit":"ms"}
```

文档服务使用访问令牌定位工作区。发布者在同一文本块内选择完整记录，示例如下。

```text
MET-05.en | 2026-11 | p95_latency | 125 ms; MET-05.en | 2026-12 | requests | 125 count
```

- 支持 MET-01 至 MET-06，后缀 .zh 或 .en。与操作手册 OPS 分开发布。只读最新修订，旧版请求返回 `stale_revision`。
- 逐行验证格式和主题，按月份、指标找唯一一行。缺失、重复或有任意损坏行都转复核。延迟接受 ms 或 s，不换算。成功率为 0 到 100 的百分数，请求量为非负整数 count。数值用十进制字符串，最多 12 位整数和 6 位小数，按 Decimal 比较。
- 示例返回 `verified`，source.quote 仅含第一行。页码和指纹仍指向发布来源，未为单行重算。改为 125 s 得 `unit_mismatch`，改成 12 月得 `metric_missing`。业务不符返回 HTTP 200、`review` 和空来源，非法请求返回 422。两种业务状态都不生成草稿。
- 只证明读取时与选定摘录一致。核验范围不含摘录之外的冲突、原始统计是否可信或任意自然语言的语义。该接口独立于自由文本检索。

在本仓库执行 `python -m unittest test_grounded.MetricChecks`。另见 [三份模拟 PDF 的两服务测试](https://github.com/folklorep/doc-ingest/blob/main/EVIDENCE.md#月度指标联调)。
