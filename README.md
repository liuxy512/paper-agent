# NACC Paper Agent

NACC Paper Agent 是面向研发资料和工单核验的 Python 单机工具。可以导入 PDF、检索原文并追溯到物理页，也可以用随代码生成的合成资料演练工单核验。

| 模块 | 能做什么 |
| --- | --- |
| 研发证据工作台 | 导入 PDF 或文本，按资料范围检索、问答和比较实验结果。查看页级引用，保存调研报告版本，导出 Markdown 或 JSON。 |
| 工单核验 Agent | 通过 MCP 获取维修、复测和验收规则，给出关单建议、证据与缺项。使用 SQLite 保存执行轨迹和复核记录，支持检查点恢复。 |

默认路径使用本地 PDF、BM25 和业务规则。需要生成式问答或调研任务时可配置本地 Ollama。语义检索可按需接入 FAISS 或 Qdrant。

## Windows 快速开始

安装 Python 3.12，在克隆后的项目根目录打开 PowerShell。首次安装依赖需要能够访问 Python 包源。

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -e '.[papers]'
& $py -X utf8 -m evals.rd_dataset --output ..\work\rd-corpus-v1
```

最后一条命令会生成两种演示共用的合成资料。演示无需模型、API Key 或向量数据库。

### 研发证据工作台

```powershell
& $py -X utf8 -m paper_workbench --offline-only --paper-dir ..\work\rd-corpus-v1\pdfs
```

打开 [127.0.0.1:8765](http://127.0.0.1:8765/)。可以选择一份资料，提问「RD01 复测前要求做什么整改？」并打开引用原页。也可以通过界面导入有权使用的 PDF，或把 `--paper-dir` 换成自己的资料目录。

### 工单核验

可以在项目目录另开一个 PowerShell 窗口运行工单核验。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -X utf8 -m business_agent check WO-2026-002
& $py -X utf8 -m business_agent serve
```

浏览器入口为 [127.0.0.1:8766](http://127.0.0.1:8766/)。样例设备和工单均为合成数据，复核意见保存在本机。

## 验证与配置

生成合成资料后，可以独立复跑工单离线测试和工作台检索评测。

```powershell
& $py -X utf8 -m unittest discover -s business_agent -t .
& $py -X utf8 -m evals.retrieval --paper-dir ..\work\rd-corpus-v1\pdfs --cases-file ..\work\rd-corpus-v1\cases.json --mode bm25 --scope both --quiet
```

源码仓库包含演示生成器和评测标注。参考论文 PDF、本机知识库、模型权重、运行数据库和缓存由使用者在本地准备。历史参考论文评测要求提供与标注对应的 PDF。

- [研发证据工作台说明](README.paper-agent.md)包含 Ollama、Qdrant、MCP、论文搜索与报告导出配置。
- [工单核验开发手册](NACC-工单核验开发手册.md)包含业务规则、故障演练和验收方法。
- [上游 CLI 说明](https://github.com/hkwuks/nano-claude-code/blob/53790edfcc94597401b0be18ae0fa5897ed6c4c0/README.md)介绍 Nano Claude Code 的原始用法。

## 上游和许可证

本项目基于 [Nano Claude Code v3.05.5](https://github.com/hkwuks/nano-claude-code/tree/53790edfcc94597401b0be18ae0fa5897ed6c4c0)。NACC 在上游 CLI、模型适配和 MCP 客户端基础上增加了论文工作台、研究任务、工单核验与相关评测。

源代码采用 [Apache License 2.0](LICENSE)。第三方论文、模型和外部数据遵循各自的许可。
