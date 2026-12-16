# 研发证据工作台

项目基于 Nano Claude Code v3.05.5，沿用 [Apache License 2.0](LICENSE)。从新克隆的仓库开始，请参阅[首页的快速开始](README.md#windows-快速开始)。上游 CLI 用法见 [Nano Claude Code 文档](https://github.com/hkwuks/nano-claude-code/blob/53790edfcc94597401b0be18ae0fa5897ed6c4c0/README.md)。

## 企业使用场景

面向工业设备公司的研发工程师、试验工程师和技术评审负责人。新项目立项或方案变更时，团队需要搞清历史方案为什么选、哪些工况做过验证、哪些结论值得复用。设计方案、试验报告和复盘记录常常散落在不同文件中；引用错一版报告，或把不同工况的数值放在一起比较，会导致重复试验和错误决策。

以滚动轴承故障诊断为演示任务。研发人员把已获授权的技术方案、台架试验记录和调研笔记放入知识库，问「以前是否验证过跨转速故障识别？训练工况、测试工况和指标是什么？」评审人员沿引用回到原页核对，记录还需要补的验证。演示可使用合成试验记录或自行准备的获授权论文，引用页码和实验口径的验收方式与实际流程一致。

打开工作台后可直接导入 PDF 或粘贴文本，勾选资料可限制本次检索范围。粘贴的内容会生成带页码的 PDF，原始文本附在 PDF 中。点击「移出」会将文件移到语料目录的 `.archive/`，立即更新检索索引，并清空当前问答和对比缓存。恢复时可重新导入归档 PDF。

业务验收可以记录定位可核验结论的耗时、评审中可追溯的结论占比，以及不同工况被错误判为可比的次数。也可把这一套流程用于研发故障复盘与交接，按已排查项、修复方案和回归验证结果复用以往经验。

## 扩充语料和检索对照

新增合成企业研发语料包含 6 类设备、24 个虚构项目、72 份各两页的 PDF，以及 144 道有原文短句和页码的题。每个项目分别有试验记录、方案评审和故障复盘，覆盖调参与正式验证口径、评审缺口和整改复测。旧的 20 份论文及 100 道检索题继续单独做发布回归。合成数据采用固定配置生成，供团队复跑和扩充。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m evals.rd_dataset --output ..\work\rd-corpus-v1
.\.venv\Scripts\python.exe -X utf8 -m evals.retrieval --paper-dir ..\work\rd-corpus-v1\pdfs --cases-file ..\work\rd-corpus-v1\cases.json --mode bm25 --scope both --quiet --output ..\work\rd-corpus-v1\bm25.json
```

默认启动的知识库使用 `corpus/`。演示时可以传入 `--paper-dir ..\work\rd-corpus-v1\pdfs`。发布检查按参考论文和合成研发资料分别运行。

## 独立向量数据库服务

在公司数据库服务器上部署 Qdrant，使用专用持久化卷。工作台可运行在另一台应用服务器的受控会话中，经内网 HTTPS 访问 Qdrant。准备好公司证书及私钥后，在数据库服务器的部署环境中注入 `PAPER_QDRANT_API_KEY`，将 `PAPER_QDRANT_BIND` 设为供应用主机访问的内网地址，将 `PAPER_QDRANT_TLS_CERT` 和 `PAPER_QDRANT_TLS_KEY` 设为服务端证书链及私钥的绝对路径。

```bash
docker compose -f deploy/qdrant.compose.yml -f deploy/qdrant.tls.compose.yml up -d
```

应用主机需信任签发证书的 CA。在应用进程中配置 `PAPER_QDRANT_URL`（如 `https://vectors.intra.example:6333`）、`PAPER_QDRANT_API_KEY` 和每个知识库独占的 `PAPER_QDRANT_COLLECTION`。需要时用 `PAPER_MODEL_DIR` 指定放置 `multilingual-e5-small` 的模型根目录。按下文安装 `papers` 和 `paper-vectors` 依赖及 E5 模型，然后用 `--offline-only --paper-dir` 启动。这里的 `--offline-only` 禁止外部生成模型，允许访问已配置的内网 Qdrant。使用合成语料评测时分配单独的集合名。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m paper_workbench --sync-vectors --paper-dir ..\work\rd-corpus-v1\pdfs
.\.venv\Scripts\python.exe -X utf8 -m paper_workbench --offline-only --paper-dir ..\work\rd-corpus-v1\pdfs
.\.venv\Scripts\python.exe -X utf8 -m evals.retrieval --paper-dir ..\work\rd-corpus-v1\pdfs --cases-file ..\work\rd-corpus-v1\cases.json --mode qdrant --scope both --quiet --output ..\work\rd-corpus-v1\qdrant.json
```

首次为较大的语料编码时，可以先运行 `--sync-vectors` 预建索引，再启动工作台。两步使用同一语料目录、分块配置和集合名。后续同步复用服务器已有向量。

E5 在应用主机编码，Qdrant 保存向量和索引标识，原 PDF 与引用原文保留在应用主机的语料目录。增量同步写入新增片段，并移除归档片段的向量。每个集合由一个工作台实例管理。Qdrant 暂时不可用时，工作台使用 BM25，并在状态和请求日志记录 `vector_status`。服务恢复后，工作台会在状态读取或检索时重试同步，归档期间等待同步的向量会随之清理。向量和备份应按原资料的密级管理。Qdrant TLS 和凭据的配置可参照官方文档。[Qdrant 安全配置](https://qdrant.tech/documentation/security/)

## 发布与运行

**评测（Eval）**。发布检查覆盖 HTTP 请求、参考 PDF 检索和边界用例。参考 PDF 需与题目中的标注对应。可用 `--baseline-dir` 指向上一次运行的本地输出目录，对比检索和页码覆盖。新一轮结果保存在 `--output` 指定的目录。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m evals.release --paper-dir .\corpus --output ..\work\paper-agent-release
```

**可观测（Trace）**。HTTP 响应的 `X-Request-ID` 与执行记录和错误提示里的请求 ID 对应。服务向标准错误输出 JSON，请求结束后记录路由模板、HTTP 状态、耗时，以及资料入库和归档、问答结果、检索与引用数、对比缺项、阶段耗时和有记录的 Token 用量。HTTP 200 的证据不足、引用校验失败和部分结果可通过 `outcome` 区分。日志按允许字段生成，原文、提问、API Key、文件名和 URL 参数留在日志之外。

**部署（Deploy）**。当前原型可在受控研发终端上运行。启动时默认使用 `--offline-only`，提供本地证据检索。分发时构建 wheel 并在独立环境安装。把语料目录作为启动参数，打开工作台前可用 `/healthz` 检查进程，用 `/readyz` 检查知识库目录和前端资源，空库也可就绪并录入资料。回滚时切回上一个经过验证的 wheel 或虚拟环境，并继续使用同一个 PDF 目录。

```powershell
# 在源码目录构建，按每次交付保存构建目录
python -m pip wheel --no-deps --wheel-dir .\dist .
python -m venv .venv-release
.\.venv-release\Scripts\python.exe -m pip install '.\dist\nano_claude_code-3.5.5+paper.2-py3-none-any.whl[papers,paper-vectors]'
.\.venv-release\Scripts\paper-workbench.exe --offline-only --paper-dir .\corpus

# 在另一个终端确认服务可以接收请求
Invoke-RestMethod http://127.0.0.1:8765/healthz
Invoke-RestMethod http://127.0.0.1:8765/readyz
```

**安全（Security）**。工作台绑定在 `127.0.0.1`，校验请求来源并限制上传大小、耗时和文件路径。`--offline-only` 在服务端拒绝外部模型连接，提供本地检索和原文摘录。获准外发的资料可放入单独的语料目录并用 `--allow-external-model` 启动。连接 DeepSeek 后，问题、相关上下文与命中证据会发给模型 API。公司内网多人版需要接入公司身份，在检索前按用户权限过滤文档，并为页码打开、导出和归档沿用同一权限。上线还需接入操作审计及公司批准的内网模型服务。当前 wheel 交付受控研发终端的单机原型。

## 启动本地工作台

在项目目录的 PowerShell 终端运行：

```powershell
.\.venv\Scripts\python.exe -X utf8 -m paper_workbench
```

在浏览器打开 [127.0.0.1:8765](http://127.0.0.1:8765/)。工作台读取现有 `corpus/`，启动后即可查找本地原文。点击答案中的引用可以查看片段和对应 PDF 页。启用 Agent 后，右侧「执行记录」会显示模型每轮选择的工具、工具返回的证据 ID 和停止原因。

### 本地千问 Agent

安装并启动 [Ollama for Windows](https://ollama.com/download/windows)，在项目目录运行下面的命令。工作台通过本机 `127.0.0.1:11434` 调用模型，使用本地模型无需 API Key 或按量付费。

```powershell
ollama pull qwen3:4b
.\.venv\Scripts\python.exe -X utf8 -m paper_workbench --ollama-model qwen3:4b
```

显存比较紧张时，可以把两条命令的模型名都改为 `qwen3:1.7b`，先验证流程。命令行版本可运行 `python nano_claude.py --paper-dir --model ollama/qwen3:4b`。如需通过云端模型运行，可以用 `--allow-external-model` 启动工作台，再在页面连接 DeepSeek。

### 开放论文搜索与入库

在项目根目录运行下面的命令。可省略模型参数，工作台仍能搜索论文、导入 PDF 并检索原文。第一次使用 arXiv 时，如果 Windows 的 HTTPS 证书链校验失败，安装项目的 `paper-discovery` 可选依赖以使用系统信任库。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m paper_workbench --offline-only --academic-search --ollama-model qwen3:1.7b
```

在左侧点「搜索开放论文」，输入公开关键词，按需选择 arXiv 或 OpenAlex。常见的轴承与故障诊断术语会补充英文检索词，也可以手填英文覆盖。也可以输入 arXiv 论文编号或 OpenAlex W 编号后点「按编号查询」。列表按 DOI 和 arXiv 编号合并同一论文的来源，并保留各来源入口。OpenAlex 基本查询可免 Key。需要免费 Key 时，在启动终端通过 `OPENALEX_API_KEY` 提供。

点击入库后，工作台核对所选版本的许可，只从受支持的 HTTPS 学术来源获取 PDF。arXiv 的默认站点分发许可、许可不明确、来源返回 HTML 或访问受限时会保留来源供查看。各来源的许可随成功导入的 PDF 一起记录在知识库的 `.open-papers/`，包括 DOI 或版本、原始地址、实际下载地址、获取时间和 SHA-256。记录用于跨来源去重，现有内容哈希用于辨认手工导入的同一文件。原先已有的问答、手工导入与归档继续可用。使用内容时遵守文件的具体许可。

`--academic-search` 只开启显式的论文查找和导入。公共 API 只收到在搜索框提交的关键词或公开编号。普通问答和原文检索继续走本地线路。arXiv 请求串行并至少间隔 3.1 秒，OpenAlex 按单机一秒一次控制，遇到限流按来源返回的等待时间处理。OpenAlex 只接受明确开放许可且提供直接 PDF 的位置。需要增加受信任的公开出版来源时，可用 `PAPER_OA_PDF_HOSTS` 配置额外的精确 HTTPS 主机名。

同样可用 `python -m paper_mcp --paper-dir .\corpus --academic-search` 启用 `search_academic_papers` 和 `get_academic_paper` 两个只读工具。外部 MCP 客户端会向所选学术来源发送工具请求中的公开检索词，PDF 写入由工作台显式确认。原来的 MCP 启动参数仍可照用。

### 单 Agent 调研任务

使用现有本机模型启动工作台。需要添加公开资料时，先从任务窗口或左栏打开「搜索开放论文」并导入。回到知识库勾选资料，再点「调研任务」。未勾选时使用任务创建时的知识库范围。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m paper_workbench --offline-only --ollama-model qwen3:1.7b --academic-search
```

在任务窗口输入要核对的研究问题。模型提出最多三个带依赖的子任务，用已有 MCP 工具查找资料、检索片段或读取 PDF 原页。图表沿用已有的 PDF 表格解析与 OCR。程序核对每个结果的引用是否来自该步骤实际取到的范围内证据。缺证时可补查一次，并保留最终缺项。运行中的任务使用创建时选中的 PDF 版本，范围内文件发生变化时任务会停止。

任务级预算默认 12 次模型请求、16 次工具调用和 180 秒，包含规划、子任务、补查和结果修正。任务页可调预算、查看步骤和工具轨迹、区分已完成、部分完成、预算耗尽与取消，以及打开证据页。调研使用本机模型和本地知识库。一次运行一个调研任务，已有问答继续使用原界面。任务在工作台进程内保留，重启后重新提交。

本机 API 使用 `POST /api/research/tasks` 创建，`GET /api/research/tasks/{id}` 查看，`POST /api/research/tasks/{id}/cancel` 取消。创建请求接受 `question`、可选 `paper_ids` 和 `limits`（`model_calls`、`tool_calls`、`seconds`）。POST 请求沿用工作台本机来源校验。

### 证据库与调研报告

在有原文引文的调研任务中点「生成或打开报告」，也可从左栏「调研报告」查看已归档版本。报告保存结论、短摘录、论文 ID、PDF 物理页、提取方式和源文件 SHA-256。原文从对应的 PDF 页重新核对，缺少原文支持的数字保留为证据缺口。从正文引用或证据库可打开该版本固定的 PDF 页。

方法、任务、数据集、工况、实验协议、指标、统计口径、数值和单位以已取得的原文为依据。字段缺证时留空，自动提取的字段可结合原页审阅并通过 API 修订。同口径比较要求两篇论文的口径与原文数值均能核对，条件不同或资料不足时分别展示证据。比较结果的数值差按左列减右列显示。

报告及其原文存放在所用知识库的 `.research-reports/reports.sqlite3`。修订会保存下一版本，历史版本依然可浏览和导出 Markdown 或 JSON。导出引用链接指向导出时的工作台地址，使用时从同一地址启动该知识库。支持在工作台重启后继续审阅和导出已有报告。

本机 API 的 `POST /api/research/reports` 接收 `task_id` 和可选的 `title`、`note`。`GET /api/research/reports/{id}/versions` 返回历史版本；同一路径的 POST 接收 `base_version`、可选标题和说明，还可提交 `profiles` 中 `{paper_id, fields}` 的原文修订。每个字段包含 `{value, evidence_id}`，置为 null 可移除该字段。跨论文证据、未在引文中出现的值及过时的基础版本都会被拒绝。具体版本路径下的 `export.md`、`export.json` 用于下载。

### MCP 论文工具

论文 Agent 每轮通过 MCP `tools/list` 发现工具。模型发出 Function Calling 请求后，Agent 通过 `tools/call` 执行 `search_papers`（查资料）、`retrieve_chunks`（检索片段）或 `read_page`（读取 PDF 原页），再把结果交回模型。工作台在进程内复用当前索引和用户勾选的资料范围。右侧「执行记录」会标出 MCP 调用和对应的模型轮次。

外部 MCP 客户端可以通过标准输入输出连接同一组工具，使用其 `mcpServers` 配置。例如：

```json
{
  "mcpServers": {
    "paper-library": {
      "type": "stdio",
      "command": "C:/path/to/paper-agent/.venv/Scripts/python.exe",
      "args": ["-X", "utf8", "C:/path/to/paper-agent/paper_mcp.py", "--paper-dir", "C:/path/to/paper-agent/corpus"]
    }
  }
}
```

将示例路径替换为实际项目路径。外部服务打开 `--paper-dir` 指定的本地 PDF 目录，工具都是只读的。默认检索该目录中的全部 PDF。可在启动参数中重复添加 `--paper-id <ID>` 限定资料范围，或添加 `--hybrid` 使用已安装的本地语义检索模型。单独调用 MCP 工具无需 Ollama 或 API Key。

在左侧点击「导入 PDF」，或拖入一份 30 MB 以内的 PDF。导入完成后可立即检索，论文卡片会显示页数和片段数。相同内容的文件会提示已在库中，扫描件需先做 OCR。同名且内容不同的 PDF 需改名后再导入。勾选论文可限制后续提问的检索范围，清除勾选恢复全库检索。

问答的 `read_page` 可以读取指定页的 PDF 表格和带图题的嵌入图片。生成对比表时，工作台也会在结果检索命中的前两张候选页读取图表，将可识别的行、列和图号作为带页码的证据。图片里的文字识别使用本地 RapidOCR，Python 3.10–3.12 可用 `python -m pip install -e '.[papers,paper-ocr]'` 安装。引用数值时以图表中印出的数字为依据，曲线和柱子上的未标注值需要查看原图。

每轮回答旁的「导出笔记」会下载一份 Markdown，包含问题、回答、引用页码和所引原文。

启用模型后，在知识库勾选 2 至 8 份资料，再点击「生成选型对比表」。未勾选时使用全部资料，可输入选型涉及的数据集、试验工况或指标。这项功能按固定表格逐份检索并填写问题、实验设置、核心方法和主要结果。缺项会补检一次，仍缺证据则在该项标明。点击表内页码可打开对应 PDF 页，也可导出带页码和评审待办的 Markdown。

服务只监听本机。Key、对话和对比表保存在运行中的进程内存中，退出后清除。按 Ctrl+C 停止服务。默认端口被占用时，可以传入 `--port 8766` 并打开终端打印的地址。原有 CLI 入口也可继续使用。

## 复跑检索评测

```powershell
.\.venv\Scripts\python.exe -X utf8 -m evals.retrieval
```

`evals/retrieval.json` 收录 4 篇本地论文里的 12 条证据定位题。每题限定一篇论文，标注 PDF 页码和该页的原文短语。英文论文使用固定的人工英文检索词，无需模型 API。脚本输出当前检索配置、逐题名次、Hit@5 和 MRR@5。Hit@5 统计前 5 条中有标注证据的题目比例，MRR@5 进一步计入证据的排名。这组题测的是已知论文时的证据召回。

`evals/retrieval_extra.json` 新增 20 题，`evals/retrieval_imported.json` 新增 22 题，`evals/retrieval_expanded.json` 收录其余 46 题。合计 100 题、20 篇 PDF。全库成绩衡量指定原文是否被找回，同题可有其他相关论文。下面的命令分别运行本地混合检索和 BM25，每种都测试指定论文和全库两个范围。可加 `--output <路径>` 保存逐题排名、前五候选和耗时。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m evals.retrieval --set all --scope both
.\.venv\Scripts\python.exe -X utf8 -m evals.retrieval --set all --scope both --mode bm25
```

`--set holdout` 使用新增的 40 道原文标注题。每题包含 PDF 文件、物理页码、证据短语和预期答案，其中 12 题直接用中文查英文资料。`--set combined` 将它们与原 100 题合并。对比向量后端时，可用 `--dense-only` 单测 E5 向量召回，用 `--no-rerank` 比较同样包含 BM25 和 RRF 的混合检索。`hybrid` 模式使用本地 FAISS，`qdrant` 模式使用配置好的 Qdrant 服务。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m evals.retrieval --set combined --scope both --mode hybrid --dense-only
.\.venv\Scripts\python.exe -X utf8 -m evals.retrieval --set combined --scope both --mode qdrant --dense-only
.\.venv\Scripts\python.exe -X utf8 -m evals.retrieval --set combined --scope both --mode hybrid --no-rerank
.\.venv\Scripts\python.exe -X utf8 -m evals.retrieval --set combined --scope both --mode qdrant --no-rerank
```

扩容测试可将 20 篇真实论文与 `evals.rd_dataset` 生成的 72 份合成研发文档放进同一测试目录，合并 140 道真实题和 144 道合成题，并通过 `--paper-dir`、`--cases-file` 传入。自定义题可带 `group` 字段，JSON 报告按组记录命中率、排名和延迟。

BM25 默认按相邻双字切分中文。安装 `jieba==0.42.1` 后，可使用 `--tokenizer word` 选择通用词级分词，或用 `--tokenizer domain` 加入论文领域词典。工作台和评测脚本使用同一个分词选项，文档建索引和查询使用同一套分词。命令行论文模式对应使用 `--paper-tokenizer domain`。

```powershell
.\.venv\Scripts\python.exe -m pip install jieba==0.42.1
.\.venv\Scripts\python.exe -X utf8 -m paper_workbench --tokenizer domain
.\.venv\Scripts\python.exe -X utf8 -m evals.retrieval --set all --scope both --mode bm25 --tokenizer domain
```

`--parent-child` 会在原有的同页文本片段内切出约 400 字符的子块。BM25、E5 和重排器按子块检索，按最佳子块排名返回最多 5 个不同的父块。引用仍使用父块的证据 ID 和 PDF 页码。命令行论文模式对应使用 `--paper-parent-child`。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m paper_workbench --parent-child
.\.venv\Scripts\python.exe -X utf8 -m evals.retrieval --set all --scope both --mode bm25 --parent-child
```

`evals/comparison_cases.json`、`evals/comparison_extra.json`、`evals/comparison_imported.json` 和 `evals/comparison_expanded.json` 合计 50 道跨论文题，其中证据提取 10 道、可比性 10 道、边界 30 道。题目包含单篇或多篇缺证据、训练与验证口径、完整模型与消融变体、预测与诊断指标、图表外推和跨论文错误归因。

以下离线命令分别测量对比任务的初始检索页码覆盖，以及导入、范围、页码、引用和结果验证等 50 项工作台边界。边界脚本使用临时语料和固定模型响应。评估真实生成质量时，在工作台提交题目和选定论文，再用预期行为、事实和页码逐项评分。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m evals.comparison_retrieval
.\.venv\Scripts\python.exe -X utf8 -m evals.boundaries
```

### 端到端消融与多轮评测

本地千问可以直接评测真实 Agent 的 MCP 轨迹、工具参数、数值答案和原文证据。`evals/agent_trace_cases.json` 固定了应出现的关键步骤，允许模型进行额外检索，按论文 ID、页码和片段中的证据短语核验引用。测试包含同篇追问、错误前提、证据不足和资料范围。使用 `--qdrant` 时评测要求向量服务全程就绪。报告逐轮记录结果和失败项，全部通过时退出码为 0。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m evals.agent_live --ollama-model qwen3:1.7b --output ..\work\agent-trace-eval.json
```

```powershell
.\.venv\Scripts\python.exe -X utf8 -m evals.comparison_live --mode ablation --output ..\work\paper-comparison-eval\ablation
.\.venv\Scripts\python.exe -X utf8 -m evals.comparison_live --mode dialogues --output ..\work\paper-comparison-eval\dialogues
```

设置当前进程的 `DEEPSEEK_API_KEY` 可直接运行。也可以在脚本打印的本地工作台链接中连接 DeepSeek。使用不同输出目录，串行启动两个命令。可加 `--case C17 --case C33` 短跑回归，或加 `--check` 核对题库与论文映射。比较延迟时可用 `--workers 1` 测单请求串行运行。

- `ablation` 在同一批题、模型、语料及初次按字段检索配置上分别跑一次文本混合检索 RAG 和完整对比流程。RAG 组使用首次文本片段，沿用相同的生成与结果格式及本地引用校验。完整流程还运行原页图表读取、独立结果校验和缺项补检。各组保存逐题证据、P50/P95、模型调用次数和服务端返回的 Token。可按既有原文标注对两个输出目录使用同一评分标准。
- `dialogues` 使用 10 组共 30 轮对话。每组新建会话，组内保留记忆。逐轮记录回答、检索范围、引用和预期事实，并自动检查状态、范围和引用页。答案事实和引用是否支撑答案仍需对照原文评分。

对比请求默认使用 360 秒整题预算，每次模型请求最多使用剩余时限与 60 秒中的较小值。遇到临时连接错误或可重试的 HTTP 状态，当前模型调用在预算内重试一次。已完成的论文结果保留，超时或调用失败会显示「处理失败」。预算在阶段边界及模型流返回时检查，正在执行的本地 OCR 和检索调用会运行到返回。

## 检索真实 PDF

在项目目录的 PowerShell 终端运行。当前机器的 `.venv` 已用 Miniconda Python 建好，并安装了 PDF 检索依赖。

```powershell
.\.venv\Scripts\python.exe -X utf8 .\nano_claude.py --paper-dir
```

默认读取 `corpus/` 中的 PDF，也可以用 `--paper-dir "其他目录"` 指定一批 PDF。`corpus/` 已加入 `.gitignore`。在新环境先创建虚拟环境，然后执行 `.\.venv\Scripts\python.exe -m pip install PyMuPDF rank-bm25`。

在 `paper>` 提示符后，可以试以下查询。页码从 PDF 文件的第一页开始计数。

| 查询 | 前 5 条里的预期证据 |
|---|---|
| `supervised contrastive knowledge distillation` | 研究型论文 1，第 5 页的方法段落 |
| `feature manifold decoupling variable rotational speeds` | 研究型论文 2，第 20 页的诊断结果分析 |
| `deep belief network intelligent fault diagnosis rotating machinery` | 故障诊断综述，第 5 页的 DBN 应用 |
| `滚动轴承图嵌入方法` | 滚动轴承综述，第 8 页的图嵌入章节 |
| `滚动轴承 Transformer 方法` | 滚动轴承综述，第 11 页的 Transformer 方法总结 |
| `Neptune orbital period Triton` | 证据不足 |

`/trace` 查看上一轮召回和引用的片段 ID，`/back` 退出。离线模式按 BM25 分数返回最多 5 条原文片段。索引按页切块，遇到独立的参考文献标题时停止收录后续文本。英文用词元，中文用相邻字对。关键词重合用于初筛，后续可加入模型判断片段是否足以回答问题。

## 用 DeepSeek 生成答案

通过 [DeepSeek 开放平台](https://platform.deepseek.com/) 创建 API Key。在项目目录运行下面的命令。程序会优先使用当前终端已有的 `DEEPSEEK_API_KEY`。如果还没设置，程序会提示你输入，输入内容不会显示，Key 仅用于这次运行。

```powershell
.\.venv\Scripts\python.exe -X utf8 .\nano_claude.py --paper-dir --model deepseek-flash
```

这个入口通过 DeepSeek 官方 API 调用 `deepseek-flash`，与本地千问共用工具循环。模型可以选择查资料、检索片段、读取 PDF 原页，也可以在证据充足时直接结束工具调用。程序校验参数和资料范围，将工具结果回传给模型，再由模型决定下一步。每次问答最多开放 5 轮模型决策和 8 次工具调用，引用必须来自本轮取得的证据。

### 多轮对话

论文模式在当前会话保留最近 6 次通过引用校验的问答，用于理解「它」「这两篇」等指代和此前提到的比较条件。当前问题里点名的论文优先于旧焦点。历史问答用于理解上下文，引用仍从本轮检索结果中选取。

可以依次问「论文 1 怎么缓解灾难性遗忘？」「论文 2 呢？」「这两篇都用了知识蒸馏吗？分别怎么用？」。`/trace` 的 `memory_context` 显示本轮提供给模型的历史轮次、前一轮焦点、当前点名的论文和比较对象。`/memory` 查看会话记忆，`/reset` 清空会话记忆与上一轮记录。关闭论文模式后，记忆随会话结束。

普通问答若未通过输出或引用校验，Agent 会把失败原因回传给模型，模型可在剩余轮次内继续查证。草稿已指出本轮证据时，程序可以请模型保留有据可查的回答并修复格式。千问在最终整理时使用本轮证据 ID 约束引用。历史问答只提供之前的问题和文档线索，当前事实须由本轮资料支持。`/trace` 的 `citation_repair_reason` 记录首次失败的原因，`citation_error` 记录最终仍未通过的原因。

问答中的跨论文比较由模型决定如何查证。工具循环结束后，程序核对每篇已取得的证据是否覆盖用户要求的数据集、条件和指标。部分论文有证据时，答案保留可核实的部分，并列出其余论文的证据缺口。`/trace` 的 `evidence_coverage` 会记录每篇的状态、证据 ID 和缺失内容，部分回答标为 `answered_with_gaps`。

可以问 `比较研究型论文1和研究型论文2。分别说明它们处理哪种增量故障诊断，并各给出一条方法证据和页码。` 再输入 `/trace`。`tool_calls` 记录模型选择的工具、所属轮次、参数、片段 ID 和错误。`retrieval_scope` 记录实际检索或阅读的资料范围，`agent_stop_reason` 记录模型结束调用或触及预算的原因。未启用模型时，`--paper-dir` 直接执行本地检索和摘录。

### 多语言混合检索

真实 PDF 的模型模式检测到本地语义模型时，会分别获取 BM25 排名和 FAISS 向量排名，再用 RRF 融合。安装 Cross-Encoder 后，`retrieve_chunks` 对融合前 20 个候选逐一打分。最终排序结合 RRF 名次和 Cross-Encoder 名次，权重分别是 30% 和 70%，返回前 5 条。针对中文问题和英文文献，模型可以传入原问题和英文术语改写 `english_query`。有两种查询时，Cross-Encoder 对每个片段取两次打分中的较高值。向量通过 multilingual-e5-small 在本机 CPU 上生成，首次运行后缓存在 `.paper-cache/`。论文或模型文件内容改变时会自动重建向量。

`/trace` 的 `tool_calls` → `ranks` 可查看每条证据的 `bm25_rank`、`dense_rank`、融合名次 `rrf_rank`、模型单独排序的 `cross_encoder_rank` 和最终名次 `rerank_rank`。`rerank_score` 是 Cross-Encoder 的原始分数，只用于计算模型单独的排名。

当前机器已安装向量检索依赖和模型。其他环境可用 `.\.venv\Scripts\python.exe -m pip install -e '.[papers,paper-vectors]'` 安装，再把 [官方量化 ONNX 模型](https://huggingface.co/intfloat/multilingual-e5-small/resolve/614241f622f53c4eeff9890bdc4f31cfecc418b3/onnx/model_qint8_avx512_vnni.onnx) 保存为 `.paper-models/multilingual-e5-small/model.onnx`，把 [同版本 tokenizer](https://huggingface.co/intfloat/multilingual-e5-small/resolve/614241f622f53c4eeff9890bdc4f31cfecc418b3/tokenizer.json) 保存到同目录。未放置模型文件时，启动信息显示 BM25，论文检索仍可使用。

重排复用上述 Python 依赖。将 [多语言 MiniLM Cross-Encoder 的量化 ONNX 文件](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1/resolve/1427fd652930e4ba29e8149678df786c240d8825/onnx/model_quint8_avx2.onnx) 保存为 `.paper-models/mmarco-minilm/model.onnx`，把 [同版本 tokenizer](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1/resolve/1427fd652930e4ba29e8149678df786c240d8825/tokenizer.json) 保存到同目录。启动信息出现 `+ Cross-Encoder` 即表示已启用。

DeepSeek Harness 桌面登录和此处使用的 API Key 分开。退出后可运行 `Remove-Item Env:DEEPSEEK_API_KEY` 清除当前终端的变量。

程序启动时调用模型列表接口检查 Key。这一步只用于认证，不发送问题或 PDF 内容。若验证返回 401，可以直接输入新的 Key，或按 Ctrl+C 取消。看到「DeepSeek API Key 已通过验证」和 `paper>` 后再提问。非交互调用需要提前设置 `DEEPSEEK_API_KEY`。

## 运行离线演示

用 PowerShell 进入本目录，需要 Python 3.10 或更新版本。离线演示使用 Python 标准库和内置虚构语料。

```powershell
python -X utf8 nano_claude.py --paper-demo
```

如果本机的 `python` 命令打开 Microsoft Store，可在当前这台机器上使用 Codex 自带的 Python。

```powershell
$paperPython = Join-Path $env:USERPROFILE '.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
& $paperPython -X utf8 nano_claude.py --paper-demo
```

在 `paper>` 提示符后逐行输入：

```text
论文 A 的混合检索 Recall@5 是多少？
/trace
论文 A 的训练用了多少块 GPU？
/trace
/back
```

第一题会摘录示例片段并显示 `[a-03]` 和第 3 页。第二题会返回证据不足。`/trace` 展示上一轮的查询、论文 ID、命中块、引用块、状态和阶段耗时。

## 从原有 CLI 进入论文模式

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[papers]'
.\.venv\Scripts\python.exe -X utf8 nano_claude.py
```

原 CLI 里输入 `/paper demo` 进入离线演示。若已配置上游支持的模型，先用 `/model` 确认当前模型，再输入 `/paper pdf`。这会把问题和命中的真实 PDF 片段交给当前模型生成答案。`/paper` 使用虚构语料。模型凭据按上游 README 配置。输入 `/back` 返回原 CLI。

## 代码从哪里读

- `nano_claude.py` 是上游 CLI 入口。`cmd_paper` 从原 CLI 打开论文模式，`--paper-demo` 和 `--paper-dir` 可直接启动离线模式。
- `paper_agent.py` 里的 `PaperPipeline.ask` 管理一轮流程。它先识别题目里明确提到的论文，再检索证据、生成答案并验证引用。
- `paper_corpus.py` 按 PDF 页提取并切分正文，在内存中建 BM25 索引。`PdfCorpus` 和 `DemoCorpus` 都提供 `search_papers` 和 `retrieve_chunks`。
- `paper_vectors.py` 用本地 ONNX 模型生成多语言向量，缓存文档向量并建立 FAISS 索引。
- `quote_evidence` 用于离线摘录。`generate_with_model` 复用上游 `providers.stream`。两条路径都要经过引用校验。校验检查引用 ID 与本轮证据是否对应，引用能否支持具体主张需要另行评测。
- `paper_tools.py` 接收模型的 `tool_calls`，校验并执行只读工具，再将结果送回模型。`TurnTrace` 保存调用记录，`SessionMemory` 保留最近 6 次有引用的问答供后续追问使用。
