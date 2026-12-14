<p align="center">
  <img src="./RailMind.png" width="128" alt="RailMind 铁小智" />
</p>

<h1 align="center">RailMind · 铁小智</h1>
<p align="center"><strong>基于大语言模型与检索增强生成的铁路领域桌面智能助手</strong></p>
<p align="center">Local Intelligence · Hybrid Retrieval · Desktop AI</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white" />
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" />
  <img alt="Qwen" src="https://img.shields.io/badge/Qwen2.5-1.5B-615CED" />
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white" />
  <img alt="Vue" src="https://img.shields.io/badge/Vue.js-3-42B883?logo=vuedotjs&logoColor=white" />
  <img alt="Electron" src="https://img.shields.io/badge/Electron-47848F?logo=electron&logoColor=white" />
  <img alt="Windows" src="https://img.shields.io/badge/Platform-Windows-0078D4" />
</p>

<p align="center">本地推理 · 混合检索 · 知识溯源 · 多轮对话 · LoRA 微调实验 · 桌面灵宠</p>

---

## 01. 项目简介

RailMind 是面向铁路规章制度与专业知识的本地化智能问答系统。项目以 **Qwen2.5-1.5B-Instruct** 为生成模型，构建从铁路 PDF 文档解析、知识库索引、混合检索、重排序、上下文管理到大模型生成与引用检查的完整 RAG（Retrieval-Augmented Generation）流程，并通过 FastAPI、Vue3 与 Electron 提供桌面交互界面。

项目以算法工程实践为核心，同时关注模型训练、实验评价、模块解耦及应用交付。除正式问答链路外，项目还包含独立的 SFT + LoRA 微调实验，根据检索消融与微调对照结果分析技术选型的收益及局限。

**项目定位：** 面向算法工程与大模型应用开发的学习研究项目，支持 Windows 本地单用户使用，不依赖付费云端大模型 API。初次配置仍需获取模型及相关依赖。

## 02. 产品展示

铁小智采用蓝白科技风格的原创 SVG 机器人作为桌面灵宠。Windows 快捷方式使用项目根目录的 `RailMind.ico`，本 README 顶部使用同一图标的 PNG 版本。

| 交互场景 | 功能设计 |
| --- | --- |
| 桌面灵宠 | 透明悬浮、窗口置顶、拖动、眨眼与悬浮动画，点击打开问答窗口 |
| 智能问答 | 输入铁路知识问题，显示本地模型生成的回答及 Markdown 内容 |
| 知识溯源 | 展开实际提供给模型的参考文档、页码和文本片段 |
| 算法详情 | 展示查询重写、各阶段检索评分、Token 使用量、处理耗时和引用警告 |
| 多轮对话 | 基于会话历史理解后续问题，支持清空当前会话 |
| 快捷启动 | 通过启动脚本启动后端与桌面客户端，可创建 Windows 桌面快捷方式 |

<!-- 实际运行截图准备完成后，可取消下面对应行的注释。
![桌面灵宠](docs/images/pet.png)
![智能问答](docs/images/chat.png)
![算法详情](docs/images/retrieval.png)
![多轮对话](docs/images/multiturn.png)
-->

建议演示问题：

- 铁路旅客办理退票有哪些规定？
- 铁路旅客运输安全检查有哪些规定？
- 那旅客不配合检查怎么办？（承接上一轮）
- 铁路设备质量安全如何进行监督管理？

以上为演示用问题，实际回答以运行时检索资料和模型输出为准。

## 03. 核心功能

| 模块 | 实现内容 |
| --- | --- |
| 文档解析 | PyMuPDF 文本提取，扫描型 PDF 使用 PaddleOCR 回退；按文件缓存解析结果 |
| 知识库构建 | 文本清洗、递归切分、来源及页码元数据、FAISS 索引持久化 |
| 稠密检索 | BGE 中文语义向量编码、归一化及内积相似度检索 |
| 稀疏检索 | Jieba 中文分词与 BM25 关键词召回 |
| 混合检索 | RRF 排名融合，整合稠密与稀疏检索候选 |
| 文档重排序 | BGE Reranker 对问题与候选文档进行交叉编码评分 |
| RAG 生成 | Query Rewrite、Token 预算管理、参考资料 Prompt、Qwen 自回归生成 |
| 会话与引用 | 内存会话历史、引用编号检查及异常提示 |
| 模型服务 | FastAPI OpenAI-compatible 文本生成接口，支持 SSE 流式生成 |
| 业务服务 | RAG 问答、历史查询、清空会话及状态检测接口 |
| 桌面客户端 | Vue3 + Electron，展示回答、参考资料、检索指标及服务状态 |
| 微调实验 | 合成 SFT 数据、Assistant-only Loss、LoRA 训练及独立测试评价 |

> 正式桌面问答使用原始 Qwen 模型及非流式 RAG 接口。LoRA 权重不接入正式问答；引用检查主要验证编号合法性，不能保证事实结论得到资料支持。

## 04. 系统架构

### 4.1 在线问答链路

```mermaid
flowchart TD
    U[用户] --> UI[Electron 桌面灵宠 / Vue3 聊天界面]
    UI --> IPC[Preload / IPC / Electron Main]
    IPC --> API[FastAPI 业务服务 :8000]
    API --> RAG[RAGPipeline]
    RAG --> MEM[SessionMemory]
    MEM --> QR[Query Rewrite]
    QR --> D[BGE + FAISS 稠密检索]
    QR --> S[Jieba + BM25 稀疏检索]
    D --> RRF[RRF 排名融合]
    S --> RRF
    RRF --> RR[BGE Reranker]
    RR --> CTX[Context Builder / Token 预算]
    CTX --> LLM[FastAPI 模型服务 :8001]
    LLM --> Q[Qwen2.5-1.5B-Instruct]
    Q --> OUT[引用检查 / 结果封装]
    OUT --> UI
    OUT --> MEM
```

### 4.2 离线知识库构建

```mermaid
flowchart LR
    A[铁路 PDF] --> B[PyMuPDF / OCR]
    B --> C[解析缓存 / 文本清洗]
    C --> D[Chunk 切分与元数据]
    D --> E[BGE Embedding]
    E --> F[FAISS 索引]
    D --> G[documents.json]
    G --> H[BM25 索引]
```

### 4.3 独立微调实验

```mermaid
flowchart LR
    A[知识库文本] --> B[问答候选与数据增强]
    B --> C[证据校验 / 审核流程]
    C --> D[Train / Validation / Test]
    D --> E[Assistant-only SFT + LoRA]
    E --> F[Adapter / 最佳检查点]
    F --> G[微调前后对照实验]
```

模型推理、RAG 业务逻辑和桌面客户端相互解耦。业务层调用兼容 OpenAI 格式的模型接口，便于后续替换生成模型或推理引擎，无需重新实现检索和界面。

## 05. 核心算法设计

### 5.1 文档处理与知识库

- 优先提取 PDF 原生文本，无法获取文本时回退至 OCR。
- 对解析结果进行缓存，避免每次构建知识库都重复识别原始文档。
- 使用递归字符切分，设计 Chunk 长度 350 字符、重叠 50 字符；保存来源、页码及 Chunk 标识，便于后续溯源。
- 向量索引与原始文档元数据分离存储，构建后可直接加载。

### 5.2 BGE 稠密检索

采用 `BAAI/bge-small-zh-v1.5` 将查询与文档编码为 512 维语义向量，并进行 L2 归一化。FAISS `IndexFlatIP` 对归一化向量执行内积检索，其评分对应余弦相似度：

$$
\operatorname{sim}(q,d)=\frac{q^Td}{\|q\|_2\|d\|_2}
$$

该方法支持基于语义相似性的召回，不要求查询和文档包含完全相同的关键词。

### 5.3 BM25 稀疏检索

利用 Jieba 对中文文本分词，并使用 BM25 计算问题与文档之间的词项相关性。与稠密检索互补，适用于法规名称、专业术语等关键词匹配场景。

$$
\operatorname{BM25}(q,d)=\sum_{t\in q}\operatorname{IDF}(t)\frac{f(t,d)(k_1+1)}{f(t,d)+k_1(1-b+b|d|/\operatorname{avgdl})}
$$

### 5.4 RRF 混合检索

BGE 与 BM25 的原始分数尺度不同，项目采用 Reciprocal Rank Fusion 进行排序融合，而不是直接相加原始分数：

$$
\operatorname{RRF}(d)=\sum_{i:d\in R_i}\frac{1}{k+\operatorname{rank}_i(d)}
$$

其中 `k=60`，排名从 1 开始，仅累加文档实际出现的检索列表。

### 5.5 BGE Reranker 与上下文构建

使用 `BAAI/bge-reranker-base` 对问题和候选文档进行联合编码，并依据输出相关性分数重新排序。默认混合检索阶段的每路候选数为 20，融合后取 10 条重排，最终选取 3 条候选资料，再依据 Token 预算构建上下文。

Context Builder 将资料编号、来源、页码、文本及用户问题组织为结构化输入，结合近期会话历史构建 Prompt。超出 Token 预算的资料或历史不会强行加入。

### 5.6 多轮对话、生成与引用

- Query Rewrite 利用近期对话将省略主语或指代不明确的问题转换为检索查询。
- Qwen 接收当前问题、会话上下文及参考资料，按系统提示词生成答案。
- 引用检查通过编号解析识别无效引用，提供资料来源和警告信息。
- 资料不足时通过 Prompt 引导模型拒答，但不能保证完全避免幻觉。

## 06. 大模型参数高效微调

### 6.1 任务与数据设计

微调目标不是将铁路法规全部记忆到模型权重中，而是尝试改善模型依据参考资料回答、规范引用及资料不足拒答的行为。

数据构造流程复用已有铁路 Chunk，使用本地 Qwen 生成问题和原文证据候选，通过原文匹配校验证据，并提供人工审核流程。采用正常问答、无关资料干扰、多资料综合、资料不足拒答四种样本形式。

按原始 PDF 文件划分训练集、验证集和测试集，以降低重叠 Chunk 引起的数据泄漏风险。数据量较小，模板化增强可能导致样本多样性不足。

### 6.2 LoRA 训练原理

冻结基础模型参数 $W$，通过两个低秩矩阵学习权重增量：

$$
y=Wx+\frac{\alpha}{r}BAx
$$

其中 $A\in\mathbb{R}^{r\times d_{in}}$，$B\in\mathbb{R}^{d_{out}\times r}$，单个线性层新增可训练参数量为 $r(d_{in}+d_{out})$。

使用 Qwen Chat Template 编码训练序列，仅对 Assistant 回答及结束标记计算损失，其余位置的 Labels 设为 `-100`。通过 PEFT、Trainer、混合精度、梯度累积及 Gradient Checkpointing 完成训练，并依据验证集损失保存最佳 Adapter。

### 6.3 训练配置

| 参数 | 配置 |
| --- | --- |
| 基础模型 | Qwen2.5-1.5B-Instruct |
| 微调方式 | SFT + LoRA |
| LoRA Rank / Alpha | 8 / 16 |
| LoRA Dropout | 0.05 |
| 目标层 | q_proj、k_proj、v_proj、o_proj、gate_proj、up_proj、down_proj |
| Batch Size | 1 |
| 梯度累积步数 | 8 |
| 学习率 | 2e-4 |
| Epoch | 3 |
| 最大训练序列长度 | 1024 |
| 优化器 | AdamW |
| Loss | Assistant-only Cross Entropy |
| 显存优化 | 混合精度、Gradient Checkpointing、动态 Padding |
| GPU | NVIDIA RTX 4060 Ti 8GB |

## 07. 实验评价与结果

### 7.1 检索策略消融实验

对稠密检索、稀疏检索、混合检索和重排序四种方案进行比较。

| 实验方案 | SourceHit@3 ↑ | MRR@3 ↑ | 平均检索耗时 ↓ |
| --- | ---: | ---: | ---: |
| E0 — Dense | 0.80 | 0.80 | 10.20 ms |
| E1 — Sparse | 0.80 | 0.60 | **0.46 ms** |
| E2 — Hybrid | 0.80 | 0.80 | 9.34 ms |
| E3 — Hybrid + Reranker | 0.80 | 0.80 | 832.41 ms |

**实验分析：** 在当前 5 个测试问题上，混合检索和重排序没有取得明确的命中率提升；CPU 重排序增加了较大的时间开销。当前系统保留重排序模块以呈现完整的多阶段检索架构，其实际收益仍需更大规模评价验证。

SourceHit@3 为文件级来源命中指标，不等价于 Chunk 级 Recall@3。该评价采用单一预期文件标签，可能遗漏其他同样相关的来源。

### 7.2 LoRA 训练结果

| 指标 | 实测结果 |
| --- | ---: |
| 训练轮数 | 3 |
| Validation Loss | 0.12554 |
| PyTorch 峰值已分配显存 | 4.44 GiB |
| 验证吞吐量 | 4.022 samples/s |

在单张 8GB 消费级显卡上完成参数高效微调，无需采用 QLoRA 量化训练。峰值显存为 PyTorch 已分配显存，不代表整张 GPU 的实际总占用。

### 7.3 微调前后对照实验

采用 20 条独立测试样本（15 条可回答、5 条应拒答），保持输入参考资料及生成参数一致，对同一基础模型分别关闭和开启 LoRA Adapter 进行评价。

| 评价指标 | E0 原始 Qwen | E1 LoRA Qwen |
| --- | ---: | ---: |
| 合法引用率 ↑ | 66.67% | **73.33%** |
| 引用完全匹配率 ↑ | **60.00%** | 53.33% |
| 拒答准确率 ↑ | **90.00%** | 75.00% |
| 拒答召回率 ↑ | 60.00% | **80.00%** |
| 错误拒答率 ↓ | **0.00%** | 26.67% |
| Answer F1 ↑ | **72.17%** | 37.22% |
| 平均生成耗时 | 2.292 s | 1.845 s |
| 平均生成 Token 数 | 64.80 | 28.85 |

**实验结论：** LoRA 微调提升了合法引用率和拒答召回率，但出现过度拒答、回答长度缩短及答案字符匹配程度下降等问题。生成耗时下降伴随输出缩短，不足以证明单 Token 推理速度提升。

在本次小规模实验中，原始模型的综合表现更好。因此 **RailMind 正式问答系统继续采用原始 Qwen2.5-1.5B-Instruct，不接入本次 LoRA Adapter**。项目保留微调代码及实验记录，不将负向实验描述为性能提升。

Answer F1 为字符重合评价，拒答指标使用严格文本匹配，引用合法性仅反映编号检查。上述指标不能替代语义正确性、事实忠实度及人工评价。

## 08. 技术栈

| 层级 | 技术方案 |
| --- | --- |
| 编程语言 | Python、JavaScript、HTML、CSS |
| 深度学习 | PyTorch、CUDA、Hugging Face Transformers |
| 大语言模型 | Qwen2.5-1.5B-Instruct |
| 向量检索 | BGE-small-zh-v1.5、FAISS |
| 关键词与混合检索 | Jieba、BM25、RRF |
| 重排序 | BGE Reranker |
| 文档处理 | PyMuPDF、PaddleOCR |
| 模型微调 | PEFT、LoRA、Trainer、Accelerate |
| 业务与模型服务 | FastAPI、Uvicorn、Pydantic |
| 桌面与前端 | Electron、Vue3、Vite、SVG、CSS Animation、Markdown-it |
| 通信 | HTTP/JSON、SSE（模型服务）、IPC、ContextBridge |
| 工程管理 | Conda、npm、Git、PowerShell |

## 09. 项目目录

```text
RailMind/
├── app/
│   ├── core/                  # 全局配置
│   ├── ingestion/             # PDF、OCR、清洗、切分
│   ├── llm/                   # 模型客户端、Prompt、会话管理
│   ├── retrieval/             # Embedding、FAISS、BM25、RRF、Reranker
│   └── rag/                   # 查询重写、上下文构建、RAG Pipeline
├── services/
│   ├── model_server.py        # Qwen 模型推理服务
│   └── api_server.py          # RAG 业务后端
├── training/
│   ├── build_sft_data.py      # SFT 数据构建
│   ├── dataset.py             # Tokenizer、Labels、动态 Padding
│   ├── train_lora.py          # LoRA 微调
│   └── evaluate.py            # 微调对照实验
├── desktop/
│   ├── electron/
│   │   ├── main.cjs           # 窗口管理、API 代理
│   │   └── preload.cjs        # 安全 IPC 桥接
│   ├── src/
│   │   ├── api/               # 业务 API 封装
│   │   ├── components/        # 灵宠、来源卡片、悬浮窗口
│   │   ├── App.vue            # 聊天主界面
│   │   ├── main.js            # Vue 入口
│   │   └── style.css          # 界面样式
│   ├── package.json
│   └── package-lock.json
├── tests/                     # 功能测试与检索实验
├── data/                      # 本地 PDF、缓存、索引、SFT 数据
├── outputs/                   # 本地实验输出及 Adapter
├── docs/                      # 公开实验记录与项目文档（可选）
├── build_index.py             # 离线构建知识库
├── requirements-lock.txt      # Python 环境快照
├── start.cmd                  # Windows 一键启动入口
├── start.ps1                  # 本地服务进程管理
├── RailMind.ico               # Windows 快捷方式及窗口图标
├── RailMind.png               # 同款 README 展示图标
├── .gitignore
└── README.md
```

目录展示主要模块。本地生成的知识库、模型权重、缓存、前端依赖和构建产物不随源码仓库发布。

## 10. 安装与运行

### 10.1 环境准备

项目主要面向 Windows + NVIDIA CUDA 环境。开发及微调使用 RTX 4060 Ti 8GB GPU。

1. 安装 Conda、Git、满足当前 Vite 版本要求的 Node.js（建议兼容的 LTS 版本）。
2. 创建或激活 `railmind` Python 环境，并根据本机 CUDA 驱动安装相匹配的 PyTorch。
3. 参考 `requirements-lock.txt` 配置其余 Python 依赖。该文件为开发环境快照，可能包含平台相关依赖，不保证跨操作系统或 CUDA 版本直接复现。
4. 提前下载并缓存所需模型。项目不附带基础模型权重。

| 用途 | Hugging Face 模型标识 |
| --- | --- |
| 生成模型 | `Qwen/Qwen2.5-1.5B-Instruct` |
| 向量模型 | `BAAI/bge-small-zh-v1.5` |
| 重排序模型 | `BAAI/bge-reranker-base` |

部分加载代码使用 `local_files_only=True`，请提前完成下载。扫描型 PDF 还需准备对应的 PaddleOCR 模型。

### 10.2 构建铁路知识库

将合法获取的铁路资料 PDF 放入 `data/documents/`。实验使用的文档包括铁路安全管理条例、铁路旅客运输规程、铁路设备质量安全监督管理办法、铁路旅客运输安全检查管理办法和铁路技术标准管理办法。

在项目根目录运行：

```powershell
conda activate railmind
python build_index.py
```

程序生成文本元数据与 FAISS 索引，默认保存在 `data/indexes/railway/`。初次 OCR 可能耗时较长。

### 10.3 构建桌面前端

```powershell
cd desktop
npm.cmd ci
npm.cmd run build
cd ..
```

Windows PowerShell 中使用 `npm.cmd` 可以避免 `npm.ps1` 执行策略限制。若 Electron 首次运行需要下载运行环境，请保持网络可用。

### 10.4 手动启动（开发与故障排查）

终端 1：在项目根目录启动 Qwen 模型服务。

```powershell
conda activate railmind
python -m uvicorn services.model_server:app --host 127.0.0.1 --port 8001
```

终端 2：在项目根目录启动 RAG 业务后端。

```powershell
conda activate railmind
python -m uvicorn services.api_server:app --host 127.0.0.1 --port 8000
```

终端 3：启动桌面客户端。

```powershell
cd desktop
npm.cmd run desktop
```

也可以在 `desktop/` 下执行 `npm.cmd run dev`，通过 `http://127.0.0.1:5173` 使用浏览器版界面。业务接口文档位于 `http://127.0.0.1:8000/docs`。

### 10.5 业务接口

| Method | Endpoint | 功能 |
| --- | --- | --- |
| GET | `/api/health` | 业务服务及模型端口状态 |
| POST | `/api/chat` | 执行完整 RAG 问答 |
| GET | `/api/history/{session_id}` | 获取当前会话历史 |
| POST | `/api/clear` | 清空指定会话 |

问答请求示例：

```json
{
  "query": "铁路旅客办理退票有哪些规定？",
  "session_id": "demo-001",
  "use_rewrite": true
}
```

返回数据包含模型回答、查询重写结果、参考资料、引用检查结果、Token 统计和业务处理耗时等信息。服务默认绑定本地回环地址，当前版本不提供面向公网的鉴权或多租户隔离。

## 11. 一键启动与桌面快捷方式

完成环境配置、知识库构建及前端构建后，首先执行 `conda info --base` 查看 Conda 安装目录，并根据实际路径配置 `start.ps1` 的 `$CondaRoot`。

双击项目根目录的 `start.cmd`，启动器将按顺序检查或启动模型服务、RAG 业务服务与 Electron 客户端。快捷方式可通过以下 PowerShell 命令创建（在项目根目录执行）：

```powershell
$Root = (Get-Location).Path
$Desktop = [Environment]::GetFolderPath('Desktop')
$Shell = New-Object -ComObject WScript.Shell
$Shortcut = $Shell.CreateShortcut((Join-Path $Desktop 'RailMind.lnk'))
$Shortcut.TargetPath = Join-Path $Root 'start.cmd'
$Shortcut.WorkingDirectory = $Root
$Shortcut.Description = 'RailMind 铁路智能知识助手'
$Shortcut.IconLocation = "$(Join-Path $Root 'RailMind.ico'),0"
$Shortcut.Save()
```

创建完成后，双击桌面 RailMind 图标即可调用启动脚本。该方式仍依赖本地 Conda 环境、已下载模型、知识库与 Electron 运行环境，并非包含全部依赖的独立 EXE 安装包。

## 12. 复现实验

### 检索策略消融与 RAG 验证

在索引及模型准备完成后，启动模型服务，在项目根目录执行：

```powershell
python -m tests.integration_rag
```

### SFT + LoRA 微调实验

先启动原始 Qwen 模型服务，再构建及审核候选样本：

```powershell
python -m training.build_sft_data
# 检查 data/sft/review.json 中的证据、引用、拒答与 keep 标记
python -m training.build_sft_data --export
```

关闭模型服务及其他占用 GPU 的进程，释放显存后执行：

```powershell
python -m training.train_lora
python -m training.evaluate
```

主要结果文件（本地生成）：

```text
outputs/rag/ablation_summary.csv
outputs/rag/ablation_details.json
outputs/rag/rag_results.json
outputs/lora/training_log.json
outputs/lora/evaluation_summary.json
outputs/lora/evaluation_details.json
outputs/lora/best_adapter/
```

如需在仓库公开结果，可将审核过的实验汇总复制至 `docs/`；不建议上传模型权重、原始资料和完整敏感问答记录。

## 13. 项目局限与后续方向

- 当前知识库及评价样本规模有限，需要增加高质量 Chunk 级相关性标注和人工忠实度评价。
- 重排序在小规模实验中未显示命中率收益，且产生较明显的 CPU 推理开销。
- 引用编号合法不代表对应事实一定正确，仍需完善证据支持性检查和拒答校准。
- 小规模 LoRA 微调出现过度拒答，后续应优先提高数据质量与表达多样性，而非盲目增加训练轮数。
- 会话历史采用内存管理，服务重启后不保留；桌面问答当前采用非流式业务接口。
- 目前面向本地单用户演示，尚未完成跨平台安装包、生产级并发与安全部署验证。
- Agent、QLoRA、DPO、PPO、GRPO、Flash Attention 专项性能测试及 vLLM 部署属于理论学习或未来优化方向，不作为当前系统已实现并验证的成果。

## 14. 参考项目与声明

- [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- [BGE Embedding](https://huggingface.co/BAAI/bge-small-zh-v1.5) / [BGE Reranker](https://huggingface.co/BAAI/bge-reranker-base)
- [FAISS](https://github.com/facebookresearch/faiss)
- [Hugging Face Transformers](https://github.com/huggingface/transformers) / [PEFT](https://github.com/huggingface/peft)
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [FastAPI](https://fastapi.tiangolo.com/) / [Vue.js](https://vuejs.org/) / [Electron](https://www.electronjs.org/)

本项目用于人工智能算法学习、工程实践及技术研究，不作为正式铁路业务决策、法律法规解释或安全操作依据。实际业务应以权威部门发布的现行有效文件为准。第三方模型、软件及文档遵循各自的许可与使用条款。

---
<p align="center"><strong>RailMind · 让铁路知识触手可及</strong></p>
