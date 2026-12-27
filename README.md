# 小说知识库构建系统

基于本地大模型（Ollama）的小说知识库自动构建系统，从标杆小说作品中提取世界观、人物档案、大纲结构、写作风格、对话/描写样本等多维度知识，为 AI 辅助小说创作提供 **RAG 知识外挂** 支持。

---

## 真实需求定位（重要，请勿偏移）

> **本知识库是"纯知识外挂"，不是创作管理平台。**
> **本知识库是"全类型通用"，不是"偏网文向"。**

### 核心设计原则

1. **全类型通用**：支持网文、传统文学、科幻、悬疑、历史、言情、武侠、奇幻等所有小说类型
   - Prompt 不使用网文特有术语（如"打脸/升级/爽点"），改用通用术语（如"高潮/张力点/情感爆发"）
   - 场景类型、技法分类根据 `category` 字段自适应
   - 类型特定元素（如感情线/线索推理/升级体系）按需提取，没有则返回空数组

2. **纯知识外挂**：只存储标杆作品的结构化知识，不存储用户创作数据
   - 输入：标杆小说作品（如《斗破苍穹》《诡秘之主》《三体》《白夜行》等顶尖作品）
   - 输出：多维度结构化知识 + 向量语义索引
   - 服务对象：Reasonix 的创作 Skill（通过 FastAPI 接口调用）

3. **高质量提取**：Prompt 设计确保提取的数据有用、详细、能作为创作参考
   - 所有原文摘录必须原封不动复制，禁止改写
   - 关键维度（如人物弧光、冲突升级、信息管理策略）必须深度分析
   - 提供原文示例和技法分析，便于 Skill 对标学习

### 核心工作流

```
用户在 Reasonix 中创作
        │
        ▼
Reasonix 创作 Skill 调用 DeepSeek API 生成初稿
（世界观/人物档案/写作风格指南/大纲/细纲/正文）
        │
        ▼
Reasonix 创作 Skill 调用本知识库 FastAPI 搜索标杆知识
（按创作维度/写作技法/人物类型/语义搜索）
        │
        ▼
Skill 将标杆知识与初稿对比，完善/打磨/优化创作内容
```

### 本知识库的角色

- **输入**：标杆小说作品（如《斗破苍穹》《诡秘之主》等顶尖作品）
- **输出**：从标杆作品中提取的多维度结构化知识 + 向量语义索引
- **服务对象**：Reasonix 的创作 Skill（通过 FastAPI 接口调用）
- **价值**：让 Skill 在创作时能随时查阅"顶尖小说家是怎么写的"，对标优化

### 本知识库 **不做** 的事

- ❌ 不存储用户的创作项目数据（创作数据在 Reasonix 管理）
- ❌ 不管理用户小说的版本迭代
- ❌ 不替代创作写作过程（那是 Reasonix + DeepSeek 的职责）
- ❌ 不存储用户的章节细纲、风格指南等创作产物

---

## 知识库能解决什么

### 1. 世界观创作辅助
> 场景：Skill 生成了一份力量体系设定初稿，想看看标杆作品是怎么设计力量体系的

- `GET /api/kb/search/world?module=力量体系` → 返回标杆作品的力量体系设计
- `GET /api/kb/search/world?module=社会阶层&book_name=诡秘之主` → 返回特定作品的社会结构

### 2. 人物档案创作辅助
> 场景：Skill 设计了一个反派角色，想参考标杆作品的反派是怎么塑造的

- `GET /api/kb/search/character?role_type=反派` → 返回标杆作品的反派角色档案
- `GET /api/kb/search/character?query=复杂动机的高智商反派` → 语义搜索最相似的角色

### 3. 写作风格/技法参考
> 场景：Skill 写了一段对话，想看看标杆作品怎么处理对话中的潜台词

- `GET /api/style/dialogue-samples?scene_type=对话` → 返回对话样本+潜台词分析
- `GET /api/style/skills?skill_name=打脸` → 按技法名称检索相关写作技法

### 4. 大纲/结构设计参考
> 场景：Skill 在设计三幕结构，想参考标杆作品的结构编排

- `GET /api/plot/volume-outlines?book_name=诡秘之主` → 返回标杆作品的分卷大纲（主题/冲突/弧光）
- `GET /api/plot/conflict-escalation?book_name=诡秘之主` → 返回标杆作品的冲突升级设计

### 5. 正文范文参考
> 场景：Skill 要写一段打斗场景，想看看标杆作品的打斗是怎么写的

- `GET /api/kb/search/excerpt?scene_type=打斗` → 返回打斗场景的范文段落
- `GET /api/kb/search/excerpt?query=紧张氛围的环境描写` → 语义搜索相关描写

### 6. 综合语义搜索（最强大）
> 场景：Skill 生成了一段世界观设定初稿，想让知识库返回最相似的标杆设定供参考

- `POST /api/kb/search/comprehensive` + 发送初稿文本 → 按多维度返回最相关的标杆知识

### 7. 正文质量评审（对标标杆）
> 场景：Skill 写完了一章正文，想和标杆作品对比，找出差距

- `POST /api/kb/review` + 发送章节正文 → 多维度打分 + 问题标记 + 修改建议 + 改写示范

### 8. 知识库引用推荐
> 场景：Skill 开始一个新项目，想知道哪些标杆作品最值得参考

- `POST /api/kb/recommend` + 发送题材/类型 → 按维度推荐最相关的标杆作品

### 9. 跨书对比分析（高级功能）
> 场景：Skill 想了解"顶尖作者们在感情线设计上是怎么处理的，有什么共同规律"

- `POST /api/kb/compare` + 发送对比维度（如"感情线设计"、"高潮铺垫方式"） → 返回多本书的共同模式、各自特色和最佳实践建议

### 10. 常见错误模式查询（高级功能）
> 场景：Skill 写完一段对话，想检查是否犯了常见错误

- `GET /api/kb/mistakes?dimension=对话` → 返回对话维度的常见错误模式、典型表现、修正方向和标杆范文

### 11. 上下文感知推荐（高级功能）
> 场景：Skill 正在写一段打斗，不知道"该参考什么"，让知识库主动推荐

- `POST /api/kb/context-push` + 发送当前创作内容片段 → 自动识别场景类型，推送最相关的范文、技法、结构建议和错误警告

### 12. 技法组合模板查询（高级功能）
> 场景：Skill 想学习"一组技法如何组合使用"，而非单个技法

- `GET /api/kb/combos?scene_type=打斗` → 返回打斗场景的技法组合模板（如：铺垫轻视→主角沉默→实力展示→旁观者震惊），包括技法序列、每个技法的作用、适用场景和变体建议

### 13. 高潮段落/名场面搜索
> 场景：Skill 创作高潮段落时，想参考标杆作品的名场面写法

- `GET /api/kb/search/climax?excerpt_type=决战` → 返回决战类型的高潮段落原文+技法分析
- `GET /api/kb/search/climax?query=情感爆发` → 语义搜索最相关的高潮段落

### 14. 金句/名句搜索
> 场景：Skill 创作时想参考标杆作品的经典台词和哲理句

- `GET /api/kb/search/quotes?quote_type=哲理句` → 返回哲理类金句+上下文+技法分析
- `GET /api/kb/search/quotes?query=经典台词` → 语义搜索最相关的名句

### 15. 书籍统计指标查询
> 场景：Skill 想了解标杆作品的量化写作特征（字数、对话占比、节奏模式等）

- `GET /api/style/statistics?book_name=诡秘之主` → 返回该书的总字数、平均章节字数、对话占比、段落长度分布、节奏模式等量化指标

## 硬件要求

- **显存**: 16G（如 RTX 4080/4090）
- **内存**: 16G+
- **磁盘**: 根据小说库规模，建议 50G+

## 模型要求

通过 Ollama 安装以下模型：

```bash
ollama pull qwen2.5:7b        # 中等复杂度 Stage（A/B/C/E/K/CTX）
ollama pull qwen14b:latest    # 高复杂度 Stage（D/F/G/H/J/L/M/N/O）
```

## 流水线与 Stage 分配

主流程由 `novel_analyzer.py` 按三层依赖顺序执行；每个 Stage 支持断点续跑与质量自检（Stage Q）。

```
Layer 1: Stage A                        章节摘要 / 人物状态 / 关键事件
Layer 2: Stage B / C / D / I            技法 / 文风指纹 / 世界观与人设 / 纯统计
Layer 3: Stage E / F / G / H / O        卷大纲 / 样本库 / 人物深挖 / 宏观分析 / 事件因果图谱
在线:    Stage J / K                    正文评审 / 知识库引用推荐（不在构建流水线中，服务期按需调用）
离线:    Stage L / M / N                跨书对比 / 错误模式 / 技法组合（由 run_advanced_stages.py 单独执行）
```

| Stage | 职责 | 模型 | 并发 workers |
|---|---|---|---|
| A | 章节摘要、人物状态追踪、关键事件 | qwen2.5:7b | 2 |
| B | 写作技法、高潮/张力点 | qwen2.5:7b | 2 |
| C | 文风指纹、感官映射、经典摘录 | qwen2.5:7b | 2 |
| D | 世界观 7 维、人物档案、编年史、势力关系、设定演变 | qwen14b:latest | 2 |
| E | 卷大纲、伏笔、人物状态快照、章节功能 | qwen2.5:7b | 1 |
| F | 对话/描写/动作/转场/高潮/金句等样本库 | qwen14b:latest | 2 |
| G | 人物语言风格、行为标志、关系动态 | qwen14b:latest | 2 |
| H | 全书宏观分析（结构 / 技法 / 类型三组） | qwen14b:latest | 1 |
| I | 书籍统计指标（无 LLM） | 纯规则 | - |
| J | 正文质量评审（在线，写 `chapter_reviews`） | qwen14b:latest | 2 |
| K | 知识库引用推荐（在线，写 `kb_references`） | qwen2.5:7b | 1 |
| L | 跨书对比分析（离线，写 `cross_book_comparisons`） | qwen14b:latest | 1 |
| M | 常见错误模式提取（离线，写 `common_mistakes`） | qwen14b:latest | 1 |
| N | 技法组合模板提取（离线，写 `technique_combinations`） | qwen14b:latest | 1 |
| O | 事件抽取与事件因果图谱 | qwen14b:latest | 1 |
| Q | 规则质量自检（不调用 LLM） | 纯规则 | - |
| CTX | 上下文场景识别 | qwen2.5:7b | 2 |

Embedding 使用 `bge-m3`（`BAAI/bge-m3`，1024 维，强制 CPU 运行避免与 LLM 抢显存）。

> 说明：Stage L / M / N 为离线高级分析，**不会在主流程中自动执行**。未执行时
> `cross_book_comparisons`、`common_mistakes`、`technique_combinations` 三张表为空，
> `/api/kb/compare`、`/api/kb/mistakes`、`/api/kb/combos` 会返回空结果。

## 安装与依赖

```bash
python -m venv venv
.\venv\Scripts\Activate.ps1

# 推荐：按锁定文件安装完整传递依赖（已验证环境：Python 3.14.6 / Windows）
pip install -r requirements.lock.txt

# 或者只安装直接依赖（requirements.txt 中的版本号同样已固定）
pip install -r requirements.txt
```

> `requirements.lock.txt` 由已验证 venv 的 `pip freeze` 导出。其中
> `torch / torchvision / torchaudio` 为 cu128 nightly 构建，换机器时请改用与本机
> CUDA 匹配的稳定版或配置 PyTorch nightly 源。

## 使用

### 构建知识库

1. 修改 `novel_analyzer.py` 中的 `NOVELS_ROOT_DIR` 为你的小说库目录
2. 确保 Ollama 服务已启动
3. 运行：

```bash
python novel_analyzer.py                      # 全量（跳过已完成的 Stage）
python novel_analyzer.py --only 诛仙          # 只处理指定书名（支持部分匹配）
python novel_analyzer.py --start-from 2       # 从指定 Layer 开始
python novel_analyzer.py --reset-chroma       # 清空并重建 ChromaDB（切换 embedding 模型时用）
python novel_analyzer.py --full               # 不采样，全量处理所有 chunk
```

### 运行离线高级 Stage

```bash
python run_advanced_stages.py                 # 依次执行 L / M / N
python run_advanced_stages.py --only L        # 只执行 Stage L
python run_advanced_stages.py --skip M        # 执行 L 和 N
python run_advanced_stages.py --incremental   # 只处理新增书籍
```

### 启动 API 服务

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

API 文档访问：`http://localhost:8000/docs`

可选环境变量：

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `NOVEL_KB_API_KEY` | 未设置（免鉴权） | 设置后除 `/`、`/health`、`/docs`、`/redoc`、`/openapi.json` 外，请求需带 `X-API-Key` 请求头（或 `api_key` 查询参数）；CORS 预检 `OPTIONS` 自动放行 |
| `NOVEL_KB_CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173` | 逗号分隔的允许跨域来源 |
| `NOVEL_KB_QUALITY_BLOCK` | 未设置（仅记录） | 设为 `1` 时，质量自检出现 critical 问题会阻止 Stage 标记完成 |

> 进度文件 `novel_kb/process_manifest.json` 每次保存前会自动保留上一版为 `.bak`，主文件损坏时 `load_manifest` 会回退读取备份。

### 运行测试

测试只依赖标准库 `unittest`，不需要额外安装依赖、不会访问真实数据库或 Ollama：

```bash
.\venv\Scripts\python -m unittest discover -s tests -v
```

覆盖范围：`as_dict_list` / `generate_id` / `safe_parse_json` / `clean_novel_text`，
Stage B / Stage C 入库阶段对 LLM 脏输出的容错回归，以及 API 路由、混合检索、
数据库无损迁移、断点缓存、Chroma / 图谱持久化、可选鉴权等修复的回归测试。

## 项目结构

```
novel-knowledge-base/
├── novel_analyzer.py              # 主入口（三层流水线调度）
├── run_advanced_stages.py         # 离线高级 Stage 执行脚本（L/M/N）
├── requirements.txt               # 直接依赖（版本固定）
├── requirements.lock.txt          # 完整传递依赖锁定（pip freeze）
├── config/
│   └── settings.py                # 全局配置（模型/并发/上下文/路径）
├── core/
│   ├── ollama_client.py           # Ollama API 封装、重试、JSON 解析
│   ├── db.py                      # SQLite 数据库管理（44 张表）
│   ├── chroma_client.py           # ChromaDB 向量库管理
│   ├── chroma_utils.py            # ChromaDB 辅助工具
│   ├── graph.py                   # 知识图谱管理（NetworkX / GraphML）
│   ├── context_analyzer.py        # 上下文分析（场景识别 + 查询策略映射）
│   ├── search_utils.py            # 混合检索工具
│   ├── stage_result.py            # Stage 结果封装
│   └── utils.py                   # 通用工具（清洗/切分/ID/LLM 输出防御等）
├── stages/
│   ├── base.py                    # Stage 基类（缓存/并发/质量自检挂载）
│   ├── stage_a.py                 # 剧情摘要与人物状态
│   ├── stage_b.py                 # 技法与高潮/张力点
│   ├── stage_c.py                 # 文风指纹与感官映射
│   ├── stage_d.py                 # 世界观与人物深度提取
│   ├── stage_e.py                 # 卷大纲、伏笔、状态快照、章节功能
│   ├── stage_f.py                 # 对话/描写/动作/转场/高潮/金句样本库
│   ├── stage_g.py                 # 人物深度特征
│   ├── stage_h.py                 # 全书宏观分析
│   ├── stage_i.py                 # 纯统计模块
│   ├── stage_j.py                 # 正文质量评审（在线）
│   ├── stage_k.py                 # 知识库引用推荐（在线）
│   ├── stage_l.py                 # 跨书对比分析（离线）
│   ├── stage_m.py                 # 常见错误模式提取（离线）
│   ├── stage_n.py                 # 技法组合模板提取（离线）
│   ├── stage_o.py                 # 事件因果图谱
│   └── stage_q.py                 # 规则质量自检（QualityChecker）
├── api/
│   ├── main.py                    # FastAPI 主应用
│   ├── schemas.py                 # Pydantic 数据模型
│   └── routes/
│       ├── worldbuilding.py       # 世界观查询
│       ├── character.py           # 人物查询
│       ├── plot.py                # 大纲/结构/伏笔查询
│       ├── style.py               # 写作风格查询
│       ├── excerpt.py             # 样本库语义搜索
│       └── creative.py            # 知识库搜索引擎（面向 Reasonix Skill）
├── data/
│   └── anti_ai_patterns.json      # 去 AI 味判据库
└── tests/
    ├── test_utils.py              # 工具函数单元测试
    └── test_stage_inserts.py      # Stage B/C 入库脏数据回归测试
```

## 知识库覆盖维度

### 世界观设定
力量体系/科技树、日常生活体系、禁忌与边界、冲突根源图谱、地理空间拓扑、经济与资源体系、语言与文化符号

### 人物档案
基础信息、性格画像、欲望 vs 需求、秘密、恐惧、社交面具、成长代价、语言风格样本、行为标志样本、关系动态演变

### 大纲结构
卷大纲、主线/支线、章节功能分类、章末钩子、伏笔追踪、信息管理策略、高潮构建链、冲突升级阶梯、信息揭露节奏、情感转变铺垫、设定演变

### 写作风格
文风指纹、感官映射、对话/描写/转场/动作/高潮/金句样本库、叙事距离控制、Show vs Tell、叙事技法、书籍统计指标

## API 接口概览

### 知识库搜索引擎（`/api/kb`，面向 Reasonix 创作 Skill）

| 方法 | 接口 | 说明 |
|---|---|---|
| GET | `/api/kb/search/world` | 世界观知识搜索（按模块/语义混合检索） |
| GET | `/api/kb/search/character` | 人物档案搜索（按角色类型/语义） |
| GET | `/api/kb/search/excerpt` | 正文样本搜索（对话/描写/转场，按场景类型/语义） |
| POST | `/api/kb/search/comprehensive` | 综合语义搜索（按 world/character/style/plot/excerpt 多维返回） |
| GET | `/api/kb/search/by-book` | 按书名检索全部知识概览（`book_name` 必填） |
| POST | `/api/kb/review` | 正文质量评审（写 `chapter_reviews`） |
| GET | `/api/kb/review/{project_name}/{chapter_index}` | 查询评审结果 |
| POST | `/api/kb/recommend` | 知识库引用推荐（写 `kb_references`） |
| GET | `/api/kb/books` | 书籍列表（按分类/标签/作者过滤） |
| POST | `/api/kb/compare` | 跨书对比分析（依赖 Stage L 产物） |
| GET | `/api/kb/mistakes` | 常见错误模式查询（依赖 Stage M 产物） |
| GET | `/api/kb/combos` | 技法组合模板查询（依赖 Stage N 产物） |
| GET | `/api/kb/search/climax` | 高潮段落/名场面搜索 |
| GET | `/api/kb/search/quotes` | 金句/名句搜索 |
| GET | `/api/kb/graph/characters` | 知识图谱：人物关系查询 |
| GET | `/api/kb/graph/chapters` | 知识图谱：章节关联查询 |
| GET | `/api/kb/graph/stats` | 知识图谱统计信息 |
| GET | `/api/kb/graph/character-relations` | 知识图谱：人物关系查询（按书/人物） |
| GET | `/api/kb/graph/plot-lines` | 知识图谱：剧情线查询 |
| POST | `/api/kb/enhance` | 通用增强接口（按文本检索可参考知识） |
| POST | `/api/kb/search/context` | 上下文感知搜索 |
| POST | `/api/kb/context-push` | 上下文感知推荐（识别场景并推送范文/技法/结构建议/常见错误） |
| GET | `/api/kb/patterns/{pattern_type}` | 模式库接口 |
| GET | `/api/kb/events/{book_name}` | 查询书籍关键事件列表 |
| GET | `/api/kb/causal-chain/{book_name}` | 查询事件因果链 |
| GET | `/api/kb/anti-ai-patterns` | 获取去 AI 味判据库 |
| GET | `/api/kb/genre-rules/{genre}` | 题材裁决规则（`genre_rules` 表已废弃，返回静态规则） |

> **已下线接口**：旧别名 `/api/kb/search/style`、`/api/kb/search/plot` 请改用
> `/api/style/*`、`/api/plot/*`；依赖已移除数据表的 `/api/kb/search/romance`、
> `/api/kb/search/mystery`、`/api/kb/search/progression`、`/api/kb/search/genre-technique`、
> `/api/kb/benchmarks/{dimension}` 已移除，感情线/悬疑线可改用 `/api/kb/graph/plot-lines`。

### 知识库维度查询（按维度精查）

| 分类 | 接口 | 说明 |
|---|---|---|
| 世界观 | `GET /api/worldbuilding/settings` | 查询世界观设定（混合检索） |
| 世界观 | `GET /api/worldbuilding/timeline` | 查询编年史 |
| 世界观 | `GET /api/worldbuilding/conflicts` | 查询冲突根源 |
| 世界观 | `GET /api/worldbuilding/search` | 语义搜索世界观设定 |
| 世界观 | `GET /api/worldbuilding/factions` | 查询势力关系网络 |
| 世界观 | `GET /api/worldbuilding/setting-evolutions` | 查询设定演变追踪 |
| 人物 | `GET /api/character/profile` | 查询人物档案（混合检索） |
| 人物 | `GET /api/character/speech-style` | 查询人物语言风格 |
| 人物 | `GET /api/character/behavior` | 查询人物行为标志 |
| 人物 | `GET /api/character/relationship` | 查询人物关系动态 |
| 人物 | `GET /api/character/search` | 语义搜索人物档案 |
| 大纲 | `GET /api/plot/subplots` | 查询支线剧情 |
| 大纲 | `GET /api/plot/foreshadowing` | 查询伏笔追踪 |
| 大纲 | `GET /api/plot/chapter-functions` | 查询章节功能分类 |
| 大纲 | `GET /api/plot/volume-outlines` | 查询卷大纲 |
| 大纲 | `GET /api/plot/revelation-pacing` | 查询信息揭露节奏 |
| 大纲 | `GET /api/plot/emotion-transitions` | 查询情感转变铺垫模式 |
| 大纲 | `GET /api/plot/information-management` | 查询信息管理策略 |
| 大纲 | `GET /api/plot/climax-buildup` | 查询高潮构建链 |
| 大纲 | `GET /api/plot/conflict-escalation` | 查询冲突升级阶梯 |
| 风格 | `GET /api/style/fingerprint` | 查询文风指纹（混合检索） |
| 风格 | `GET /api/style/sensory` | 查询感官映射 |
| 风格 | `GET /api/style/dialogue-samples` | 查询对话样本（混合检索） |
| 风格 | `GET /api/style/description-samples` | 查询描写样本（混合检索） |
| 风格 | `GET /api/style/skills` | 查询叙事技法 |
| 风格 | `GET /api/style/transitions` | 查询转场样本 |
| 风格 | `GET /api/style/summaries` | 查询风格总结 |
| 风格 | `GET /api/style/statistics` | 查询书籍统计指标 |
| 风格 | `GET /api/style/narrative-distance` | 查询叙事距离控制 |
| 风格 | `GET /api/style/show-tell` | 查询 Show vs Tell 策略 |
| 样本 | `POST /api/excerpt/search` | 语义搜索全部样本 |
| 样本 | `GET /api/excerpt/dialogue` | 搜索对话样本（混合检索） |
| 样本 | `GET /api/excerpt/description` | 搜索描写样本（混合检索） |
| 样本 | `GET /api/excerpt/classic` | 搜索经典摘录 |

### 系统

| 方法 | 接口 | 说明 |
|---|---|---|
| GET | `/` | 服务信息 |
| GET | `/health` | 健康检查 |
| GET | `/docs` | Swagger 交互文档 |
