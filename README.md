# 学术文献深度综述 Agent

一个端到端的自主文献综述系统，基于 Claude API。

## 工作流程

```
检索词生成 → 多源检索 → 滚雪球扩展 → 全文下载 → 逐篇分析 → 主题聚类 → 章节撰写 → Markdown 输出
   (LLM)    (arXiv+S2)  (引用网络)   (PDF解析)    (LLM)      (LLM)      (LLM)
```

## 安装

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY="sk-ant-..."

# 可选：Semantic Scholar API key（提高速率限制，不必需）
export S2_API_KEY="..."
```

## 用法

```bash
# 基础用法
python literature_review_agent.py "transformer attention mechanisms"

# 完整参数
python literature_review_agent.py "对比学习在视觉-语言模型中的应用" \
    --max-papers 30 \
    --depth 2 \
    --output review.md \
    --model claude-sonnet-4-6 \
    --synthesis-model claude-opus-4-7
```

## 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `topic` | - | 综述主题（位置参数，中英文均可） |
| `--max-papers` | 25 | 目标纳入论文数 |
| `--depth` | 1 | 搜索深度（2 启用滚雪球扩展） |
| `--output` | review.md | 输出 Markdown 路径 |
| `--model` | claude-sonnet-4-6 | 分析阶段模型（量大、性价比） |
| `--synthesis-model` | claude-opus-4-7 | 撰写阶段模型（质量优先） |
| `--cache-dir` | .litreview_cache | 缓存目录 |

## 关键设计

**1. 多源互补**：arXiv 给到最新预印本，Semantic Scholar 给到引用计数与跨学科覆盖。

**2. 分级模型**：每篇论文用便宜的 Sonnet 做结构化提取；最终综述用 Opus 撰写。

**3. 完整缓存**：`.litreview_cache/{papers,pdfs,analyses}` 三级缓存，断点续跑、零浪费。

**4. 引用追踪**：LLM 写作时使用 `[CITE:paper_id]` 占位符，渲染阶段统一替换为编号 + 生成参考文献节。

**5. 相关性筛选**：每篇论文带 `relevance_score`，自动过滤跑题文献。

## 输出结构

生成的 `review.md` 包含：
- 引言（背景 + 总览）
- 4-7 个主题章节（自动聚类）
- 结论与展望
- 编号参考文献（含链接）
- 附录：纳入论文表格（含一句话总结）

## 扩展点

* 增加更多检索源（PubMed、IEEE Xplore、ACL Anthology）→ 实现新的 `*Source` 类
* 替换 PDF 解析器为 GROBID 等专业工具 → 修改 `PDFFetcher`
* 接入向量检索做查重/去冗余 → 在 `_step6_filter_relevance` 后插入
* 输出 LaTeX/Word → 替换 `_render_markdown` 为对应渲染器

## 注意

- 默认无网测试不可用，需要：(a) 网络访问 arxiv.org / api.semanticscholar.org / 各 PDF 源；(b) 有效的 ANTHROPIC_API_KEY
- 大量论文跑一次可能消耗几美元 API 费用，建议先用小 `--max-papers` 测试
- Semantic Scholar 免费额度有速率限制，若频繁失败可申请 API key
