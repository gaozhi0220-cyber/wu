#!/usr/bin/env python3
"""
学术文献深度综述 Agent (Academic Literature Deep Review Agent)
================================================================

一个端到端的自主文献综述系统：
  检索 → 滚雪球扩展 → 下载全文 → 逐篇分析 → 主题聚类 → 撰写综述 → 输出 Markdown

核心特性
--------
* 多源检索 (arXiv + Semantic Scholar)
* 滚雪球式深度检索（沿引用链向下扩展）
* PDF 全文抓取与解析（无 PDF 时回退到摘要）
* 基于 Claude 的结构化分析（每篇论文 → JSON）
* 自动主题聚类 + 章节化写作
* `[CITE:paper_id]` 引用标注 → 自动生成参考文献
* 完整缓存（断点续跑、零浪费）

用法
----
    export ANTHROPIC_API_KEY="sk-ant-..."
    pip install -r requirements.txt
    python literature_review_agent.py "transformer attention mechanisms" \\
        --max-papers 30 --depth 2 --output review.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Optional

import anthropic
import arxiv
import requests
from pypdf import PdfReader
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeRemainingColumn,
)
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)


# ==================== Configuration ====================

DEFAULT_CONFIG = {
    "model": "claude-sonnet-4-6",          # 用于逐篇分析（量大、需平衡成本）
    "synthesis_model": "claude-opus-4-7",  # 用于聚类与撰写（质量优先）
    "max_concurrent_fetches": 5,
    "max_concurrent_analyses": 3,
    "cache_dir": ".litreview_cache",
    "max_paper_chars": 80_000,
    "request_timeout": 60,
    "s2_api": "https://api.semanticscholar.org/graph/v1",
}

console = Console()
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[RichHandler(console=console, show_path=False, rich_tracebacks=True, markup=True)],
)
log = logging.getLogger("litreview")


# ==================== Data Models ====================

@dataclass
class Paper:
    """论文统一数据结构"""
    paper_id: str
    title: str
    authors: list = field(default_factory=list)
    year: Optional[int] = None
    abstract: str = ""
    venue: str = ""
    source: str = ""              # arxiv | semantic_scholar
    source_id: str = ""           # arxiv_id 或 s2_paperId
    url: str = ""
    pdf_url: str = ""
    citation_count: int = 0
    full_text: str = ""

    @classmethod
    def make_id(cls, title: str, authors: Optional[list] = None) -> str:
        authors = authors or []
        norm_title = re.sub(r"\s+", " ", title.lower().strip())
        first_author = authors[0].lower() if authors else ""
        key = f"{norm_title}|{first_author}".encode("utf-8")
        return hashlib.md5(key).hexdigest()[:12]

    def short_cite(self) -> str:
        if not self.authors:
            return f"({self.year or 'n.d.'})"
        last = self.authors[0].split()[-1]
        if len(self.authors) > 1:
            return f"{last} et al. ({self.year or 'n.d.'})"
        return f"{last} ({self.year or 'n.d.'})"


@dataclass
class PaperAnalysis:
    paper_id: str
    title: str = ""
    research_question: str = ""
    methodology: str = ""
    key_findings: list = field(default_factory=list)
    contributions: list = field(default_factory=list)
    limitations: list = field(default_factory=list)
    themes: list = field(default_factory=list)
    relevance_score: float = 0.0
    one_line_summary: str = ""


# ==================== Cache ====================

class Cache:
    """文件级缓存：论文元数据 / PDF 文本 / 分析结果"""

    def __init__(self, cache_dir: str):
        self.dir = Path(cache_dir)
        for sub in ("papers", "pdfs", "analyses"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)

    def get_paper(self, pid: str) -> Optional[Paper]:
        p = self.dir / "papers" / f"{pid}.json"
        if p.exists():
            return Paper(**json.loads(p.read_text(encoding="utf-8")))
        return None

    def save_paper(self, paper: Paper):
        p = self.dir / "papers" / f"{paper.paper_id}.json"
        p.write_text(json.dumps(asdict(paper), ensure_ascii=False, indent=2), encoding="utf-8")

    def get_pdf_text(self, pid: str) -> Optional[str]:
        p = self.dir / "pdfs" / f"{pid}.txt"
        return p.read_text(encoding="utf-8") if p.exists() else None

    def save_pdf_text(self, pid: str, text: str):
        (self.dir / "pdfs" / f"{pid}.txt").write_text(text, encoding="utf-8")

    def get_analysis(self, pid: str) -> Optional[PaperAnalysis]:
        p = self.dir / "analyses" / f"{pid}.json"
        if p.exists():
            return PaperAnalysis(**json.loads(p.read_text(encoding="utf-8")))
        return None

    def save_analysis(self, a: PaperAnalysis):
        p = self.dir / "analyses" / f"{a.paper_id}.json"
        p.write_text(json.dumps(asdict(a), ensure_ascii=False, indent=2), encoding="utf-8")


# ==================== Search Sources ====================

class ArxivSource:
    def search(self, query: str, max_results: int = 30) -> list:
        log.info(f"  [arXiv] 搜索 [italic]{query}[/italic]")
        client = arxiv.Client(page_size=min(100, max_results), delay_seconds=3, num_retries=3)
        s = arxiv.Search(query=query, max_results=max_results, sort_by=arxiv.SortCriterion.Relevance)
        out = []
        try:
            for r in client.results(s):
                authors = [a.name for a in r.authors]
                out.append(Paper(
                    paper_id=Paper.make_id(r.title, authors),
                    title=re.sub(r"\s+", " ", r.title).strip(),
                    authors=authors,
                    year=r.published.year if r.published else None,
                    abstract=re.sub(r"\s+", " ", r.summary).strip(),
                    venue="arXiv",
                    source="arxiv",
                    source_id=r.entry_id.split("/")[-1],
                    url=r.entry_id,
                    pdf_url=r.pdf_url or "",
                ))
        except Exception as e:
            log.warning(f"  [arXiv] 搜索失败: {e}")
        return out


class SemanticScholarSource:
    def __init__(self, api_base: str):
        self.base = api_base
        self.headers = {}
        if key := os.getenv("S2_API_KEY"):
            self.headers["x-api-key"] = key

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=20),
           retry=retry_if_exception_type(requests.RequestException))
    def _request(self, url: str, params: dict | None = None) -> dict:
        r = requests.get(url, params=params, headers=self.headers, timeout=30)
        if r.status_code == 429:
            time.sleep(10)
        r.raise_for_status()
        return r.json()

    def search(self, query: str, max_results: int = 30) -> list:
        log.info(f"  [S2] 搜索 [italic]{query}[/italic]")
        fields = "title,authors,year,abstract,venue,citationCount,openAccessPdf,externalIds"
        try:
            data = self._request(f"{self.base}/paper/search", {
                "query": query, "limit": min(100, max_results), "fields": fields,
            })
        except Exception as e:
            log.warning(f"  [S2] 搜索失败: {e}")
            return []
        return [self._parse_s2_item(item) for item in data.get("data", []) if item.get("title")]

    def get_references(self, s2_paper_id: str, limit: int = 20) -> list:
        if not s2_paper_id:
            return []
        try:
            data = self._request(f"{self.base}/paper/{s2_paper_id}/references", {
                "limit": limit,
                "fields": "title,authors,year,abstract,venue,citationCount,externalIds,openAccessPdf",
            })
        except Exception as e:
            log.debug(f"  [S2] 获取引用失败 {s2_paper_id}: {e}")
            return []
        out = []
        for entry in data.get("data", []):
            cited = entry.get("citedPaper") or {}
            if cited.get("title"):
                out.append(self._parse_s2_item(cited))
        return out

    @staticmethod
    def _parse_s2_item(item: dict) -> Paper:
        authors = [a["name"] for a in (item.get("authors") or []) if a.get("name")]
        ext = item.get("externalIds") or {}
        url_val = ""
        if "DOI" in ext:
            url_val = f"https://doi.org/{ext['DOI']}"
        elif "ArXiv" in ext:
            url_val = f"https://arxiv.org/abs/{ext['ArXiv']}"
        pdf_url = (item.get("openAccessPdf") or {}).get("url", "") or ""
        # If arXiv ID is available but no open PDF, construct one
        if not pdf_url and "ArXiv" in ext:
            pdf_url = f"https://arxiv.org/pdf/{ext['ArXiv']}.pdf"
        return Paper(
            paper_id=Paper.make_id(item["title"], authors),
            title=re.sub(r"\s+", " ", item["title"]).strip(),
            authors=authors,
            year=item.get("year"),
            abstract=(item.get("abstract") or "").strip(),
            venue=item.get("venue") or "",
            source="semantic_scholar",
            source_id=item.get("paperId", ""),
            url=url_val,
            pdf_url=pdf_url,
            citation_count=item.get("citationCount") or 0,
        )


# ==================== PDF Fetching ====================

class PDFFetcher:
    def __init__(self, cache: Cache, max_chars: int):
        self.cache = cache
        self.max_chars = max_chars

    def fetch(self, paper: Paper) -> str:
        cached = self.cache.get_pdf_text(paper.paper_id)
        if cached:
            return cached
        if not paper.pdf_url:
            return ""
        try:
            r = requests.get(
                paper.pdf_url, timeout=60,
                headers={"User-Agent": "litreview-agent/1.0 (research; contact: user@example.com)"},
                allow_redirects=True,
            )
            r.raise_for_status()
            content = r.content
            if not content[:5].startswith(b"%PDF"):
                return ""
            reader = PdfReader(BytesIO(content))
            parts, total = [], 0
            for page in reader.pages:
                try:
                    txt = page.extract_text() or ""
                except Exception:
                    txt = ""
                parts.append(txt)
                total += len(txt)
                if total > self.max_chars * 2:
                    break
            text = "\n\n".join(parts)
            text = re.sub(r"\n{3,}", "\n\n", text)
            text = re.sub(r"[ \t]+", " ", text)
            if len(text) > self.max_chars:
                head = text[: self.max_chars // 2]
                tail = text[-self.max_chars // 2:]
                text = f"{head}\n\n[... 中段已省略 ...]\n\n{tail}"
            self.cache.save_pdf_text(paper.paper_id, text)
            return text
        except Exception as e:
            log.debug(f"PDF 下载/解析失败 {paper.title[:40]}: {e}")
            return ""


# ==================== LLM Prompts ====================

ANALYZE_PROMPT = """你是一位严谨的学术文献分析助手。请阅读以下论文，输出 JSON 格式的结构化分析。

综述主题: {topic}

论文标题: {title}
作者: {authors}
年份: {year}
发表场合: {venue}

论文内容:
\"\"\"
{content}
\"\"\"

请只输出 JSON，不要 markdown 代码块或其他文字，字段如下:
{{
  "research_question": "本文研究的核心问题（1-2 句中文）",
  "methodology": "采用的方法/技术路线（2-3 句中文）",
  "key_findings": ["关键发现 1", "关键发现 2", "..."],
  "contributions": ["主要贡献 1", "主要贡献 2", "..."],
  "limitations": ["局限性 1", "局限性 2"],
  "themes": ["主题标签 1", "主题标签 2"],
  "relevance_score": 0.0,
  "one_line_summary": "用一句中文概括（不超过 50 字）"
}}

要求:
- relevance_score 范围 [0, 1]，反映与主题 "{topic}" 的相关程度（仅有摘要时可适度降低）
- themes 是 2-5 个简短中文标签，便于跨论文聚类（如 "对比学习"、"多模态对齐"）
- 所有字段用中文，但保留必要的英文术语
"""

QUERY_GEN_PROMPT = """为以下学术综述主题生成 4-6 个互补的英文检索词，用于 arXiv 与 Semantic Scholar。
主题: {topic}

要求:
- 涵盖主题的不同侧面（核心方法、相关技术、典型应用、评估方式）
- 每个 3-6 个英文词，避免过度重复
- 仅输出 JSON 数组，例如 ["query 1", "query 2", "query 3"]
"""

CLUSTER_PROMPT = """你是一位资深学术综述编辑。下方是若干篇论文及其主题标签，请将它们聚合成 4-7 个连贯的"综述章节"。

综述主题: {topic}

论文与标签:
{paper_themes}

请只输出 JSON，不要其他文字:
{{
  "clusters": [
    {{
      "name": "章节名称（中文，简洁有力）",
      "description": "该章节涵盖的内容（1-2 句）",
      "paper_ids": ["paper_id_1", "paper_id_2"],
      "order": 1
    }}
  ]
}}

要求:
- 章节顺序应符合学术综述的逻辑（基础理论 → 核心方法 → 拓展/应用 → 评估 → 挑战）
- 每篇论文至少出现在一个 cluster 中（可重复出现在多个）
- 章节名称避免过度宽泛，体现实质内容
"""

SECTION_PROMPT = """你是一位学术综述作者。请基于下列论文分析，撰写综述的一个章节，800-1200 字。

综述总主题: {topic}
当前章节: {section_name}
章节描述: {section_desc}

本章包含的论文分析（按相关性排序）:
{analyses}

写作要求:
1. 用学术中文写作，逻辑清晰、过渡自然，段落分明（3-5 段）
2. **每次提到具体研究时必须用 `[CITE:paper_id]` 标注**，例如 "[CITE:abc123def456] 提出..."
3. 进行真正的综合分析：对比、归纳、指出共识与分歧，而非简单罗列
4. 不使用项目符号或编号列表，全部以连贯段落呈现
5. 不要写章节标题（标题由系统添加）

直接输出正文："""

INTRO_PROMPT = """请为一篇学术综述撰写引言部分（500-800 字）。

综述主题: {topic}
共纳入 {n_papers} 篇论文，章节结构:
{toc}

要求:
1. 说明本主题的研究背景与重要性
2. 概述当前研究现状的整体格局
3. 简要预告各章节将讨论的内容
4. 学术中文，连贯成段，不使用列表
5. 不要章节标题

直接输出正文："""

CONCLUSION_PROMPT = """请为这篇关于 "{topic}" 的学术综述撰写结论部分（500-700 字）。

各章节核心要点:
{section_summaries}

要求:
1. 综合全文，提炼 3-5 个跨研究的关键洞察
2. 指出当前领域的主要挑战与开放问题
3. 提出具体可行的未来研究方向
4. 学术中文，连贯成段，不使用列表
5. 不要章节标题

直接输出正文："""


# ==================== LLM Helpers ====================

def parse_json_loose(raw: str) -> dict | list:
    """从可能含 markdown / 解释文字的输出中提取 JSON。"""
    s = raw.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    # 优先尝试整体解析
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    # 回退：取最外层 {...} 或 [...]
    for opener, closer in [("{", "}"), ("[", "]")]:
        start = s.find(opener)
        end = s.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(s[start: end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"无法解析 JSON: {raw[:200]}")


class Analyzer:
    def __init__(self, client: anthropic.Anthropic, model: str, cache: Cache):
        self.client = client
        self.model = model
        self.cache = cache

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=4, max=30))
    def call(self, prompt: str, max_tokens: int = 2000) -> str:
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text

    def analyze(self, paper: Paper, topic: str) -> Optional[PaperAnalysis]:
        cached = self.cache.get_analysis(paper.paper_id)
        if cached:
            return cached
        content = paper.full_text or paper.abstract
        if len(content.strip()) < 50:
            return None
        prompt = ANALYZE_PROMPT.format(
            topic=topic,
            title=paper.title,
            authors=", ".join(paper.authors[:5]) or "未知",
            year=paper.year or "未知",
            venue=paper.venue or "未知",
            content=content[:60_000],
        )
        try:
            raw = self.call(prompt)
            data = parse_json_loose(raw)
            analysis = PaperAnalysis(
                paper_id=paper.paper_id,
                title=paper.title,
                research_question=data.get("research_question", ""),
                methodology=data.get("methodology", ""),
                key_findings=list(data.get("key_findings") or []),
                contributions=list(data.get("contributions") or []),
                limitations=list(data.get("limitations") or []),
                themes=[t.strip() for t in (data.get("themes") or []) if t and t.strip()],
                relevance_score=float(data.get("relevance_score") or 0.0),
                one_line_summary=data.get("one_line_summary", ""),
            )
            self.cache.save_analysis(analysis)
            return analysis
        except Exception as e:
            log.debug(f"分析失败 [{paper.title[:40]}]: {e}")
            return None


class Synthesizer:
    def __init__(self, client: anthropic.Anthropic, model: str):
        self.client = client
        self.model = model

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=4, max=30))
    def call(self, prompt: str, max_tokens: int = 4000) -> str:
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text.strip()

    def cluster(self, topic: str, analyses: list, papers_by_id: dict) -> list:
        lines = []
        for a in analyses:
            paper = papers_by_id.get(a.paper_id)
            t = ", ".join(a.themes) if a.themes else "(无)"
            lines.append(f"- [{a.paper_id}] {(paper.title[:90] if paper else '')} | 主题: {t}")
        prompt = CLUSTER_PROMPT.format(topic=topic, paper_themes="\n".join(lines))
        for attempt in range(3):
            try:
                raw = self.call(prompt, max_tokens=3000)
                data = parse_json_loose(raw)
                clusters = data.get("clusters", []) if isinstance(data, dict) else []
                if clusters:
                    clusters.sort(key=lambda c: c.get("order", 99))
                    return clusters
            except Exception as e:
                log.warning(f"  聚类尝试 {attempt + 1}/3 失败: {e}")
        log.warning("  聚类失败，回退为单一聚类")
        return [{
            "name": "研究综述",
            "description": "全部纳入论文",
            "paper_ids": [a.paper_id for a in analyses],
            "order": 1,
        }]

    def write_section(self, topic: str, cluster: dict, analyses: list) -> str:
        lines = []
        for a in sorted(analyses, key=lambda x: x.relevance_score, reverse=True):
            lines.append(
                f"### [paper_id={a.paper_id}] {a.title}\n"
                f"研究问题: {a.research_question}\n"
                f"方法: {a.methodology}\n"
                f"关键发现: {'; '.join(a.key_findings)}\n"
                f"贡献: {'; '.join(a.contributions)}\n"
                f"局限: {'; '.join(a.limitations)}"
            )
        prompt = SECTION_PROMPT.format(
            topic=topic,
            section_name=cluster["name"],
            section_desc=cluster.get("description", ""),
            analyses="\n\n".join(lines),
        )
        return self.call(prompt, max_tokens=4000)

    def write_intro(self, topic: str, n_papers: int, clusters: list) -> str:
        toc = "\n".join(f"{i + 1}. {c['name']}: {c.get('description', '')}"
                        for i, c in enumerate(clusters))
        return self.call(
            INTRO_PROMPT.format(topic=topic, n_papers=n_papers, toc=toc),
            max_tokens=2000,
        )

    def write_conclusion(self, topic: str, summaries: str) -> str:
        return self.call(
            CONCLUSION_PROMPT.format(topic=topic, section_summaries=summaries),
            max_tokens=2000,
        )


# ==================== Main Agent ====================

class LiteratureReviewAgent:
    def __init__(self, topic: str, config: dict | None = None):
        self.topic = topic
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        self.cache = Cache(self.config["cache_dir"])

        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("请先设置环境变量 ANTHROPIC_API_KEY")
        self.client = anthropic.Anthropic(api_key=api_key)

        self.arxiv_src = ArxivSource()
        self.s2_src = SemanticScholarSource(self.config["s2_api"])
        self.fetcher = PDFFetcher(self.cache, self.config["max_paper_chars"])
        self.analyzer = Analyzer(self.client, self.config["model"], self.cache)
        self.synthesizer = Synthesizer(self.client, self.config["synthesis_model"])

        self.papers: dict[str, Paper] = {}
        self.analyses: dict[str, PaperAnalysis] = {}

    # ------------------ Public Entry ------------------
    def run(self, max_papers: int = 25, depth: int = 1, output: str = "review.md") -> str:
        console.print(Panel.fit(
            f"[bold cyan]学术文献深度综述 Agent[/bold cyan]\n"
            f"主题: [yellow]{self.topic}[/yellow]\n"
            f"目标论文: {max_papers} | 深度: {depth} | 输出: {output}",
            border_style="cyan",
        ))

        queries = self._step1_generate_queries()
        self._step2_search(queries, max_papers)
        if depth > 1:
            self._step3_snowball(max_papers)
        self._step4_fetch_pdfs()
        self._step5_analyze()
        self._step6_filter_relevance()
        review_md = self._step7_synthesize()

        Path(output).write_text(review_md, encoding="utf-8")
        console.print(Panel.fit(
            f"[green]✓ 综述已生成: {output}[/green]\n"
            f"纳入论文 {len(self.analyses)} 篇 · 字符数 {len(review_md)}",
            border_style="green",
        ))
        return review_md

    # ------------------ Steps ------------------
    def _step1_generate_queries(self) -> list:
        log.info("[bold][Step 1/7][/bold] 生成多角度检索词")
        try:
            raw = self.synthesizer.call(QUERY_GEN_PROMPT.format(topic=self.topic), max_tokens=500)
            data = parse_json_loose(raw)
            if isinstance(data, list) and data:
                log.info(f"  共 {len(data)} 个: {data}")
                return [str(q) for q in data]
        except Exception as e:
            log.warning(f"  生成失败，回退为原主题: {e}")
        return [self.topic]

    def _step2_search(self, queries: list, max_papers: int):
        log.info("[bold][Step 2/7][/bold] 多源初始检索")
        per_query = max(8, max_papers // max(1, len(queries)))
        for q in queries:
            for paper in self.arxiv_src.search(q, per_query):
                self._add_paper(paper)
            for paper in self.s2_src.search(q, per_query):
                self._add_paper(paper)
            time.sleep(1)
        log.info(f"  共 {len(self.papers)} 篇唯一论文")

    def _step3_snowball(self, max_papers: int):
        log.info("[bold][Step 3/7][/bold] 滚雪球扩展（追踪引用链）")
        seeds = sorted(
            [p for p in self.papers.values() if p.source == "semantic_scholar" and p.source_id],
            key=lambda p: p.citation_count, reverse=True,
        )[:10]
        added = 0
        with Progress(SpinnerColumn(), TextColumn("[cyan]{task.description}"),
                      BarColumn(), MofNCompleteColumn(), console=console) as progress:
            task = progress.add_task("沿引用扩展", total=len(seeds))
            for p in seeds:
                if len(self.papers) >= max_papers * 3:
                    break
                for ref in self.s2_src.get_references(p.source_id, limit=15):
                    if self._add_paper(ref):
                        added += 1
                progress.advance(task)
                time.sleep(1)
        log.info(f"  通过引用网络新增 {added} 篇（当前 {len(self.papers)}）")

    def _step4_fetch_pdfs(self):
        log.info("[bold][Step 4/7][/bold] 下载并解析 PDF 全文")
        targets = [p for p in self.papers.values() if p.pdf_url and not p.full_text]
        if not targets:
            log.info("  无可下载目标")
            return
        with Progress(SpinnerColumn(), TextColumn("{task.description}"),
                      BarColumn(), MofNCompleteColumn(), TimeRemainingColumn(),
                      console=console) as progress:
            task = progress.add_task("下载 PDF", total=len(targets))
            with ThreadPoolExecutor(max_workers=self.config["max_concurrent_fetches"]) as ex:
                futures = {ex.submit(self.fetcher.fetch, p): p for p in targets}
                for fut in as_completed(futures):
                    paper = futures[fut]
                    try:
                        text = fut.result()
                        if text:
                            paper.full_text = text
                            self.cache.save_paper(paper)
                    except Exception as e:
                        log.debug(f"PDF 失败: {e}")
                    progress.advance(task)
        n_full = sum(1 for p in self.papers.values() if p.full_text)
        log.info(f"  成功获取全文: {n_full}/{len(self.papers)}（其余将仅依据摘要）")

    def _step5_analyze(self):
        log.info("[bold][Step 5/7][/bold] 逐篇结构化分析（LLM）")
        targets = [p for p in self.papers.values() if (p.full_text or p.abstract)]
        with Progress(SpinnerColumn(), TextColumn("{task.description}"),
                      BarColumn(), MofNCompleteColumn(), TimeRemainingColumn(),
                      console=console) as progress:
            task = progress.add_task("分析中", total=len(targets))
            with ThreadPoolExecutor(max_workers=self.config["max_concurrent_analyses"]) as ex:
                futures = {ex.submit(self.analyzer.analyze, p, self.topic): p for p in targets}
                for fut in as_completed(futures):
                    paper = futures[fut]
                    try:
                        a = fut.result()
                        if a:
                            self.analyses[paper.paper_id] = a
                    except Exception as e:
                        log.debug(f"分析失败: {e}")
                    progress.advance(task)
        log.info(f"  完成分析 {len(self.analyses)} 篇")

    def _step6_filter_relevance(self, threshold: float = 0.35, max_keep: int = 40):
        log.info("[bold][Step 6/7][/bold] 按相关性筛选")
        ranked = sorted(self.analyses.values(), key=lambda a: a.relevance_score, reverse=True)
        kept = [a for a in ranked if a.relevance_score >= threshold][:max_keep]
        if len(kept) < 5 and len(ranked) >= 5:
            kept = ranked[:max(5, len(ranked) // 2)]
        self.analyses = {a.paper_id: a for a in kept}
        log.info(f"  保留 {len(self.analyses)} 篇高相关性论文")

    def _step7_synthesize(self) -> str:
        log.info("[bold][Step 7/7][/bold] 主题聚类 → 撰写综述")
        analyses = list(self.analyses.values())
        clusters = self.synthesizer.cluster(self.topic, analyses, self.papers)
        for c in clusters:
            log.info(f"  · {c['name']}（{len(c.get('paper_ids', []))} 篇）")

        sections, summaries = [], []
        with Progress(SpinnerColumn(), TextColumn("{task.description}"),
                      BarColumn(), MofNCompleteColumn(), console=console) as progress:
            task = progress.add_task("撰写章节", total=len(clusters) + 2)

            intro = self.synthesizer.write_intro(self.topic, len(self.analyses), clusters)
            progress.advance(task)

            for i, cluster in enumerate(clusters, 1):
                cluster_analyses = [self.analyses[pid] for pid in cluster.get("paper_ids", [])
                                    if pid in self.analyses]
                if not cluster_analyses:
                    progress.advance(task)
                    continue
                body = self.synthesizer.write_section(self.topic, cluster, cluster_analyses)
                sections.append((i, cluster["name"], body))
                summaries.append(f"{i}. {cluster['name']}: {cluster.get('description', '')}")
                progress.advance(task)

            conclusion = self.synthesizer.write_conclusion(self.topic, "\n".join(summaries))
            progress.advance(task)

        return self._render_markdown(intro, sections, conclusion)

    # ------------------ Helpers ------------------
    def _add_paper(self, paper: Paper) -> bool:
        if not paper.title or paper.paper_id in self.papers:
            return False
        cached = self.cache.get_paper(paper.paper_id)
        if cached:
            # 合并：保留已缓存的全文/补充字段
            if cached.full_text and not paper.full_text:
                paper.full_text = cached.full_text
            if cached.pdf_url and not paper.pdf_url:
                paper.pdf_url = cached.pdf_url
        self.papers[paper.paper_id] = paper
        self.cache.save_paper(paper)
        return True

    def _render_markdown(self, intro: str, sections: list, conclusion: str) -> str:
        # 收集所有引用过的 paper_id
        all_text = intro + conclusion + "".join(s[2] for s in sections)
        used_ids = set(re.findall(r"\[CITE:([a-f0-9]{6,16})\]", all_text))
        cite_order = sorted(
            [(pid, self.papers[pid]) for pid in used_ids if pid in self.papers],
            key=lambda x: ((x[1].year or 9999), x[1].title.lower()),
        )
        cite_map = {pid: i + 1 for i, (pid, _) in enumerate(cite_order)}

        def replace_cites(text: str) -> str:
            def sub(m: re.Match) -> str:
                pid = m.group(1)
                if pid in cite_map:
                    p = self.papers[pid]
                    return f"{p.short_cite()} [[{cite_map[pid]}]](#ref-{cite_map[pid]})"
                return ""
            return re.sub(r"\[CITE:([a-f0-9]{6,16})\]", sub, text)

        out = []
        today = datetime.now().strftime("%Y-%m-%d")
        out.append(f"# 文献综述：{self.topic}\n\n")
        out.append(f"*由「学术文献深度综述 Agent」自动生成 · {today}*  \n")
        out.append(f"*纳入文献 {len(self.analyses)} 篇 · 实际引用 {len(cite_map)} 篇*\n\n")
        out.append("---\n\n")
        out.append("## 引言\n\n")
        out.append(replace_cites(intro) + "\n\n")
        for i, name, body in sections:
            out.append(f"## {i}. {name}\n\n")
            out.append(replace_cites(body) + "\n\n")
        out.append("## 结论与展望\n\n")
        out.append(replace_cites(conclusion) + "\n\n")

        out.append("## 参考文献\n\n")
        for pid, p in cite_order:
            num = cite_map[pid]
            authors_str = ", ".join(p.authors[:6]) + (" et al." if len(p.authors) > 6 else "")
            line = f'<a id="ref-{num}"></a>[{num}] {authors_str} ({p.year or "n.d."}). *{p.title}*.'
            if p.venue:
                line += f" {p.venue}."
            if p.url:
                line += f" [link]({p.url})"
            out.append(line + "\n\n")

        out.append("---\n\n")
        out.append("## 附录 A：纳入论文一览\n\n")
        out.append("| ID | 题名 | 年份 | 相关性 | 一句话总结 |\n")
        out.append("|---|---|---|---|---|\n")
        for a in sorted(self.analyses.values(), key=lambda x: x.relevance_score, reverse=True):
            p = self.papers.get(a.paper_id)
            title = (a.title or "")[:60].replace("|", "/")
            summary = (a.one_line_summary or "").replace("|", "/")[:80]
            year = p.year if p else ""
            out.append(f"| {a.paper_id[:6]} | {title} | {year} | {a.relevance_score:.2f} | {summary} |\n")

        return "".join(out)


# ==================== CLI ====================

def main():
    parser = argparse.ArgumentParser(
        description="学术文献深度综述 Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例:\n  python literature_review_agent.py "
               "\"contrastive learning for vision-language models\" "
               "--max-papers 30 --depth 2 --output review.md\n",
    )
    parser.add_argument("topic", help="综述主题（中英文均可）")
    parser.add_argument("--max-papers", type=int, default=25, help="目标纳入论文数（默认 25）")
    parser.add_argument("--depth", type=int, default=1,
                        help="搜索深度（1=仅初次检索, 2=滚雪球扩展一层, 默认 1）")
    parser.add_argument("--output", default="review.md", help="输出 Markdown 路径")
    parser.add_argument("--model", default=DEFAULT_CONFIG["model"],
                        help=f"分析阶段模型（默认 {DEFAULT_CONFIG['model']}）")
    parser.add_argument("--synthesis-model", default=DEFAULT_CONFIG["synthesis_model"],
                        help=f"撰写阶段模型（默认 {DEFAULT_CONFIG['synthesis_model']}）")
    parser.add_argument("--cache-dir", default=DEFAULT_CONFIG["cache_dir"], help="缓存目录")
    args = parser.parse_args()

    agent = LiteratureReviewAgent(args.topic, {
        "model": args.model,
        "synthesis_model": args.synthesis_model,
        "cache_dir": args.cache_dir,
    })
    agent.run(max_papers=args.max_papers, depth=args.depth, output=args.output)


if __name__ == "__main__":
    main()
