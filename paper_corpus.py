"""Build an in-memory, page-aware BM25 index from local PDF files."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from unicodedata import normalize

from paper_agent import Evidence, mentions
from paper_visuals import PageVisionError, VISION_KIND, VISION_TIMEOUT, read_page_image


_TOKENS = re.compile(r"[a-z][a-z0-9]*|\d+(?:\.\d+)?|[\u3400-\u9fff]+")
_REFERENCES = re.compile(r"^[^\S\n]*(?:references|bibliography|参\s*考\s*文\s*献)[^\S\n]*$", re.I | re.M)
_STOP_WORDS = frozenset(
    "a an and are as at be by did do does for from had has have how in into is it "
    "of on or that the their this to use used was were what when where which who "
    "why will with would you".split()
)
_CHUNK_SIZE = 850
_CHUNK_OVERLAP = 150
_CHILD_SIZE = 400
_CHILD_OVERLAP = 100
_CANDIDATES_PER_ROUTE = 20
_RERANK_CANDIDATES = 20
_RRF_K = 60
_FINAL_RANK_K = 10
_FINAL_RRF_WEIGHT = 0.30
LEXICAL_TOKENIZERS = ("bigram", "word", "domain")
_DOMAIN_WORDS = """
滚动轴承 轮对轴承 船用轴承 故障诊断 故障预测 故障特征 健康评估 健康指标 寿命预测
剩余使用寿命 振动信号 采样频率 转速工况 永磁同步电机 匝间短路 反电动势 逆变器
迁移学习 迁移任务 领域适配 跨域迁移 小样本学习 类别不均衡 知识蒸馏 特征融合 对比学习
卷积神经网络 图神经网络 注意力机制 多变量时序 预测步长 预测视界 消融实验
均方误差 平均绝对误差 均方根误差 转炉煤气 电力负荷
""".split()


@dataclass(frozen=True)
class SearchHit:
    evidence: Evidence
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rrf_rank: int | None = None
    rerank_rank: int | None = None
    rerank_score: float | None = None
    cross_encoder_rank: int | None = None
    matched_child: Evidence | None = None


def tokenize(text: str, split_chinese: Callable[[str], list[str]] | None = None) -> list[str]:
    """Normalize Latin words and numbers and tokenize contiguous Chinese text."""
    tokens = []
    for term in _TOKENS.findall(normalize("NFKC", text).casefold()):
        if "\u3400" <= term[0] <= "\u9fff" and len(term) > 1:
            if split_chinese is None:
                tokens.extend(term[i:i + 2] for i in range(len(term) - 1))
            else:
                tokens.extend(split_chinese(term))
        elif term not in _STOP_WORDS:
            tokens.append(term)
    return tokens


def make_tokenizer(mode: str) -> Callable[[str], list[str]]:
    if mode == "bigram":
        return tokenize
    if mode not in LEXICAL_TOKENIZERS:
        raise ValueError(f"未知的 BM25 分词模式：{mode}")
    try:
        from jieba import Tokenizer
    except ImportError as exc:
        raise ValueError("词级分词需要安装 Jieba，请运行 pip install jieba==0.42.1。") from exc
    segmenter = Tokenizer()
    segmenter.initialize()
    if mode == "domain":
        for term in _DOMAIN_WORDS:
            segmenter.add_word(term)
    return lambda text: tokenize(text, segmenter.lcut)


def split_page(text: str):
    # Join English words broken by a hyphen at the end of a PDF line.
    text = re.sub(r"(?<=[A-Za-z])[-\u00ad][ \t]*\n(?=[a-z])", "", text)
    text = re.sub(r"\s+", " ", text.replace("\x00", " ")).strip()
    yield from split_window(text, _CHUNK_SIZE, _CHUNK_OVERLAP)


def split_window(text: str, size: int, overlap: int):
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", end - 60, end)
            if boundary != -1:
                end = boundary
        yield text[start:end].strip()
        if end == len(text):
            break
        start = end - overlap
        boundary = text.find(" ", start, start + 30)
        if boundary != -1:
            start = boundary + 1


TEXT_SOURCE_CREATOR = "Paper Workbench Text Import"


def file_stamp(path: Path) -> tuple[int, int, int, int, int]:
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@dataclass(frozen=True)
class EvidenceBasis:
    directory: Path
    chunks: tuple[Evidence, ...]
    papers: dict[str, Evidence]
    page_counts: dict[str, int]
    stamps: dict[str, tuple[int, int, int, int, int]]

    def checked_source_path(self, paper_id: str) -> Path | None:
        try:
            path = self.directory / self.papers[paper_id].source_file
            if (not path.is_symlink() and path.resolve().parent == self.directory
                    and file_stamp(path) == self.stamps[paper_id]):
                return path
        except (OSError, KeyError):
            pass
        return None


class PdfCorpus:
    def __init__(self, directory: Path, *, dense_model: Path | None = None, rerank_model: Path | None = None,
                 extra_pdf: Path | None = None, exclude_pdf: Path | None = None, allow_empty: bool = False,
                 tokenizer: str = "bigram", parent_child: bool = False, qdrant=None, vision_model: str | None = None,
                 previous: PdfCorpus | None = None):
        if not directory.is_dir():
            raise ValueError(f"PDF 语料目录不存在：{directory}")
        directory = directory.resolve()
        paths = sorted(
            path for path in directory.iterdir()
            if path != exclude_pdf and path.suffix.lower() == ".pdf" and not path.is_symlink() and path.is_file()
        )
        if extra_pdf is not None:
            paths.append(extra_pdf)
            paths.sort(key=lambda path: path.name)
        if not paths and not allow_empty:
            raise ValueError(f"PDF 语料目录里没有 PDF：{directory}")

        try:
            import pymupdf
            from rank_bm25 import BM25Okapi, BM25Plus
        except ImportError as exc:
            raise ValueError("请先用当前 Python 安装 PyMuPDF 和 rank-bm25。") from exc

        self.paper_count = len(paths)
        self.tokenizer_mode = tokenizer
        self.parent_child = parent_child
        self.vision_model = vision_model
        self._tokenize = make_tokenizer(tokenizer)
        self._directory = directory
        self._source_paths: dict[str, Path] = {}
        self._source_stamps: dict[str, tuple[int, int, int, int, int]] = {}
        self._visual_pages: dict[tuple[str, int], tuple[Evidence, ...]] = {}
        self.visual_evidence: dict[str, Evidence] = {}
        self._aliases: dict[str, tuple[str, ...]] = {}
        self.page_counts: dict[str, int] = {}
        self.chunk_counts: dict[str, int] = {}
        chunks = []
        tokenized = []
        if previous is not None and (previous._directory != directory or previous.tokenizer_mode != tokenizer):
            previous = None
        previous_chunks: dict[str, list[Evidence]] = {}
        if previous is not None:
            for item in previous.chunks:
                previous_chunks.setdefault(item.paper_id, []).append(item)
        for path in paths:
            paper_id = f"pdf-{sha256(path.name.encode('utf-8')).hexdigest()[:12]}"
            self._source_paths[paper_id] = path
            count_before = len(chunks)
            try:
                stamp = file_stamp(path)
                self._source_stamps[paper_id] = stamp
                if previous is not None and previous._source_stamps.get(paper_id) == stamp:
                    cached = previous_chunks[paper_id]
                    chunks.extend(cached)
                    tokenized.extend(self._tokenize(item.text) for item in cached)
                    self.page_counts[paper_id] = previous.page_counts[paper_id]
                    self.chunk_counts[paper_id] = len(cached)
                    self._aliases[paper_id] = previous._aliases[paper_id]
                    continue
                with pymupdf.open(path) as document:
                    if document.needs_pass:
                        raise ValueError("PDF 需要密码")
                    self.page_counts[paper_id] = document.page_count
                    metadata = document.metadata or {}
                    title = (metadata.get("title") or "").strip() or path.stem
                    aliases = [path.stem.casefold(), title.casefold()]
                    numbered = re.fullmatch(r"(?:研究型)?论文\s*(\d+)", path.stem)
                    if numbered:
                        aliases.extend((f"论文{numbered[1]}", f"论文 {numbered[1]}"))
                    if "轴承" in path.stem and "综述" in path.stem:
                        aliases.append("轴承综述")
                    self._aliases[paper_id] = tuple(dict.fromkeys(aliases))
                    pasted_text = metadata.get("creator") == TEXT_SOURCE_CREATOR
                    for page in document:
                        page_number = page.number + 1
                        page_text = page.get_text()
                        references = None if pasted_text else _REFERENCES.search(page_text)
                        if references:
                            page_text = page_text[:references.start()]
                        for index, text in enumerate(split_page(page_text), 1):
                            terms = self._tokenize(text)
                            if terms:
                                chunks.append(Evidence(
                                    f"{paper_id}-p{page_number}-c{index}", paper_id,
                                    title, page_number, text, source_file=path.name,
                                ))
                                tokenized.append(terms)
                        if references:
                            break
            except (RuntimeError, ValueError, OSError) as exc:
                raise ValueError(f"无法读取 {path.name}：{exc}") from exc
            if len(chunks) == count_before:
                raise ValueError(f"{path.name} 没有可索引文本。扫描件需要先做 OCR。")
            self.chunk_counts[paper_id] = len(chunks) - count_before

        self.chunks = tuple(chunks)
        self.papers: dict[str, Evidence] = {}
        for item in self.chunks:
            self.papers.setdefault(item.paper_id, item)
        self._indexed_chunks = self._indexed_parents = self.chunks
        if self.parent_child:
            indexed_chunks = []
            indexed_parents = []
            tokenized = []
            for parent in self.chunks:
                for index, text in enumerate(split_window(parent.text, _CHILD_SIZE, _CHILD_OVERLAP), 1):
                    terms = self._tokenize(text)
                    if terms:
                        indexed_chunks.append(replace(parent, chunk_id=f"{parent.chunk_id}-s{index}", text=text))
                        indexed_parents.append(parent)
                        tokenized.append(terms)
            self._indexed_chunks = tuple(indexed_chunks)
            self._indexed_parents = tuple(indexed_parents)
        self.indexed_chunk_count = len(self._indexed_chunks)
        self._chunk_terms = tuple(frozenset(terms) for terms in tokenized)
        self._index = None
        if len(tokenized) >= 3:
            self._index = BM25Okapi(tokenized)
        elif tokenized:
            # Okapi can assign a nonpositive IDF to every term in a new, small library.
            self._index = BM25Plus(tokenized, delta=0)
        self._dense = None
        self._remote = None
        if qdrant is not None:
            from paper_qdrant import QdrantIndex

            self._remote = QdrantIndex(qdrant, dense_model, self._indexed_chunks)
            self._dense = self._remote
        elif dense_model is not None and self._indexed_chunks:
            from paper_vectors import DenseIndex

            previous_dense = previous._dense if previous is not None else None
            self._dense = DenseIndex(dense_model, tuple(item.text for item in self._indexed_chunks),
                                     dense_model.parents[1] / ".paper-cache",
                                     previous=previous_dense if isinstance(previous_dense, DenseIndex) else None)
        self._reranker = None
        if rerank_model is not None and self._dense is not None:
            from paper_vectors import CrossEncoder

            self._reranker = CrossEncoder(rerank_model)

    def prepare_vectors(self) -> None:
        if self._remote is not None:
            self._remote.prepare()

    def record_published_pdf(self, paper_id: str, target: Path) -> None:
        self._source_paths[paper_id] = target
        # Windows may update creation/change timestamps when the staged PDF is moved.
        self._source_stamps[paper_id] = file_stamp(target)

    @property
    def vector_status(self) -> str:
        if self._remote is not None:
            return self._remote.status
        return "local" if self._dense is not None else "disabled"

    @property
    def retrieval_mode(self) -> str:
        mode = "BM25"
        if self._dense is not None and (self._remote is None or self._remote.status == "ready"):
            mode += " + 多语言 E5 / Qdrant + RRF" if self._remote else " + 多语言 E5 / FAISS + RRF"
            if self._reranker is not None:
                mode += " + Cross-Encoder"
        elif self._remote is not None:
            mode += "（Qdrant 降级）"
        return mode + " · 父子检索" if self.parent_child else mode

    def _source_path(self, paper_id: str) -> Path | None:
        original = self._source_paths[paper_id]
        path = self._directory / original.name
        if not path.exists() and not path.is_symlink():
            path = original
        if path.is_symlink() or not path.resolve().is_relative_to(self._directory):
            return None
        return path

    def checked_source_path(self, paper_id: str) -> Path | None:
        try:
            path = self._source_path(paper_id)
            if path is not None and file_stamp(path) == self._source_stamps[paper_id]:
                return path
        except (OSError, KeyError):
            pass
        return None

    def scope_is_current(self, paper_ids: tuple[str, ...]) -> bool:
        return all(self.checked_source_path(paper_id) is not None for paper_id in paper_ids)

    def evidence_basis(self, chunk_ids: set[str]) -> EvidenceBasis:
        chunks = tuple(item for item in self.chunks if item.chunk_id in chunk_ids)
        chunks += tuple(self.visual_evidence[key] for key in chunk_ids if key in self.visual_evidence)
        paper_ids = {item.paper_id for item in chunks}
        return EvidenceBasis(self._directory, chunks, {key: self.papers[key] for key in paper_ids},
                             {key: self.page_counts[key] for key in paper_ids},
                             {key: self._source_stamps[key] for key in paper_ids})

    def read_page_vision(self, paper_id: str, page: int, question: str, *,
                         timeout: float = VISION_TIMEOUT) -> tuple[Evidence, ...]:
        if not self.vision_model or paper_id not in self.papers or not 1 <= page <= self.page_counts[paper_id]:
            return ()
        import pymupdf

        try:
            path = self._source_path(paper_id)
            if path is None:
                raise PageVisionError("The original PDF is unavailable.")
            with pymupdf.open(path) as document:
                original = document[page - 1]
                zoom = min(4, 1800 / max(original.rect.width, original.rect.height))
                image = original.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False).tobytes("png")
        except (OSError, RuntimeError, ValueError, IndexError) as exc:
            raise PageVisionError("Could not render the original PDF page.") from exc
        paper = self.papers[paper_id]
        texts = read_page_image(self.vision_model, image, question, timeout=timeout)
        return tuple(replace(paper, chunk_id=f"{paper_id}-p{page}-v{sha256(text.encode('utf-8')).hexdigest()[:16]}",
                             page=page, text=text, terms=(), kind=VISION_KIND) for text in dict.fromkeys(texts))

    def read_visuals(self, paper_id: str, page: int) -> tuple[Evidence, ...]:
        if paper_id not in self.papers or not 1 <= page <= self.page_counts[paper_id]:
            return ()
        key = (paper_id, page)
        if key in self._visual_pages:
            return self._visual_pages[key]
        import pymupdf

        from paper_visuals import page_visuals

        paper = self.papers[paper_id]
        path = self._source_path(paper_id)
        if path is None:
            return ()
        try:
            with pymupdf.open(path) as document:
                regions = page_visuals(document[page - 1])
        except (OSError, RuntimeError, ValueError, TypeError, IndexError):
            regions = []
        offset = sum(item.paper_id == paper_id and item.page == page for item in self.chunks)
        # Text chunks may skip unindexable segments, so allocate after the largest existing suffix.
        if offset:
            offset = max(int(item.chunk_id.rsplit("-c", 1)[1]) for item in self.chunks
                         if item.paper_id == paper_id and item.page == page)
        items = tuple(Evidence(f"{paper_id}-p{page}-c{index}", paper_id, paper.title, page, text,
                               source_file=paper.source_file, kind=kind)
                      for index, (kind, text) in enumerate(regions, offset + 1))
        self._visual_pages[key] = items
        self.visual_evidence.update((item.chunk_id, item) for item in items)
        return items

    def search_papers(self, question: str) -> tuple[str, ...]:
        query = question.casefold()
        return tuple(
            paper_id for paper_id, aliases in self._aliases.items()
            if any(mentions(query, alias) for alias in aliases)
        )

    def _lexical_ranking(self, terms: set[str], allowed: set[int] | None) -> list[int]:
        scores = self._index.get_scores(sorted(terms))
        min_matches = min(2, len(terms))
        matches = [
            (score, index) for index, (score, chunk_terms) in enumerate(zip(scores, self._chunk_terms))
            if score > 0 and (allowed is None or index in allowed)
            and len(terms & chunk_terms) >= min_matches
        ]
        matches.sort(key=lambda match: match[0], reverse=True)
        return [index for _, index in matches[:_CANDIDATES_PER_ROUTE]]

    def rank_chunks(self, question: str, paper_ids: tuple[str, ...],
                    english_query: str = "", *, rerank: bool = True,
                    pages: tuple[int, ...] = (), dense_only: bool = False) -> tuple[SearchHit, ...]:
        if self._index is None:
            return ()
        query_terms = {query: terms for query in dict.fromkeys((question.strip(), english_query.strip()))
                       if (terms := self._tokenize(query))}
        queries = tuple(query_terms)
        if not queries:
            return ()
        allowed = {index for index, item in enumerate(self._indexed_chunks)
                   if (not paper_ids or item.paper_id in paper_ids) and (not pages or item.page in pages)
                   } if paper_ids or pages else None
        lexical: dict[int, int] = {}
        dense: dict[int, int] = {}
        for query, terms in query_terms.items():
            if not dense_only:
                for rank, index in enumerate(self._lexical_ranking(set(terms), allowed), 1):
                    lexical[index] = min(rank, lexical.get(index, rank))
            if self._dense is not None:
                for rank, index in enumerate(self._dense.ranked(query, allowed, _CANDIDATES_PER_ROUTE), 1):
                    dense[index] = min(rank, dense.get(index, rank))
        scores: dict[int, float] = {}
        for ranking in (lexical, dense):
            for index, rank in ranking.items():
                scores[index] = scores.get(index, 0) + 1 / (_RRF_K + rank)
        reranker = (self._reranker if rerank and not dense_only
                    and (self._remote is None or self._remote.status == "ready") else None)
        limit = _RERANK_CANDIDATES if reranker is not None or self.parent_child else 5
        candidates = sorted(scores, key=scores.__getitem__, reverse=True)[:limit]
        order = range(len(candidates))
        cross_encoder_ranks = {}
        relevance = []
        if reranker is not None and candidates:
            relevance = reranker.score(queries, [self._indexed_chunks[index].text for index in candidates])
            cross_encoder_order = sorted(order, key=relevance.__getitem__, reverse=True)
            cross_encoder_ranks = {position: rank for rank, position in enumerate(cross_encoder_order, 1)}
            # Fuse ranks so raw scores from different models stay on separate scales.
            final_scores = {
                position: _FINAL_RRF_WEIGHT / (_FINAL_RANK_K + position + 1)
                + (1 - _FINAL_RRF_WEIGHT) / (_FINAL_RANK_K + cross_encoder_ranks[position])
                for position in order
            }
            order = sorted(order, key=final_scores.__getitem__, reverse=True)

        hits = []
        seen_parents = set()
        for position in order:
            index = candidates[position]
            parent = self._indexed_parents[index]
            if parent.chunk_id in seen_parents:
                continue
            seen_parents.add(parent.chunk_id)
            hits.append(SearchHit(
                evidence=parent,
                bm25_rank=lexical.get(index),
                dense_rank=dense.get(index),
                rrf_rank=position + 1,
                rerank_rank=len(hits) + 1 if relevance else None,
                rerank_score=relevance[position] if relevance else None,
                cross_encoder_rank=cross_encoder_ranks.get(position),
                matched_child=self._indexed_chunks[index] if self.parent_child else None,
            ))
            if len(hits) == 5:
                break
        return tuple(hits)

    def retrieve_chunks(self, question: str, paper_ids: tuple[str, ...]) -> tuple[Evidence, ...]:
        return tuple(hit.evidence for hit in self.rank_chunks(question, paper_ids))
