"""MindSpider social evidence integration for the fact-checking pipeline."""

from __future__ import annotations

import os
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from loguru import logger


_PLATFORM_ALIASES: Dict[str, str] = {
    "xiaohongshu": "xhs",
    "little_red_book": "xhs",
    "xiao_hong_shu": "xhs",
    "douyin": "dy",
    "抖音": "dy",
    "tik_tok": "dy",
    "kuaishou": "ks",
    "快手": "ks",
    "bilibili": "bili",
    "哔哩哔哩": "bili",
    "weibo": "wb",
    "微博": "wb",
    "tieba": "tieba",
    "贴吧": "tieba",
    "zhihu": "zhihu",
    "知乎": "zhihu",
    "toutiao": "toutiao",
    "头条": "toutiao",
}


@dataclass(slots=True)
class MindSpiderSearchResult:
    """Typed container for MindSpider social search results."""

    news_id: str
    title: str
    url: str
    snippet: str
    platform: str
    crawl_date: Optional[str]
    rank_position: Optional[int]
    score: float

    def as_dict(self) -> Dict[str, Any]:
        """Return a plain dictionary representation compatible with searcher expectations."""
        return {
            "title": self.title,
            "url": self.url,
            "snippet": self.snippet,
            "published_date": self.crawl_date or "Unknown",
            "source_platform": self.platform,
            "rank_position": self.rank_position,
            "score": self.score,
            "source_step": "mindspider_social",
            "metadata": {
                "mindspider_news_id": self.news_id,
                "platform": self.platform,
                "rank_position": self.rank_position,
                "evidence_type": "social_trend",
                "score": self.score,
            },
        }


class MindSpiderSearchTool:
    """Provide read-only access to MindSpider's SQLite cache for social evidence."""

    def __init__(self, db_path: Optional[str] = None):
        self._logger = logger.bind(component="mindspider_search_tool")
        self.db_path = self._resolve_db_path(db_path)

    def search(
        self,
        *,
        claim: str,
        key_elements: Optional[Dict[str, Any]] = None,
        num_results: int = 5,
        platforms: Optional[Sequence[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Search MindSpider's cached social data for content related to the claim."""
        if not self.db_path:
            self._logger.warning("MindSpider数据库未配置，跳过查询")
            return []

        terms = self._extract_terms(claim, key_elements)
        if not terms:
            self._logger.debug("未提取到有效关键词，使用主张全文作为检索")
            terms = [claim.strip()[:40]] if claim.strip() else []

        query, params = self._build_query(terms, platforms, max(num_results, 1))
        self._logger.debug(
            "执行MindSpider查询 path={} terms={} platforms={} limit={}",
            self.db_path,
            terms,
            platforms,
            num_results,
        )

        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(query, params).fetchall()
        except sqlite3.Error as exc:
            self._logger.error("MindSpider SQLite查询失败: {}", exc)
            return []

        results: List[MindSpiderSearchResult] = []
        for row in rows:
            result = self._row_to_result(row, terms)
            if result:
                results.append(result)
            if len(results) >= num_results:
                break

        if not results:
            self._logger.debug("MindSpider未找到匹配结果")

        return [item.as_dict() for item in results]

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _resolve_db_path(self, override: Optional[str]) -> Optional[str]:
        """Resolve MindSpider SQLite database path with sensible fallbacks."""
        candidates: List[Path] = []
        if override:
            candidates.append(Path(override).expanduser())

        env_path = os.getenv("MINDSPIDER_SQLITE_DB_PATH")
        if env_path:
            candidates.append(Path(env_path).expanduser())

        try:
            from MindSpider.config import settings as mindspider_settings  # type: ignore
        except Exception:  # pragma: no cover - optional dependency
            mindspider_settings = None

        if mindspider_settings is not None:
            dialect = str(getattr(mindspider_settings, "DB_DIALECT", "") or "").lower()
            if dialect and dialect not in ("sqlite",):
                self._logger.warning(
                    "MindSpider当前仅支持SQLite读取，检测到 DB_DIALECT=%s",
                    dialect,
                )
            sqlite_path = getattr(mindspider_settings, "SQLITE_DB_PATH", None)
            if sqlite_path:
                candidates.append(Path(sqlite_path).expanduser())

        # Repository fallback
        repo_root = Path(__file__).resolve().parents[2]
        candidates.append(repo_root / "MindSpider" / "schema" / "mindspider.db")

        for candidate in candidates:
            if candidate and candidate.exists():
                resolved = str(candidate)
                self._logger.debug("采用MindSpider SQLite数据库: {}", resolved)
                return resolved

        if candidates:
            self._logger.warning(
                "MindSpider SQLite数据库不存在，尝试过: {}", [str(p) for p in candidates]
            )
        return None

    def _extract_terms(
        self,
        claim: str,
        key_elements: Optional[Dict[str, Any]],
    ) -> List[str]:
        """Extract a small set of search terms from the claim metadata."""
        candidates: List[str] = []

        if key_elements:
            for key in ("subject", "value", "location", "action"):
                value = key_elements.get(key)
                if isinstance(value, str):
                    candidates.append(value)
            for key in ("entities", "topics"):
                value = key_elements.get(key)
                if isinstance(value, (list, tuple)):
                    for item in value:
                        if isinstance(item, str):
                            candidates.append(item)

        candidates.extend(self._tokenize_claim(claim))

        terms: List[str] = []
        seen = set()
        for item in candidates:
            normalized = item.strip()
            if len(normalized) < 2:
                continue
            lower = normalized.lower()
            if lower in seen:
                continue
            seen.add(lower)
            terms.append(normalized)
            if len(terms) >= 6:
                break
        return terms

    def _tokenize_claim(self, claim: str) -> List[str]:
        """Lightweight tokenizer that preserves Chinese and alphanumeric tokens."""
        tokens = re.findall(r"[A-Za-z0-9\u4e00-\u9fa5]{2,}", claim or "")
        return tokens[:6]

    def _build_query(
        self,
        terms: Sequence[str],
        platforms: Optional[Sequence[str]],
        limit: int,
    ) -> Tuple[str, List[Any]]:
        """Construct SQL query and bound parameters."""
        clauses: List[str] = []
        params: List[Any] = []

        if terms:
            term_clauses: List[str] = []
            for term in terms:
                like_value = f"%{term.lower()}%"
                term_clauses.append("(LOWER(title) LIKE ? OR LOWER(description) LIKE ?)")
                params.extend([like_value, like_value])
            clauses.append("(" + " OR ".join(term_clauses) + ")")

        platform_filter = self._normalize_platforms(platforms)
        if platform_filter:
            placeholders = ",".join(["?"] * len(platform_filter))
            clauses.append(f"LOWER(source_platform) IN ({placeholders})")
            params.extend(platform_filter)

        where_clause = " AND ".join(clauses) if clauses else "1=1"
        query = f"""
            SELECT
                news_id,
                source_platform,
                title,
                IFNULL(url, '') AS url,
                IFNULL(description, '') AS description,
                crawl_date,
                rank_position
            FROM daily_news
            WHERE {where_clause}
            ORDER BY
                CASE WHEN rank_position IS NULL THEN 1 ELSE 0 END,
                rank_position ASC,
                crawl_date DESC
            LIMIT ?
        """
        params.append(limit)
        return query, params

    def _normalize_platforms(
        self, platforms: Optional[Sequence[str]]
    ) -> List[str]:
        """Normalize platform identifiers to MindSpider's storage format."""
        if not platforms:
            return []

        normalized: List[str] = []
        seen = set()
        for platform in platforms:
            if not platform:
                continue
            lower = platform.lower()
            mapped = _PLATFORM_ALIASES.get(lower, lower)
            if mapped in _PLATFORM_ALIASES:
                mapped = _PLATFORM_ALIASES[mapped]
            if mapped in seen:
                continue
            seen.add(mapped)
            normalized.append(mapped)

        return normalized

    def _row_to_result(
        self,
        row: sqlite3.Row,
        terms: Sequence[str],
    ) -> Optional[MindSpiderSearchResult]:
        """Convert sqlite row to MindSpiderSearchResult."""
        title = str(row["title"] or "").strip()
        description = str(row["description"] or "").strip()
        if not title and not description:
            return None

        platform = (row["source_platform"] or "unknown").lower()
        snippet = description[:280] if description else ""
        score = self._score_row(title, description, terms, row["rank_position"])

        return MindSpiderSearchResult(
            news_id=str(row["news_id"]),
            title=title or "未知标题",
            url=str(row["url"] or ""),
            snippet=snippet,
            platform=platform,
            crawl_date=row["crawl_date"],
            rank_position=row["rank_position"],
            score=score,
        )

    def _score_row(
        self,
        title: str,
        description: str,
        terms: Sequence[str],
        rank_position: Optional[int],
    ) -> float:
        """Heuristic score combining keyword overlap and leaderboard rank."""
        overlap = self._count_overlap(title, description, terms)
        rank_bonus = 0.0
        if isinstance(rank_position, int):
            rank_bonus = max(0.0, 1.0 - min(rank_position, 100) / 100.0)
        score = min(1.0, 0.6 * overlap + 0.4 * rank_bonus)
        return round(score, 3)

    @staticmethod
    def _count_overlap(title: str, description: str, terms: Sequence[str]) -> float:
        """Approximate keyword coverage between 0 and 1."""
        if not terms:
            return 0.0
        haystack = f"{title} {description}".lower()
        hits = sum(1 for term in terms if term.lower() in haystack)
        return min(1.0, hits / max(len(terms), 1))


