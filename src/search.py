"""코사인 유사도 기반 문서 검색기."""
from __future__ import annotations

import re
from typing import Sequence

import numpy as np

from .preprocess import preprocess
from .tfidf import NumpyTfidf

SNIPPET_LEN = 60


def cosine_similarity(query_vec: np.ndarray, doc_matrix: np.ndarray) -> np.ndarray:
    """cos(q, d) = (q · d) / (||q|| × ||d||) 를 모든 문서에 대해 한 번에 계산한다.

    query_vec : (V,)   doc_matrix : (N, V)   →  반환 (N,)
    """
    dots = doc_matrix @ query_vec
    norms = np.linalg.norm(doc_matrix, axis=1) * np.linalg.norm(query_vec)
    scores = np.zeros_like(dots)
    nz = norms > 0
    scores[nz] = dots[nz] / norms[nz]
    return scores


def make_snippet(text: str, length: int = SNIPPET_LEN) -> str:
    flat = re.sub(r"\s+", " ", text).strip()
    return flat if len(flat) <= length else flat[:length].rstrip() + "..."


class SearchEngine:
    def __init__(
        self,
        texts: list[str],
        tokens: list[list[str]],
        ids: Sequence[int] | None = None,
        tokenizer: str = "okt",
        **tfidf_params,
    ):
        self.texts = texts
        self.ids = np.arange(len(texts)) if ids is None else np.asarray(ids)
        self.tokenizer = tokenizer
        self.vectorizer = NumpyTfidf(**tfidf_params)
        self.doc_matrix = self.vectorizer.fit_transform(tokens)

    def vectorize_query(self, query: str) -> np.ndarray:
        """쿼리도 문서와 같은 전처리·같은 IDF로 벡터화한다. 사전에 없는 단어는 무시된다."""
        return self.vectorizer.transform([preprocess(query, self.tokenizer)])[0]

    def _rank(self, query: str, topk: int) -> tuple[np.ndarray, np.ndarray]:
        scores = cosine_similarity(self.vectorize_query(query), self.doc_matrix)
        return scores, np.argsort(-scores, kind="stable")[:topk]

    def search(self, query: str, topk: int = 5) -> list[tuple[float, int, str]]:
        """반환: [(점수, 문서 ID, 텍스트 스니펫), ...] 점수 내림차순. 문서 ID는 NSMC 원본 id."""
        scores, top = self._rank(query, topk)
        return [(float(scores[i]), int(self.ids[i]), make_snippet(self.texts[i])) for i in top]

    def search_rows(self, query: str, topk: int = 5) -> list[tuple[float, int]]:
        """(점수, 내부 행 번호) — 라벨 등 다른 정보를 함께 볼 때 쓴다."""
        scores, top = self._rank(query, topk)
        return [(float(scores[i]), int(i)) for i in top]

    def explain(self, query: str, row: int) -> str:
        """쿼리와 문서 하나(내부 행 번호)의 코사인 유사도 계산 과정을 문자열로 보여준다."""
        q = self.vectorize_query(query)
        d = self.doc_matrix[row]
        names = self.vectorizer.get_feature_names()
        q_terms = np.nonzero(q)[0]
        d_terms = np.nonzero(d)[0]
        shared = np.intersect1d(q_terms, d_terms)

        dot = float(q @ d)
        qn, dn = float(np.linalg.norm(q)), float(np.linalg.norm(d))
        lines = [
            f"Query: \"{query}\"  →  토큰 {preprocess(query, self.tokenizer)}",
            "Query 벡터 (0이 아닌 칸): " + ", ".join(f"{names[j]}={q[j]:.3f}" for j in q_terms),
            f"문서 {self.ids[row]}: \"{make_snippet(self.texts[row])}\"",
            "문서 벡터 (0이 아닌 칸):  " + ", ".join(f"{names[j]}={d[j]:.3f}" for j in d_terms),
            f"겹치는 단어: {[names[j] for j in shared]}",
            "",
            "코사인 유사도 = (Query · 문서) / (||Query|| × ||문서||)",
            "  Query · 문서 = " + " + ".join(f"{q[j]:.3f}×{d[j]:.3f}" for j in shared) + f" = {dot:.4f}",
            f"            = {dot:.4f} / ({qn:.4f} × {dn:.4f}) = {dot / (qn * dn) if qn * dn else 0.0:.4f}",
        ]
        return "\n".join(lines)
