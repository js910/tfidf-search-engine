"""코사인 유사도 기반 문서 검색기."""
from __future__ import annotations

import re
from typing import Sequence

import numpy as np

from .preprocess import preprocess
from .tfidf import NumpyTfidf

SNIPPET_LEN = 60


def cosine_similarity(
    query_vec: np.ndarray, doc_matrix: np.ndarray, doc_norms: np.ndarray | None = None
) -> np.ndarray:
    """cos(q, d) = (q · d) / (||q|| × ||d||) 를 모든 문서에 대해 한 번에 계산한다.

    query_vec : (V,)   doc_matrix : (N, V)   doc_norms : (N,) 미리 계산한 ||d|| (없으면 여기서 계산)
    →  반환 (N,)
    """
    dots = doc_matrix @ query_vec
    if doc_norms is None:
        doc_norms = np.linalg.norm(doc_matrix, axis=1)
    norms = doc_norms * np.linalg.norm(query_vec)
    scores = np.zeros_like(dots)
    nz = norms > 0
    scores[nz] = dots[nz] / norms[nz]
    return scores


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """점수 상위 k개의 위치를 내림차순으로 반환한다. 전체 정렬 없이 O(N)으로 후보를 고른다.

    np.argpartition으로 k번째 점수(경계값)를 찾고, 경계값 이상인 문서만 정렬한다.
    경계값과 동점인 문서를 모두 후보에 넣으므로 결과는 전체 stable 정렬의 상위 k개와 같다.
    """
    k = min(k, len(scores))
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    threshold = scores[np.argpartition(-scores, k - 1)[k - 1]]
    candidates = np.nonzero(scores >= threshold)[0]  # 인덱스 오름차순 → 동점은 앞 문서 우선
    order = np.argsort(-scores[candidates], kind="stable")
    return candidates[order[:k]]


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
        # 문서 벡터 길이는 문서가 바뀌지 않는 한 그대로이므로 색인할 때 한 번만 계산한다.
        # (쿼리마다 다시 계산하면 N×V 행렬 전체를 한 번 더 훑게 된다)
        self.doc_norms = np.linalg.norm(self.doc_matrix, axis=1)

    def vectorize_query(self, query: str) -> np.ndarray:
        """쿼리도 문서와 같은 전처리·같은 IDF로 벡터화한다. 사전에 없는 단어는 무시된다."""
        return self.vectorizer.transform([preprocess(query, self.tokenizer)])[0]

    def search_rows(self, query: str, topk: int = 5) -> list[tuple[float, int]]:
        """(점수, 내부 행 번호) — 라벨 등 다른 정보를 함께 볼 때 쓴다."""
        scores = cosine_similarity(self.vectorize_query(query), self.doc_matrix, self.doc_norms)
        return [(float(scores[i]), int(i)) for i in top_k(scores, topk)]

    def format_rows(self, rows: list[tuple[float, int]]) -> list[tuple[float, int, str]]:
        """(점수, 행 번호) → (점수, 문서 ID, 텍스트 스니펫)."""
        return [(score, int(self.ids[row]), make_snippet(self.texts[row])) for score, row in rows]

    def search(self, query: str, topk: int = 5) -> list[tuple[float, int, str]]:
        """반환: [(점수, 문서 ID, 텍스트 스니펫), ...] 점수 내림차순. 문서 ID는 NSMC 원본 id."""
        return self.format_rows(self.search_rows(query, topk))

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
