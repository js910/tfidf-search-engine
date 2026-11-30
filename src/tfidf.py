"""NumPy만으로 구현한 TF-IDF 벡터라이저.

수식 (n = 전체 문서 수, df(t) = 단어 t가 등장한 문서 수, tf(t, d) = 문서 d 안의 t 빈도)
- TF          : tf(t, d)                         (sublinear_tf=True 이면 1 + ln tf)
- IDF (smooth): ln((1 + n) / (1 + df(t))) + 1
- IDF (기본)  : ln(n / df(t)) + 1
- TF-IDF      : tf(t, d) * idf(t), 이후 문서마다 L2 정규화

sklearn TfidfVectorizer와 같은 정의를 따르므로 같은 설정이면 같은 행렬이 나온다.
"""
from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence

import numpy as np

TokenDocs = Sequence[Sequence[str]]


class NumpyTfidf:
    def __init__(
        self,
        min_df: int = 1,
        max_df: float = 1.0,
        smooth_idf: bool = True,
        sublinear_tf: bool = False,
        norm: str | None = "l2",
    ):
        self.min_df = min_df
        self.max_df = max_df
        self.smooth_idf = smooth_idf
        self.sublinear_tf = sublinear_tf
        self.norm = norm
        self.vocabulary_: dict[str, int] = {}
        self.idf_: np.ndarray | None = None

    # ---------- 단계별 계산 ----------
    def _build_vocabulary(self, docs: TokenDocs) -> None:
        """문서 빈도(df)로 min_df / max_df 필터링 후 알파벳 순으로 번호를 붙인다."""
        df = Counter()
        for tokens in docs:
            df.update(set(tokens))
        n_docs = len(docs)
        max_count = self.max_df * n_docs if isinstance(self.max_df, float) else self.max_df
        kept = sorted(t for t, c in df.items() if self.min_df <= c <= max_count)
        self.vocabulary_ = {t: i for i, t in enumerate(kept)}

    def term_frequency(self, docs: TokenDocs) -> np.ndarray:
        """TF 행렬 (문서 수 × 단어 수). 각 칸은 문서 안에서 단어가 나온 횟수."""
        rows, cols = [], []
        for i, tokens in enumerate(docs):
            for tok in tokens:
                j = self.vocabulary_.get(tok)
                if j is not None:
                    rows.append(i)
                    cols.append(j)
        tf = np.zeros((len(docs), len(self.vocabulary_)), dtype=np.float64)
        np.add.at(tf, (np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64)), 1.0)
        if self.sublinear_tf:
            nz = tf > 0
            tf[nz] = 1.0 + np.log(tf[nz])
        return tf

    def inverse_document_frequency(self, tf: np.ndarray) -> np.ndarray:
        """IDF 벡터. 많은 문서에 나오는 단어일수록 값이 작아진다."""
        n_docs = tf.shape[0]
        df = (tf > 0).sum(axis=0).astype(np.float64)
        if self.smooth_idf:
            # 모든 단어가 한 번씩 더 나온 가상의 문서 1개를 추가한 것과 같다 → 0 나눗셈 방지
            return np.log((1.0 + n_docs) / (1.0 + df)) + 1.0
        return np.log(n_docs / df) + 1.0

    def _normalize(self, x: np.ndarray) -> np.ndarray:
        if self.norm is None:
            return x
        if self.norm == "l2":
            lengths = np.sqrt((x * x).sum(axis=1, keepdims=True))
        elif self.norm == "l1":
            lengths = np.abs(x).sum(axis=1, keepdims=True)
        else:
            raise ValueError(f"지원하지 않는 norm: {self.norm}")
        lengths[lengths == 0] = 1.0  # 단어가 하나도 없는 문서는 0 벡터 그대로 둔다
        return x / lengths

    # ---------- sklearn과 같은 인터페이스 ----------
    def fit(self, docs: TokenDocs) -> "NumpyTfidf":
        self._build_vocabulary(docs)
        self.idf_ = self.inverse_document_frequency(self.term_frequency(docs))
        return self

    def transform(self, docs: TokenDocs) -> np.ndarray:
        if self.idf_ is None:
            raise RuntimeError("fit()을 먼저 호출해야 한다.")
        return self._normalize(self.term_frequency(docs) * self.idf_)

    def fit_transform(self, docs: TokenDocs) -> np.ndarray:
        self._build_vocabulary(docs)
        tf = self.term_frequency(docs)
        self.idf_ = self.inverse_document_frequency(tf)
        return self._normalize(tf * self.idf_)

    def get_feature_names(self) -> np.ndarray:
        names = np.empty(len(self.vocabulary_), dtype=object)
        for t, i in self.vocabulary_.items():
            names[i] = t
        return names

    def sklearn_params(self) -> dict:
        """검증할 때 sklearn TfidfVectorizer에 그대로 넘길 설정."""
        return dict(
            min_df=self.min_df,
            max_df=self.max_df,
            smooth_idf=self.smooth_idf,
            sublinear_tf=self.sublinear_tf,
            norm=self.norm,
        )


def identity(tokens: Iterable[str]):
    """sklearn에 이미 토큰화된 입력을 넘길 때 쓰는 함수 (pickle 가능하도록 모듈 함수로 둔다)."""
    return tokens
