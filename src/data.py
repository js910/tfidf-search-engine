"""네이버 영화 리뷰(NSMC)를 내려받아 정리하고, 전처리 결과를 캐시한다."""
from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import preprocess as pp

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "ratings.txt"
CACHE_DIR = ROOT / "data" / "processed"
SOURCE_URL = "https://raw.githubusercontent.com/e9t/nsmc/master/ratings.txt"

N_PER_CLASS = 5000   # 긍정·부정 각 5,000개 = 10,000개
SEED = 42
TARGET_NAMES = ["부정", "긍정"]  # label 0, 1


@dataclass
class Corpus:
    ids: np.ndarray             # NSMC 원본 리뷰 id
    texts: list[str]            # 원문
    tokens: list[list[str]]     # 전처리 결과
    labels: np.ndarray          # 0 = 부정, 1 = 긍정
    target_names: list[str]
    stats: dict                 # 정리 단계별 문서 수


def download(path: Path = RAW_PATH) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"NSMC 다운로드: {SOURCE_URL}")
        urllib.request.urlretrieve(SOURCE_URL, path)
    return path


def _clean_and_sample() -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(download(), sep="\t", dtype={"id": np.int64, "document": str, "label": np.int64})
    stats = {"원본": len(df)}

    df = df.dropna(subset=["document"])
    df["document"] = df["document"].str.strip()
    df = df[df["document"] != ""]
    stats["결측·빈 리뷰 제거 후"] = len(df)

    df = df.drop_duplicates(subset="document")
    stats["중복 리뷰 제거 후"] = len(df)

    # 정제 후 한 글자도 안 남는 리뷰("...", "!!!" 등)는 내용이 없으므로 뺀다
    df = df[df["document"].map(pp.clean_text) != ""]
    stats["기호만 있는 리뷰 제거 후"] = len(df)

    df = (
        df.groupby("label", group_keys=False)
        .sample(n=N_PER_CLASS, random_state=SEED)
        .sample(frac=1, random_state=SEED)   # 긍정/부정 섞기
        .reset_index(drop=True)
    )
    stats["샘플링 (클래스별 5,000)"] = len(df)
    return df, stats


def _cache_path() -> Path:
    """전처리 코드가 바뀌면 캐시도 새로 만들도록 preprocess.py 내용으로 파일명을 정한다."""
    digest = hashlib.md5(Path(pp.__file__).read_bytes()).hexdigest()[:8]
    return CACHE_DIR / f"nsmc_{N_PER_CLASS * 2}_{digest}.pkl"


def load_corpus(tokenizer: str = "okt") -> Corpus:
    """정리·샘플링·전처리된 말뭉치. 두 토큰화 결과를 한 번에 만들어 캐시한다 (Okt 1만 건 ≈ 30초)."""
    cache = _cache_path()
    if cache.exists():
        df, stats = pd.read_pickle(cache)
    else:
        df, stats = _clean_and_sample()
        for name in pp.TOKENIZERS:
            df[name] = [pp.preprocess(t, name) for t in df["document"]]
        # 조사·불용어만 있던 리뷰("그냥 그래요" 등)는 형태소 분석 후 토큰이 0개 → 비교 공정성을 위해 둘 다에서 제거
        df = df[df["okt"].map(len) > 0].reset_index(drop=True)
        stats["형태소 분석 후 빈 리뷰 제거"] = len(df)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        pd.to_pickle((df, stats), cache)

    return Corpus(
        ids=df["id"].to_numpy(),
        texts=df["document"].tolist(),
        tokens=df[tokenizer].tolist(),
        labels=df["label"].to_numpy(),
        target_names=TARGET_NAMES,
        stats=stats,
    )
