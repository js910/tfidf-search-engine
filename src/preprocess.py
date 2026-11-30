"""한국어 텍스트 전처리: 정제 → 토큰화(형태소 / 공백) → 정규화(동의어) → 불용어 제거.

설계 근거는 README '전처리 설계 근거' 참고.
"""
from __future__ import annotations

import re
from functools import lru_cache

# 한글(완성형·자모), 영문, 숫자만 남긴다. 나머지(문장부호, 이모티콘 기호)는 공백으로.
_KEEP = re.compile(r"[^가-힣ㄱ-ㅎㅏ-ㅣa-z0-9]+")
# 영문 뒤 조사는 Okt가 동사로 잘못 분석한다 (CG는 → cg + 늘다, OST가 → ost + 가다).
# 영문 바로 뒤에 붙은 조사는 미리 지우고, 나머지 한글과는 띄운다.
_ALPHA_JOSA = re.compile(r"([a-z]+)(은|는|이|가|을|를|도|의|에|와|과|랑|이랑|로|으로|만)(?![가-힣])")
_ALPHA_HANGUL = re.compile(r"([a-z]+)([가-힣])")
# 같은 글자 3번 이상 반복은 2번으로 (ㅋㅋㅋㅋㅋ → ㅋㅋ, 와아아아 → 와아아 X → 와아)
_REPEAT = re.compile(r"(.)\1{2,}")

# Okt 품사 중 의미를 가진 것만 남긴다. 조사(Josa)·어미(Eomi)·접미사(Suffix)·문장부호는 버린다.
KEEP_POS = frozenset(
    ["Noun", "Verb", "Adjective", "Adverb", "Exclamation", "KoreanParticle", "Alpha", "Number", "VerbPrefix"]
)

# 동의어/표기 통일: 감정 표현용 자모와 흔한 줄임말만 묶는다.
SYNONYMS = {
    "ㅋ": "ㅋㅋ", "ㅋㅋㅋ": "ㅋㅋ",
    "ㅎ": "ㅎㅎ", "ㅎㅎㅎ": "ㅎㅎ",
    "ㅠ": "ㅠㅠ", "ㅜ": "ㅠㅠ", "ㅜㅜ": "ㅠㅠ", "ㅠㅜ": "ㅠㅠ", "ㅜㅠ": "ㅠㅠ",
    "ㅡ": "ㅡㅡ",
    "재밋다": "재밌다", "재미있다": "재밌다",
    "잼": "재미", "노잼": "재미없다",
    "개봉관": "개봉",
}

# 불용어: ① 형태소 분석 후에도 남는 기능어 ② 영화 리뷰 전체에 고르게 나오는 도메인 단어.
# ②는 긍정/부정 비율이 50:50에 가까운 것만 넣었다 (results/01_preprocess.txt에 근거 수치 출력).
# '안', '못', '없다'는 부정 신호라 일부러 넣지 않는다.
STOPWORDS = frozenset(
    """
    하다 되다 이다 있다 같다 것 수 거 등 들 및 이 그 저 때 중 더 또 좀 이런 그런 저런
    나 너 내 우리 제 저희 뭐 무엇 어떻다 그렇다 이렇다 그냥 정말 진짜 너무 많이 다 또한
    영화 보다 작품
    """.split()
)

TOKENIZERS = ("okt", "whitespace")


def clean_text(text: str) -> str:
    """소문자화, 영문·한글 경계 분리, 반복 문자 축약, 허용 문자 외 제거."""
    text = text.lower()
    text = _ALPHA_JOSA.sub(r"\1", text)
    text = _ALPHA_HANGUL.sub(r"\1 \2", text)
    text = _REPEAT.sub(r"\1\1", text)
    text = _KEEP.sub(" ", text)
    return text.strip()


@lru_cache(maxsize=1)
def _okt():
    from konlpy.tag import Okt  # JVM을 띄우므로 필요할 때만 불러온다

    return Okt()


def tokenize_okt(text: str) -> list[str]:
    """형태소 분석: 조사·어미를 떼고 용언은 기본형으로 (재밌었는데 → 재밌다)."""
    return [w for w, pos in _okt().pos(text, norm=True, stem=True) if pos in KEEP_POS]


def tokenize_whitespace(text: str) -> list[str]:
    """비교용 공백 토큰화: 어절 단위 (재밌었는데 / 재밌어요 가 다른 단어가 된다)."""
    return text.split()


def normalize(tokens: list[str]) -> list[str]:
    result = []
    for tok in tokens:
        tok = SYNONYMS.get(tok, tok)
        if tok in STOPWORDS:
            continue
        result.append(tok)
    return result


def preprocess(text: str, tokenizer: str = "okt") -> list[str]:
    """원문 → 최종 토큰 리스트 (TF-IDF 입력)."""
    cleaned = clean_text(text)
    if tokenizer == "okt":
        tokens = tokenize_okt(cleaned)
    elif tokenizer == "whitespace":
        tokens = tokenize_whitespace(cleaned)
    else:
        raise ValueError(f"tokenizer는 {TOKENIZERS} 중 하나: {tokenizer}")
    return normalize(tokens)
