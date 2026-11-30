"""검증·검색·분류 실험을 한 번에 실행하고 결과를 results/, images/에 저장한다.

    python scripts/run_experiments.py
"""
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib import font_manager
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from src import preprocess as pp
from src.config import RANDOM_STATE, TEST_SIZE, TFIDF_PARAMS
from src.data import load_corpus
from src.search import SearchEngine, cosine_similarity
from src.tfidf import NumpyTfidf, identity

RESULTS = ROOT / "results"
IMAGES = ROOT / "images"
TOLERANCE = 1e-6
QUERIES = [
    "배우 연기 최고",
    "스토리 지루하다 시간 아깝다",
    "가족 함께 보기 좋다",
    "ost 음악 감동",
    "cg 액션 화려하다",
]
DOMAIN_STOPWORDS = ["영화", "보다", "작품"]
KEPT_NEGATIONS = ["안", "못", "없다"]

for _font in ("Malgun Gothic", "AppleGothic", "NanumGothic"):
    if any(f.name == _font for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = _font
        break
plt.rcParams["axes.unicode_minus"] = False


class Log:
    """화면 출력과 파일 저장을 동시에 한다."""

    def __init__(self, path: Path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, *lines: str) -> None:
        for line in lines or ("",):
            print(line)
            self.f.write(line + "\n")

    def close(self) -> None:
        self.f.close()


def split(corpus):
    idx = np.arange(len(corpus.texts))
    return train_test_split(idx, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=corpus.labels)


def fit_classifier(corpus, tr, te):
    """IDF는 학습 데이터로만 계산한다 (테스트 문서 정보가 특성에 새지 않도록)."""
    vec = NumpyTfidf(**TFIDF_PARAMS)
    x_tr = vec.fit_transform([corpus.tokens[i] for i in tr])
    x_te = vec.transform([corpus.tokens[i] for i in te])
    model = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
    model.fit(x_tr, corpus.labels[tr])
    return vec, model, x_tr, x_te


def pos_ratio(word, token_sets, labels):
    hits = np.array([word in s for s in token_sets])
    n = hits.sum()
    return n, (labels[hits].mean() if n else float("nan"))


# ---------------------------------------------------------------- 01
def section_preprocess(corpus, log: Log) -> None:
    log("=== 데이터 & 전처리 ===", "출처: github.com/e9t/nsmc ratings.txt (CC0)")
    for step, n in corpus.stats.items():
        log(f"  {step:<24} {n:>7,}")
    counts = np.bincount(corpus.labels)
    log(f"최종: 부정 {counts[0]:,} / 긍정 {counts[1]:,}")
    chars = np.array([len(t) for t in corpus.texts])
    toks = np.array([len(t) for t in corpus.tokens])
    log(f"리뷰 길이(글자): 평균 {chars.mean():.1f}, 중앙값 {np.median(chars):.0f}, 최대 {chars.max()}")
    log(f"리뷰당 토큰 수(Okt): 평균 {toks.mean():.1f}, 중앙값 {np.median(toks):.0f}", "")

    log("[전처리 단계별 예시]")
    for text in corpus.texts[:3] + ["CG는 별로인데 OST가 좋네요ㅋㅋㅋㅋ", "재밌었는데 결말이 좀..ㅜㅜ 10점 만점에 6점"]:
        cleaned = pp.clean_text(text)
        log(f"원문     : {text}",
            f"정제     : {cleaned}",
            f"Okt 품사 : {pp._okt().pos(cleaned, norm=True, stem=True)}",
            f"최종 토큰: {pp.preprocess(text)}",
            f"공백 토큰: {pp.preprocess(text, 'whitespace')}", "")

    # 불용어 근거: 불용어 제거 전 토큰으로 긍정 비율을 본다 (50%에 가까우면 감성 신호가 없다)
    sample = np.random.default_rng(RANDOM_STATE).choice(len(corpus.texts), 3000, replace=False)
    sets = [set(pp.tokenize_okt(pp.clean_text(corpus.texts[i]))) for i in sample]
    labels = corpus.labels[sample]
    log("[불용어 근거] 불용어 제거 전 토큰 기준, 무작위 3,000개 리뷰", "  단어     등장 리뷰  긍정 비율")
    for group, words in [("도메인 불용어(제거)", DOMAIN_STOPWORDS), ("부정어(유지)", KEPT_NEGATIONS)]:
        log(f"  - {group}")
        for w in words:
            n, r = pos_ratio(w, sets, labels)
            log(f"    {w:<6} {n:>6}     {r:.2f}")
    log()


# ---------------------------------------------------------------- 02
def section_verify(corpus, log: Log) -> None:
    mine = NumpyTfidf(**TFIDF_PARAMS)
    x_mine = mine.fit_transform(corpus.tokens)

    # 같은 토큰을 넣기 위해 sklearn의 자체 전처리·토큰화는 끄고 identity를 넘긴다.
    sk = TfidfVectorizer(
        tokenizer=identity, preprocessor=identity, lowercase=False, token_pattern=None,
        **TFIDF_PARAMS,
    )
    x_sk = sk.fit_transform(corpus.tokens).toarray()

    same_vocab = list(mine.get_feature_names()) == list(sk.get_feature_names_out())
    idf_err = np.abs(mine.idf_ - sk.idf_).max()
    diff = np.abs(x_mine - x_sk)
    passed = same_vocab and diff.max() < TOLERANCE

    params = ", ".join(f"{k}={v!r}" for k, v in TFIDF_PARAMS.items())
    log(
        "=== TF-IDF 구현 검증 결과 ===",
        f"TF-IDF 행렬 shape: {x_mine.shape}",
        "[검증] 직접 구현(NumPy) vs Scikit-learn TfidfVectorizer",
        f"  - sklearn 설정: {params}",
        "  - sklearn 입력: 직접 구현과 같은 Okt 토큰 리스트 (tokenizer/preprocessor=identity, lowercase=False)",
        f"  - 단어 사전 일치: {same_vocab} ({len(mine.vocabulary_)}개)",
        f"  - IDF 최대 오차: {idf_err:.2e}",
        f"  - 행렬 최대 오차: {diff.max():.2e}",
        f"  - 행렬 평균 오차: {diff.mean():.2e}",
        f"  - 결과: {'PASS' if passed else 'FAIL'} (허용 오차 {TOLERANCE:g} 이내)",
        "",
    )


# ---------------------------------------------------------------- 03
def section_search(corpus, log: Log) -> None:
    engine = SearchEngine(corpus.texts, corpus.tokens, ids=corpus.ids, **TFIDF_PARAMS)
    log("=== 코사인 유사도 계산 예시 ===")
    q = QUERIES[0]
    log(engine.explain(q, engine.search_rows(q, topk=1)[0][1]), "")

    log("=== 검색 결과 ===")
    for q in QUERIES:
        log(f"Query: \"{q}\"  →  토큰 {pp.preprocess(q)}")
        rows = engine.search_rows(q, topk=5)
        for rank, ((score, doc_id, snippet), (_, row)) in enumerate(zip(engine.format_rows(rows), rows), 1):
            log(f"  {rank}. [{score:.3f}] id={doc_id} ({corpus.target_names[corpus.labels[row]]}) \"{snippet}\"")
        log()


# ---------------------------------------------------------------- 04
def section_classify(corpus, log: Log) -> None:
    tr, te = split(corpus)
    vec, model, x_tr, x_te = fit_classifier(corpus, tr, te)
    y_te = corpus.labels[te]
    pred = model.predict(x_te)
    names = corpus.target_names

    log(
        "=== 분류 성능 평가 ===",
        "모델: Logistic Regression (C=1.0, max_iter=2000)",
        f"데이터: Train {len(tr)} / Test {len(te)} (stratified, random_state={RANDOM_STATE})",
        f"특성: NumPy TF-IDF {x_tr.shape[1]}차원 (Okt 토큰, 학습 데이터로만 fit)",
        "",
        f"정확도: {accuracy_score(y_te, pred):.3f}",
        f"F1-Score (macro): {f1_score(y_te, pred, average='macro'):.3f}",
        "",
        classification_report(y_te, pred, target_names=names, digits=3),
    )

    cm = confusion_matrix(y_te, pred)
    fig, ax = plt.subplots(figsize=(5, 4.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=names, yticklabels=names, ax=ax,
                annot_kws={"size": 14})
    ax.set_xlabel("예측")
    ax.set_ylabel("실제")
    ax.set_title("혼동 행렬 (Logistic Regression, TF-IDF)")
    fig.tight_layout()
    fig.savefig(IMAGES / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    log("혼동 행렬 저장: images/confusion_matrix.png", "")

    # 감성 사전: 학습된 가중치 상위 단어
    feat = vec.get_feature_names()
    coef = model.coef_[0]  # 양수 = 긍정 쪽, 음수 = 부정 쪽
    order = np.argsort(coef)
    log("[모델이 학습한 감성 단어]",
        "  긍정 상위: " + ", ".join(f"{feat[j]}({coef[j]:+.2f})" for j in order[::-1][:15]),
        "  부정 상위: " + ", ".join(f"{feat[j]}({coef[j]:+.2f})" for j in order[:15]), "")

    # 오분류 분석: 확신도 높게 틀린 순서
    proba = model.predict_proba(x_te)
    wrong = np.nonzero(pred != y_te)[0]
    wrong = wrong[np.argsort(-proba[wrong, pred[wrong]])]
    toks = np.array([len(corpus.tokens[i]) for i in te])
    log(f"=== 오분류 케이스 분석 (전체 {len(wrong)}건 중 확신도 상위 12건) ===",
        f"토큰 수 중앙값: 틀린 리뷰 {np.median(toks[wrong]):.0f}개 / 맞힌 리뷰 {np.median(toks[pred == y_te]):.0f}개",
        f"사전에 없는 단어만 있는 리뷰(0 벡터): 틀린 리뷰 중 {(np.abs(x_te[wrong]).sum(axis=1) == 0).sum()}건", "")
    for k, i in enumerate(wrong[:12], 1):
        row = te[i]
        contrib = x_te[i] * coef
        present = np.nonzero(x_te[i])[0]
        present = present[np.argsort(-np.abs(contrib[present]))][:6]
        log(
            f"[케이스 {k}] id={corpus.ids[row]}  예측: {names[pred[i]]} ({proba[i, pred[i]]:.2f}) / 실제: {names[y_te[i]]}",
            f"  리뷰: \"{corpus.texts[row]}\"",
            f"  토큰: {corpus.tokens[row]}",
            "  기여 단어(+긍정/-부정): " + ", ".join(f"{feat[j]}({contrib[j]:+.2f})" for j in present),
            "",
        )


# ---------------------------------------------------------------- 05
def section_tokenizer(log: Log) -> None:
    log("=== 토큰화 방식 비교: Okt 형태소 vs 공백(어절) ===",
        f"같은 리뷰·같은 분할·같은 TF-IDF 설정 (min_df={TFIDF_PARAMS['min_df']}, max_df={TFIDF_PARAMS['max_df']})", "")
    rows = []
    for name in ("okt", "whitespace"):
        c = load_corpus(name)
        tr, te = split(c)
        vec, model, _, x_te = fit_classifier(c, tr, te)
        pred = model.predict(x_te)
        train_types = {t for i in tr for t in c.tokens[i]}
        test_tokens = [t for i in te for t in c.tokens[i]]
        oov = np.mean([t not in vec.vocabulary_ for t in test_tokens])
        empty = (np.abs(x_te).sum(axis=1) == 0).mean()
        rows.append((name, len(train_types), len(vec.vocabulary_), oov, empty,
                     accuracy_score(c.labels[te], pred), f1_score(c.labels[te], pred, average="macro")))
        if name == "whitespace":
            ws_counts = Counter(t for i in tr for t in c.tokens[i])

    log(f"{'방식':<11}{'고유 토큰':>9}{'사전(min_df)':>13}{'테스트 OOV':>11}{'0벡터 리뷰':>11}{'정확도':>8}{'F1':>8}")
    for name, types, vocab, oov, empty, acc, f1 in rows:
        log(f"{name:<11}{types:>9,}{vocab:>13,}{oov:>11.1%}{empty:>11.1%}{acc:>8.3f}{f1:>8.3f}")
    log()

    log("[같은 단어가 어절로 흩어지는 예] 공백 토큰화 학습 데이터의 '재밌/재미' 계열 어절 상위")
    variants = [(w, n) for w, n in ws_counts.most_common() if w.startswith(("재밌", "재미"))]
    log(f"  어절 종류 {len(variants)}개: " + ", ".join(f"{w}({n})" for w, n in variants[:15]))
    log("  → Okt는 이들을 '재밌다', '재미', '재미없다' 등 몇 개 기본형으로 모은다.", "")


# ---------------------------------------------------------------- 06
def section_bow_limits(corpus, log: Log) -> None:
    vec = NumpyTfidf(**TFIDF_PARAMS).fit(corpus.tokens)
    log("=== BoW 한계 분석 ===")

    pairs = [
        ("어순 무시", "고양이가 쥐를 잡았다", "쥐가 고양이를 잡았다"),
        ("역접·강조 위치", "연기는 좋은데 스토리가 별로다", "스토리는 별로인데 연기가 좋다"),
        ("부정 범위", "재미없다는 사람도 있지만 나는 재밌었다", "재밌다는 사람도 있지만 나는 재미없었다"),
    ]
    for title, a, b in pairs:
        ta, tb = pp.preprocess(a), pp.preprocess(b)
        va, vb = vec.transform([ta, tb])
        cos = float(cosine_similarity(vb, va[None, :])[0])
        log(f"[{title}]", f"  A: \"{a}\" → {ta}", f"  B: \"{b}\" → {tb}", f"  코사인 유사도: {cos:.3f}", "")

    sets = [set(t) for t in corpus.tokens]
    log("[다의어 / 맥락 의존] 단어가 들어간 리뷰의 긍정 비율 (0.5에 가까울수록 단어만으로 감성을 알 수 없다)")
    for word in ["ㅋㅋ", "평점", "눈물", "시간", "기대", "아깝다", "최고", "쓰레기"]:
        n, r = pos_ratio(word, sets, corpus.labels)
        log(f"  {word:<5} 리뷰 {n:>5}개  긍정 비율 {r:.2f}")
    log()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    RESULTS.mkdir(exist_ok=True)
    IMAGES.mkdir(exist_ok=True)
    for old in RESULTS.glob("*.txt"):
        old.unlink()
    corpus = load_corpus("okt")

    for name, fn in [
        ("01_preprocess.txt", lambda log: section_preprocess(corpus, log)),
        ("02_tfidf_verification.txt", lambda log: section_verify(corpus, log)),
        ("03_search.txt", lambda log: section_search(corpus, log)),
        ("04_classification.txt", lambda log: section_classify(corpus, log)),
        ("05_tokenizer_comparison.txt", section_tokenizer),
        ("06_bow_limits.txt", lambda log: section_bow_limits(corpus, log)),
    ]:
        log = Log(RESULTS / name)
        fn(log)
        log.close()


if __name__ == "__main__":
    main()
