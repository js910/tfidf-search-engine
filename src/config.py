"""실험 전체에서 공유하는 설정 (검색·분류·검증이 같은 TF-IDF 설정을 쓰도록 한 곳에 둔다)."""

TFIDF_PARAMS = dict(
    min_df=2,          # 1개 문서에만 나오는 단어(오타·일회성 표현) 제외
    max_df=0.5,        # 절반 넘는 문서에 나오는 단어 제외 (불용어 목록이 못 거른 흔한 단어)
    smooth_idf=True,
    sublinear_tf=False,
    norm="l2",
)
RANDOM_STATE = 42
TEST_SIZE = 0.2
