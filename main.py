"""영화 리뷰 검색 CLI.

사용법:
    python main.py --query "배우 연기 최고" --topk 5
    python main.py --query "배우 연기 최고" --explain   # 1위 리뷰의 코사인 계산 과정도 출력
"""
import argparse
import sys

from src.config import TFIDF_PARAMS
from src.data import load_corpus
from src.search import SearchEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="TF-IDF 코사인 유사도 영화 리뷰 검색")
    parser.add_argument("--query", required=True, help="검색어")
    parser.add_argument("--topk", type=int, default=5, help="반환할 리뷰 수 (기본 5)")
    parser.add_argument("--explain", action="store_true", help="1위 리뷰의 유사도 계산 과정 출력")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    corpus = load_corpus()
    engine = SearchEngine(corpus.texts, corpus.tokens, ids=corpus.ids, **TFIDF_PARAMS)
    rows = engine.search_rows(args.query, topk=args.topk)

    print("=== 검색 결과 ===")
    print(f"Query: \"{args.query}\"  (리뷰 {len(corpus.texts)}개, 단어 {engine.doc_matrix.shape[1]}개)\n")
    if rows[0][0] == 0:
        print("사전에 있는 단어가 쿼리에 없어 유사도가 모두 0이다.")
        return
    print(f"Top {args.topk} 결과:")
    for rank, ((score, doc_id, snippet), (_, row)) in enumerate(
        zip(engine.search(args.query, topk=args.topk), rows), 1
    ):
        label = corpus.target_names[corpus.labels[row]]
        print(f"{rank}. [{score:.3f}] id={doc_id} ({label}) \"{snippet}\"")

    if args.explain:
        print("\n=== 코사인 유사도 계산 (1위 리뷰) ===")
        print(engine.explain(args.query, rows[0][1]))


if __name__ == "__main__":
    main()
