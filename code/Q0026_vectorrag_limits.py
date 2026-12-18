"""
Q0026 · VectorRAG가 맞지 않는 질문은 무엇이고 대신 어떻게 하나? (집계는 Text-to-SQL, 약어와 고유명사는 키워드 검색과 하이브리드)

책 5장 7단계. 같은 현대자동차 자료(csv, md, pdf)에 '벡터 검색으로는 풀기 어려운 질문'을 던지고,
그 질문에 맞는 다른 방법과 나란히 비교한다.

  사례 1  집계, 정렬, 조건 ("상위 3개", "합계", "5만 대 넘는")
          벡터 RAG : 질문과 비슷한 조각 4개만 본다. 13줄을 다 봐야 하는 질문은 풀 수 없다.
          대신     : Text-to-SQL. LLM이 SQL을 쓰고, 데이터베이스가 모든 줄을 계산한다.
  사례 2  약어, 고유명사 ("HMGMA")
          벡터 RAG : 처음 보는 약어는 뜻을 몰라 벡터가 엉뚱한 곳을 가리킨다.
          대신     : 키워드 검색(BM25)으로 글자가 같은 조각을 찾고, 벡터 순위와 섞는다(하이브리드).

    [1] 읽기, 저장  data/hyundai/의 모든 파일을 조각으로 만들어 FAISS 인덱스에 넣는다 (Q0025 함수)
    [2] 사례 1      벡터 RAG 답과 Text-to-SQL 답을 비교한다
    [3] 사례 2      벡터, 키워드, 하이브리드 순위와 답을 비교한다

실행: .venv/bin/python code/Q0026_vectorrag_limits.py
"""

import csv
import math
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from config.settings import get_groq_llm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from Q0021_hyundai_basic_rag import HYUNDAI_DIR, TOP_K
from Q0025_hyundai_multi_file_rag import PROMPT, build_or_load_index, format_docs, label

# 정답은 CSV를 직접 계산해 확인했다
AGG_QUESTIONS = [
    "2025년 국내 판매량 상위 3개 차종은 무엇인가요?",      # 아반떼 79,335 / 그랜저 71,775 / 팰리세이드 60,909
    "국내 판매량이 5만 대를 넘은 차종은 모두 몇 개인가요?",  # 7개 (그랜저, 쏘나타, 아반떼, 팰리세이드, 싼타페, 투싼, 포터)
    "RV 차종의 2025년 국내 판매량 합계는 얼마인가요?",      # 223,706대
]
# (질문, 정답 조각에 든 글자). 두 번째는 대조군이다. 벡터도 잘 찾는 질문에서 다른 방법이 해가 되지 않는지 본다.
KEYWORD_QUESTIONS = [
    ("HMGMA는 어디에 있나요?", "조지아"),                    # pdf p.3: 미국 조지아주
    ("IIHS TSP+ 등급을 받은 차종은 무엇인가요?", "아이오닉 9"),  # pdf p.9 (대조군)
]


# --- [2] 사례 1: Text-to-SQL ------------------------------------------------------
def load_sales_db(path: Path) -> sqlite3.Connection:
    """CSV를 메모리 안의 SQLite 표 하나로 옮긴다. 이번에는 줄을 문장으로 바꾸지 않고 표 그대로 둔다."""
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE sales (model TEXT, category TEXT, units INTEGER)")
    with path.open(encoding="utf-8", newline="") as f:
        rows = [(r["model"], r["category"], int(r["units"])) for r in csv.DictReader(f)]
    db.executemany("INSERT INTO sales VALUES (?, ?, ?)", rows)
    return db


# LLM에게 표 구조와 실제 값의 예를 알려 준다. category 값을 모르면 'SUV' 같은 없는 값을 쓴다.
SQL_PROMPT = ChatPromptTemplate.from_template(
    "SQLite 표 하나가 있습니다.\n"
    "CREATE TABLE sales (model TEXT, category TEXT, units INTEGER)\n"
    "  model: 차종 이름, category: {categories} 중 하나, units: 2025년 국내 판매 대수\n\n"
    "질문에 답하는 SELECT 문 하나만 출력하세요. 설명과 ```는 쓰지 마세요.\n"
    "질문: {question}"
)
SQL_ANSWER_PROMPT = ChatPromptTemplate.from_template(
    "질문: {question}\n실행한 SQL: {sql}\n결과 행: {rows}\n\n결과 행만 근거로 한국어로 간결하게 답하세요."
)


def text_to_sql(db, llm, question: str):
    categories = ", ".join(r[0] for r in db.execute("SELECT DISTINCT category FROM sales"))
    sql = (SQL_PROMPT | llm | StrOutputParser()).invoke({"question": question, "categories": categories})
    sql = sql.strip().strip("`").removeprefix("sql").strip()
    # LLM이 쓴 SQL을 그대로 실행하므로 읽기만 허용한다. 실서비스라면 읽기 전용 계정으로 연결한다.
    if not sql.lower().startswith("select"):
        raise ValueError(f"SELECT 문이 아니라 실행하지 않는다: {sql}")
    rows = db.execute(sql).fetchall()
    answer = (SQL_ANSWER_PROMPT | llm | StrOutputParser()).invoke(
        {"question": question, "sql": sql, "rows": rows})
    return sql, rows, answer


# --- [3] 사례 2: 키워드 검색(BM25)과 하이브리드 -----------------------------------------
def tokenize(text: str) -> list[str]:
    # 한글, 영문, 숫자 덩어리로 나눈다. "HMGMA는"이 "HMGMA" + "는"으로 갈라져야 글자가 맞는다.
    return re.findall(r"[가-힣]+|[A-Za-z]+\+?|\d[\d,]*", text)


class BM25:
    """키워드 검색의 표준 점수. 질문 낱말이 조각에 많이 나올수록, 그 낱말이 드물수록 점수가 높다."""

    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.toks = [tokenize(d.page_content) for d in docs]
        self.avg_len = sum(map(len, self.toks)) / len(self.toks)
        self.df = Counter(w for t in self.toks for w in set(t))   # 낱말이 나온 조각 수

    def score(self, query: str, i: int) -> float:
        tf, n, s = Counter(self.toks[i]), len(self.docs), 0.0
        for w in tokenize(query):
            if w in tf:
                idf = math.log(1 + (n - self.df[w] + 0.5) / (self.df[w] + 0.5))   # 드문 낱말일수록 크다
                norm = 1 - self.b + self.b * len(self.toks[i]) / self.avg_len      # 긴 조각은 조금 깎는다
                s += idf * tf[w] * (self.k1 + 1) / (tf[w] + self.k1 * norm)
        return s

    def ranking(self, query: str) -> list[int]:
        return sorted(range(len(self.docs)), key=lambda i: -self.score(query, i))


def rrf(*rankings, k=60) -> list[int]:
    """순위 섞기(Reciprocal Rank Fusion). 점수 단위가 달라도 '몇 위였나'만 보고 합친다."""
    total = Counter()
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            total[i] += 1 / (k + rank)
    return [i for i, _ in total.most_common()]


def main():
    llm = get_groq_llm()
    rag = PROMPT | llm | StrOutputParser()

    print("Q0026 · VectorRAG가 맞지 않는 질문\n")
    store = build_or_load_index(with_audit=False, rebuild=False)
    docs = list(store.docstore._dict.values())
    print(f"    FAISS 벡터 {store.index.ntotal}개")

    print(f"\n{'#' * 62}\n[2] 사례 1: 집계, 정렬, 조건 → 벡터 RAG와 Text-to-SQL")
    db = load_sales_db(HYUNDAI_DIR / "domestic_sales_2025.csv")
    for question in AGG_QUESTIONS:
        print(f"\n{'=' * 62}\n질문: {question}")
        hits = store.similarity_search(question, k=TOP_K)
        csv_hits = [d.page_content.split("현대자동차 ")[1].split("의")[0] for d in hits
                    if d.metadata["type"] == "csv"]
        print(f"  벡터 검색: 조각 {TOP_K}개 중 판매량 줄 {len(csv_hits)}개 {csv_hits} (전체 13줄)")
        print(f"  벡터 RAG 답: {rag.invoke({'context': format_docs(hits), 'question': question})}")
        sql, rows, answer = text_to_sql(db, llm, question)
        print(f"  LLM이 쓴 SQL: {sql}")
        print(f"  실행 결과: {rows}")
        print(f"  Text-to-SQL 답: {answer}")

    print(f"\n{'#' * 62}\n[3] 사례 2: 약어, 고유명사 → 벡터, 키워드(BM25), 하이브리드(RRF)")
    bm25 = BM25(docs)
    position = {d.id: i for i, d in enumerate(docs)}
    for question, key in KEYWORD_QUESTIONS:
        print(f"\n{'=' * 62}\n질문: {question}  (정답 조각에 '{key}'가 들어 있다)")
        vector_rank = [position[d.id] for d in store.similarity_search(question, k=len(docs))]
        keyword_rank = bm25.ranking(question)
        hybrid_rank = rrf(vector_rank, keyword_rank)
        for name, ranking in [("벡터", vector_rank), ("키워드", keyword_rank), ("하이브리드", hybrid_rank)]:
            first = next(r for r, i in enumerate(ranking, 1) if key in docs[i].page_content)
            top = [docs[i] for i in ranking[:TOP_K]]
            print(f"  {name:6s}: 정답 조각 {first:3d}위, 상위 {TOP_K}개 = {', '.join(label(d) for d in top)}")
            print(f"           답: {rag.invoke({'context': format_docs(top), 'question': question})}")


if __name__ == "__main__":
    main()
