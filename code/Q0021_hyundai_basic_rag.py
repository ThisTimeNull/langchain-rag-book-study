"""
Q0021 · 현대자동차 데이터로 기본 VectorRAG를 만들려면? (CSV, 마크다운, FAISS, 무료 LLM)

책 5장 1단계. 문서 로더 라이브러리 없이 파이썬 기본 기능만으로 데이터를 읽는다.

    [1] 읽기    CSV는 csv 모듈, 마크다운은 read_text()로 읽어 Document로 만든다
    [2] 저장    조각을 로컬 임베딩으로 벡터로 바꿔 FAISS에 넣는다
    [3] 검색    질문과 가까운 조각 k개를 찾는다
    [4] 생성    찾은 근거를 붙여 무료 LLM(Groq)에게 묻는다

실행: .venv/bin/python code/Q0021_hyundai_basic_rag.py
      .venv/bin/python code/Q0021_hyundai_basic_rag.py "그랜저는 몇 대 팔렸나요?"
(GROQ_API_KEY가 없으면 LLM을 부르는 대신 LLM에 들어갈 프롬프트를 보여준다)
"""

import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from config.settings import DATA_DIR, get_groq_llm, get_local_embeddings

HYUNDAI_DIR = DATA_DIR / "hyundai"
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
TOP_K = 4

DEFAULT_QUESTIONS = [
    "현대자동차의 2025년 매출액은 얼마인가요?",   # 마크다운에서 찾는 질문
    "2025년 국내에서 그랜저는 몇 대 팔렸나요?",   # CSV에서 찾는 질문
    "현대자동차는 언제 창립했나요?",
    "현대자동차의 2030년 매출 목표는 얼마인가요?",  # 데이터에 없는 질문
]

PROMPT = ChatPromptTemplate.from_template(
    "당신은 현대자동차 정보를 안내하는 담당자입니다.\n"
    "아래 [근거]에 있는 내용만 사용해 한국어로 간결하게 답하세요.\n"
    "근거에 답이 없으면 지어내지 말고 '자료에서 찾을 수 없습니다'라고 답하세요.\n\n"
    "[근거]\n{context}\n\n"
    "[질문] {question}\n"
    "[답변]"
)


# --- [1] 읽기 ---------------------------------------------------------------
def load_csv(path: Path) -> list[Document]:
    """CSV 한 줄을 문장 하나로 바꾼다. 임베딩 모델은 숫자 나열보다 문장을 잘 이해한다."""
    with path.open(encoding="utf-8", newline="") as f:
        return [
            Document(
                page_content=(
                    f"2025년 현대자동차 {row['model']}({row['category']})의 "
                    f"국내 판매량은 {int(row['units']):,}대이다."
                ),
                metadata={"source": path.name},
            )
            for row in csv.DictReader(f)
        ]


def load_markdown(path: Path) -> list[Document]:
    """마크다운을 '## 소제목' 단위로 자른다. 조각마다 문서 제목을 붙여 문맥을 지킨다."""
    head, *sections = path.read_text(encoding="utf-8").split("\n## ")
    title = head.splitlines()[0].removeprefix("# ").strip()
    return [
        Document(page_content=f"{title} > {section.strip()}", metadata={"source": path.name})
        for section in sections
    ]


def load_documents() -> list[Document]:
    docs = []
    for path in sorted(HYUNDAI_DIR.glob("*.csv")):
        docs += load_csv(path)
    for path in sorted(HYUNDAI_DIR.glob("*.md")):
        docs += load_markdown(path)
    return docs


# --- [4] 생성 ---------------------------------------------------------------
def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(
        f"({i}) [{d.metadata['source']}]\n{d.page_content}" for i, d in enumerate(docs, 1)
    )


def main():
    questions = sys.argv[1:] or DEFAULT_QUESTIONS

    docs = load_documents()
    print(f"[1] 읽기: 조각 {len(docs)}개")

    # 조각이 적어 인덱스를 매번 새로 만든다. 데이터를 고치면 바로 결과에 반영된다.
    store = FAISS.from_documents(docs, get_local_embeddings(EMBED_MODEL))
    print(f"[2] 저장: FAISS 벡터 {store.index.ntotal}개, {store.index.d}차원")

    has_key = bool(os.getenv("GROQ_API_KEY"))
    chain = PROMPT | get_groq_llm() | StrOutputParser() if has_key else None

    for question in questions:
        print(f"\n{'=' * 62}\n질문: {question}")

        # score는 거리(L2)라서 작을수록 가깝다
        hits = store.similarity_search_with_score(question, k=TOP_K)
        print(f"[3] 검색: 가까운 조각 {len(hits)}개")
        for doc, score in hits:
            print(f"    {score:6.2f}  [{doc.metadata['source']}] "
                  f"{doc.page_content[:50].replace(chr(10), ' ')}")

        inputs = {"context": format_docs([doc for doc, _ in hits]), "question": question}
        if chain:
            print(f"[4] 답변: {chain.invoke(inputs)}")
        else:
            print("[4] GROQ_API_KEY가 없어 LLM에 들어갈 프롬프트를 보여준다\n")
            print(PROMPT.invoke(inputs).to_string())


if __name__ == "__main__":
    main()
