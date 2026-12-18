"""
Q0022 · 웹 문서로 RAG를 만들면 무엇이 달라지나? (WebBaseLoader, 본문만 골라내기, 텍스트 분할)

책 5장 2단계. Q0021과 같은 현대자동차 주제를, 손으로 정리한 파일 대신 웹 페이지에서 바로 가져온다.
Q0021에서 바뀐 곳은 [1] 읽기와 [1-2] 자르기, 그리고 인덱스 저장뿐이다. 검색과 생성은 그대로다.

    [1]   읽기    WebBaseLoader가 URL을 받아 HTML을 가져오고 글자만 남긴다
                  SoupStrainer로 메뉴, 광고, AI 요약을 빼고 본문만 남긴다
    [1-2] 자르기  웹 페이지는 길고 소제목 규칙이 제각각이라 글자 수 기준으로 자른다
    [2]   저장    FAISS 인덱스를 파일로 저장해 두고, 다음 실행부터는 다시 받지 않는다
    [3]   검색    (Q0021과 같음)
    [4]   생성    (Q0021과 같음)

실행: .venv/bin/python code/Q0022_hyundai_web_rag.py
      .venv/bin/python code/Q0022_hyundai_web_rag.py "아이오닉 6 배터리 용량은?"
      .venv/bin/python code/Q0022_hyundai_web_rag.py --refresh   # 웹에서 다시 받기
"""

import os
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# WebBaseLoader는 USER_AGENT가 없으면 경고를 낸다. import 전에 정해 둔다.
os.environ.setdefault("USER_AGENT", "langchain-rag-book-study/0.1")

import bs4
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import DATA_DIR, get_groq_llm, get_local_embeddings

# 검색, 생성 부품은 Q0021 것을 그대로 가져다 쓴다. 바뀐 부분만 이 파일에 둔다.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from Q0021_hyundai_basic_rag import DEFAULT_QUESTIONS, EMBED_MODEL, PROMPT, TOP_K, format_docs

URLS = [
    "https://www.hyundaimotorgroup.com/ko/news/hyundai-motor-company-2025-earnings-announcement",
    "https://www.hyundaimotorgroup.com/ko/news/hyundai-motor-company-sales-4138180-units-2025",
    "https://ko.wikipedia.org/wiki/현대자동차",
]

# 사이트마다 본문을 감싸는 태그가 다르다. 개발자 도구로 직접 찾아 적는다.
#   component-content : 현대차그룹 뉴스룸 보도자료 본문 (페이지 위쪽 'AI 요약' 상자는 뺀다)
#   mw-parser-output  : 위키백과 본문
# 함정: 위키백과 태그는 class="mw-content-ltr mw-parser-output"처럼 값이 두 개다.
# parse_only로 거를 때는 이 값을 한 문자열로 통째로 비교해서, 리스트로 주면 0자가 나온다.
# 그래서 문자열 안에 들어 있는지 보는 정규식으로 건다.
CONTENT_ONLY = bs4.SoupStrainer(class_=re.compile(r"component-content|mw-parser-output"))

CHUNK_SIZE, CHUNK_OVERLAP = 500, 50
INDEX_DIR = DATA_DIR / "index" / f"q0022_web_c{CHUNK_SIZE}_o{CHUNK_OVERLAP}"


# --- [1] 읽기 ---------------------------------------------------------------
def load_web():
    loader = WebBaseLoader(
        web_paths=URLS,
        bs_kwargs={"parse_only": CONTENT_ONLY},
        bs_get_text_kwargs={"separator": "\n", "strip": True},  # 태그 사이를 줄바꿈으로
        requests_per_second=1,   # 남의 서버이니 천천히 부른다
        raise_for_status=True,   # 404 같은 오류 페이지를 본문으로 착각하지 않게
        show_progress=False,
    )
    docs = loader.load()
    for d in docs:
        # parse_only가 <title>까지 버려서 metadata의 title은 비어 있다. 주소로 구분한다.
        print(f"    {len(d.page_content):>7,}자  {d.metadata['source'][:70]}")
    return docs


# --- [1-2] 자르기 -----------------------------------------------------------
def split(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n■", "\n\n", "\n", " ", ""],  # 보도자료의 ■ 소제목을 먼저 경계로 쓴다
    )
    return splitter.split_documents(docs)


# --- [2] 저장 ---------------------------------------------------------------
def build_or_load_index(refresh: bool):
    embeddings = get_local_embeddings(EMBED_MODEL)

    if refresh and INDEX_DIR.exists():
        shutil.rmtree(INDEX_DIR)

    if INDEX_DIR.exists():
        print(f"[1] 읽기: 저장해 둔 인덱스를 쓴다 ({INDEX_DIR.name}/, 웹 접속 없음)")
        return FAISS.load_local(str(INDEX_DIR), embeddings, allow_dangerous_deserialization=True)

    print(f"[1] 읽기: 웹 페이지 {len(URLS)}개를 받는다")
    chunks = split(load_web())
    print(f"[1-2] 자르기: 조각 {len(chunks)}개 ({CHUNK_SIZE}자, {CHUNK_OVERLAP}자 겹침)")
    store = FAISS.from_documents(chunks, embeddings)
    store.save_local(str(INDEX_DIR))
    return store


def main():
    args = sys.argv[1:]
    refresh = "--refresh" in args
    questions = [a for a in args if a != "--refresh"] or DEFAULT_QUESTIONS

    store = build_or_load_index(refresh)
    print(f"[2] 저장: FAISS 벡터 {store.index.ntotal}개, {store.index.d}차원")

    chain = PROMPT | get_groq_llm() | StrOutputParser() if os.getenv("GROQ_API_KEY") else None

    for question in questions:
        print(f"\n{'=' * 62}\n질문: {question}")
        hits = store.similarity_search_with_score(question, k=TOP_K)
        print(f"[3] 검색: 가까운 조각 {len(hits)}개")
        for doc, score in hits:
            src = doc.metadata["source"].split("/")[-1][:28]
            print(f"    {score:6.2f}  [{src}] {doc.page_content[:45].replace(chr(10), ' ')}")

        inputs = {"context": format_docs([doc for doc, _ in hits]), "question": question}
        if chain:
            print(f"[4] 답변: {chain.invoke(inputs)}")
        else:
            print("[4] GROQ_API_KEY가 없어 LLM에 들어갈 프롬프트를 보여준다\n")
            print(PROMPT.invoke(inputs).to_string())


if __name__ == "__main__":
    main()
