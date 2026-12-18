"""
Q0025 · 여러 파일에서 데이터를 가져와 한 번에 검색하려면? (파일 종류별 로더, DirectoryLoader, 출처 메타데이터, 필터)

책 5장 5단계. data/hyundai/ 폴더의 파일을 종류와 상관없이 모두 읽어 인덱스 하나로 묶는다.
    domestic_sales_2025.csv            차종별 국내 판매량   (Q0021)
    company.md, results_2025.md        회사 개요, 2025년 실적 (Q0021)
    2026_sustainability_summary_kr.pdf 지속가능성 보고서 요약본 (Q0023)
    2025_consolidated_audit_report_en.pdf  감사보고서 (기본은 뺀다, --with-audit로 넣는다)

    [1] 읽기    확장자마다 맞는 로더를 고른다 (LOADERS 표)
    [1-2] 표시  조각마다 source(파일 이름), type(파일 종류)을 metadata에 단다
    [2] 저장    모든 조각을 FAISS 인덱스 하나에 넣는다
    [3] 검색    전체에서 찾거나, --only pdf처럼 metadata로 걸러서 찾는다
    [4] 생성    근거마다 [파일 p.쪽]을 붙여 LLM에게 묻는다

실행: .venv/bin/python code/Q0025_hyundai_multi_file_rag.py
      .venv/bin/python code/Q0025_hyundai_multi_file_rag.py --only md      # md 조각에서만 찾기
      .venv/bin/python code/Q0025_hyundai_multi_file_rag.py --with-audit  # 큰 영문 PDF까지 넣기
      .venv/bin/python code/Q0025_hyundai_multi_file_rag.py "질문"
"""

import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import DATA_DIR, get_groq_llm, get_local_embeddings

sys.path.insert(0, str(Path(__file__).resolve().parent))
from Q0021_hyundai_basic_rag import EMBED_MODEL, HYUNDAI_DIR, TOP_K, load_csv, load_markdown

AUDIT_PDF = "2025_consolidated_audit_report_en.pdf"

# 정답이 어느 파일에 있는지 적어 두었다. 마지막 두 개는 파일 두 개를 함께 봐야 한다.
QUESTIONS = [
    "그랜저의 2025년 국내 판매량은 몇 대인가요?",                  # csv: 71,775대
    "현대자동차는 언제 창립했나요?",                                # company.md: 1967년 12월 29일
    "현대자동차의 2025년 영업이익은 얼마인가요?",                   # results_2025.md: 11조 4,679억 원
    "현대자동차의 탄소중립 목표 연도는 언제인가요?",                # pdf p.3: 2045년
    "현대자동차의 창업자와 현재 대표이사는 누구인가요?",            # company.md 정주영 + pdf p.3 호세 무뇨스
    "2025년 전체 판매량과 순수 전기차 판매량은 각각 몇 대인가요?",  # results_2025.md 413만 8,389대 + pdf p.3 27만 6천 대
]

PROMPT = ChatPromptTemplate.from_template(
    "당신은 현대자동차 자료를 안내하는 담당자입니다.\n"
    "아래 [근거]는 여러 파일에서 가져온 조각입니다. 근거에 있는 내용만 사용해 한국어로 간결하게 답하세요.\n"
    "문장마다 참고한 근거의 출처를 [파일 이름] 또는 [파일 이름 p.쪽] 형식으로 적으세요.\n"
    "질문의 일부만 답할 수 있으면 답할 수 있는 부분만 답하고, 나머지는 '자료에서 찾을 수 없습니다'라고 적으세요.\n\n"
    "[근거]\n{context}\n\n"
    "[질문] {question}\n"
    "[답변]"
)


# --- [1] 읽기: 확장자마다 로더를 하나씩 둔다 ------------------------------------------
def load_pdfs(folder: Path, with_audit: bool) -> list[Document]:
    # DirectoryLoader는 폴더에서 glob에 맞는 파일을 찾아, 파일마다 loader_cls로 읽는다.
    # PDF는 쪽마다 Document가 하나씩 나오고, 각자 metadata["source"]에 파일 경로가 들어간다.
    loader = DirectoryLoader(
        str(folder), glob="*.pdf", loader_cls=PyPDFLoader,
        exclude=[] if with_audit else [AUDIT_PDF],
    )
    pages = loader.load()
    # PDF 쪽은 길어서 잘라야 한다. 한국어 128토큰 안에 들도록 Q0023과 같은 200자로 자른다.
    return RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=25).split_documents(pages)


# 파일 종류마다 '어떻게 읽고 어떻게 자를지'가 다르다. 자르는 방법도 로더 안에 함께 둔다.
#   csv: 한 줄 = 조각 하나,  md: '## 소제목' = 조각 하나,  pdf: 쪽을 200자로 자름
LOADERS = {
    ".csv": load_csv,
    ".md": load_markdown,
}


def load_all(folder: Path, with_audit: bool) -> list[Document]:
    chunks = []
    for path in sorted(folder.iterdir()):
        if path.suffix in LOADERS:
            chunks += LOADERS[path.suffix](path)
    chunks += load_pdfs(folder, with_audit)

    # [1-2] 표시: 출처를 모두 같은 모양으로 맞춘다.
    # 로더마다 source가 파일 이름이기도 하고 전체 경로이기도 해서, 파일 이름으로 통일한다.
    for c in chunks:
        name = Path(c.metadata["source"]).name
        c.metadata["source"] = name
        c.metadata["type"] = Path(name).suffix.lstrip(".")
    return chunks


def build_or_load_index(with_audit: bool, rebuild: bool):
    index_dir = DATA_DIR / "index" / ("q0025_all_with_audit" if with_audit else "q0025_all")
    embeddings = get_local_embeddings(EMBED_MODEL)
    if index_dir.exists() and not rebuild:
        print(f"[1] 읽기: 저장해 둔 인덱스를 쓴다 ({index_dir.name}/)")
        return FAISS.load_local(str(index_dir), embeddings, allow_dangerous_deserialization=True)

    print(f"[1] 읽기: {HYUNDAI_DIR.relative_to(DATA_DIR.parent)}/ 의 파일을 모두 읽는다")
    chunks = load_all(HYUNDAI_DIR, with_audit)
    for name, n in sorted(Counter(c.metadata["source"] for c in chunks).items()):
        print(f"    {n:4d}조각  {name}")
    store = FAISS.from_documents(chunks, embeddings)
    store.save_local(str(index_dir))
    return store


# --- [4] 생성 ---------------------------------------------------------------
def label(doc: Document) -> str:
    page = doc.metadata.get("page")   # PDF에만 쪽 번호가 있다
    return f"{doc.metadata['source']} p.{page + 1}" if page is not None else doc.metadata["source"]


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(f"({i}) [{label(d)}]\n{d.page_content}" for i, d in enumerate(docs, 1))


def main():
    args = sys.argv[1:]
    with_audit, rebuild = "--with-audit" in args, "--rebuild" in args
    only = args[args.index("--only") + 1] if "--only" in args else None
    flags = {"--with-audit", "--rebuild", "--only", only}
    questions = [a for a in args if a not in flags] or QUESTIONS

    store = build_or_load_index(with_audit, rebuild)
    kinds = Counter(d.metadata["type"] for d in store.docstore._dict.values())
    print(f"[2] 저장: FAISS 벡터 {store.index.ntotal}개 ({', '.join(f'{k} {v}' for k, v in sorted(kinds.items()))})")

    # metadata 필터. FAISS는 먼저 fetch_k개를 찾은 뒤 거기서 조건에 맞는 것만 남긴다.
    # 그래서 fetch_k를 넉넉히 줘야 걸러낸 뒤에도 k개가 남는다.
    search_kwargs = {"k": TOP_K}
    if only:
        search_kwargs |= {"filter": {"type": only}, "fetch_k": store.index.ntotal}
        print(f"    필터: type == '{only}' 인 조각에서만 찾는다")

    chain = PROMPT | get_groq_llm() | StrOutputParser() if os.getenv("GROQ_API_KEY") else None
    for question in questions:
        print(f"\n{'=' * 62}\n질문: {question}")
        hits = store.similarity_search_with_score(question, **search_kwargs)
        print(f"[3] 검색: 가까운 조각 {len(hits)}개")
        for chunk, score in hits:
            head = " ".join(chunk.page_content.split())[:40]
            print(f"    {score:5.2f}  [{label(chunk):<40}] {head}")

        inputs = {"context": format_docs([chunk for chunk, _ in hits]), "question": question}
        if chain:
            print(f"[4] 답변: {chain.invoke(inputs)}")
        else:
            print("[4] GROQ_API_KEY가 없어 프롬프트만 보여준다\n" + PROMPT.invoke(inputs).to_string())


if __name__ == "__main__":
    main()
