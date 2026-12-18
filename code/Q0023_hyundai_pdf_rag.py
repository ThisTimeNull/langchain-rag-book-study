"""
Q0023 · PDF로 RAG를 만들면 무엇이 달라지나? (PyPDFLoader, 쪽 번호, 표, 영문 문서를 한국어로 묻기)

책 5장 3단계. 현대자동차 PDF 두 개로 해 본다.
  summary (기본)  2026 지속가능성 보고서 요약본 (한국어, 13쪽, 문장 위주)
  audit           2025 연결감사보고서 (영문, 106쪽, 숫자 표 위주). 처음 시도했다가 검색이 실패했다.
Q0022(웹)에서 바뀐 곳은 [1] 읽기와 답변에 쪽 번호를 붙이는 부분뿐이다.

    [1]   읽기    PyPDFLoader가 PDF를 한 쪽에 Document 하나씩 바꾼다 (metadata에 쪽 번호)
    [1-2] 자르기  쪽마다 글자 수로 자른다 (Q0022와 같은 방식)
    [2]   저장    FAISS 인덱스를 파일로 저장한다
    [3]   검색    질문과 가까운 조각 k개를 찾는다 (감사보고서는 한국어 질문으로 영문 조각을 찾는다)
    [4]   생성    근거와 쪽 번호를 붙여 LLM에게 묻는다

실행: .venv/bin/python code/Q0023_hyundai_pdf_rag.py
      .venv/bin/python code/Q0023_hyundai_pdf_rag.py "현대차의 수소 브랜드 이름은?"
      .venv/bin/python code/Q0023_hyundai_pdf_rag.py --doc audit      # 감사보고서로
      .venv/bin/python code/Q0023_hyundai_pdf_rag.py --rebuild        # PDF를 다시 읽기
PDF 출처 (2026-12-19 내려받음)
  summary: https://www.hyundai.com/kr/ko/sustain-manage/manage-system/sustainability-report
  audit  : https://www.hyundai.com/worldwide/en/company/ir
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import DATA_DIR, get_groq_llm, get_local_embeddings

sys.path.insert(0, str(Path(__file__).resolve().parent))
from Q0021_hyundai_basic_rag import EMBED_MODEL, TOP_K

# 문서마다 조각 크기가 다르다. 기준은 '임베딩 모델이 읽는 128토큰 안에 드는가'이다.
# 한국어는 글자당 토큰이 많아서 같은 128토큰에 영어보다 적은 글자가 들어간다.
#   한국어 요약본: 400자면 조각 86%가 잘리고, 200자면 하나도 안 잘린다.
#   영문 감사보고서: 1000자면 87%가 잘렸고, 400자로 줄였다.
DOCS = {
    "summary": {
        "path": DATA_DIR / "hyundai" / "2026_sustainability_summary_kr.pdf",
        "chunk": (200, 25),
        # 정답은 PDF에서 직접 확인했다 (괄호 안은 쪽)
        "questions": [
            "현대자동차가 RE100을 달성한 지역은 어디인가요?",        # 유럽, 북미, 인도 (3, 6, 7)
            "HMGMA 태양광 전력 구매 계약 규모는 얼마인가요?",         # 147MW (3, 6, 7)
            "IIHS 최고 등급을 받은 현대차와 제네시스 차종은 몇 개인가요?",  # 16개 (4, 6)
            "현대자동차의 탄소중립 목표 연도는 언제인가요?",          # 2045년 (3, 7)
            "사업장 온실가스(Scope 1+2) 감축 목표는 무엇인가요?",     # 2024년 대비 2030년까지 약 42% (7)
            "이사회에서 여성 이사는 몇 명인가요?",                    # 12명 중 4명 (6)
            "현대자동차 대표이사는 누구인가요?",                      # 호세 무뇨스 (3)
            "현대자동차의 2030년 매출 목표는 얼마인가요?",            # 자료에 없음
        ],
    },
    "audit": {
        "path": DATA_DIR / "hyundai" / "2025_consolidated_audit_report_en.pdf",
        "chunk": (400, 50),
        # 매출액과 영업이익은 10쪽, 감사인은 3쪽, 기아 지분율은 52쪽
        "questions": [
            "현대자동차의 2025년 매출액은 얼마인가요?",
            "What were Hyundai Motor's sales in 2025?",   # 같은 질문을 영어로
            "2025년 영업이익은 얼마인가요?",
            "이 재무제표를 감사한 회계법인은 어디인가요?",
            "현대자동차가 가진 기아 지분율은 몇 %인가요?",
            "현대자동차의 2030년 매출 목표는 얼마인가요?",  # 자료에 없는 질문
        ],
    },
}

# Q0021 프롬프트에 두 가지를 더했다. 쪽 번호 인용, 그리고 단위 확인.
# 재무제표 숫자는 '백만 원' 단위라서, 단위를 놓치면 186,254,472원처럼 엉뚱하게 읽는다.
PROMPT = ChatPromptTemplate.from_template(
    "당신은 현대자동차 공시 자료를 안내하는 담당자입니다.\n"
    "아래 [근거]는 현대자동차 PDF 보고서의 일부입니다. 이 근거에 있는 내용만 사용해 한국어로 간결하게 답하세요.\n"
    "표의 숫자는 단위(예: In millions of Korean Won)를 확인해 원 단위로 풀어 쓰고, 어느 연도 열인지 확인하세요.\n"
    "답 끝에 참고한 쪽을 [p.쪽] 형식으로 적으세요.\n"
    "근거에 답이 없으면 지어내지 말고 '자료에서 찾을 수 없습니다'라고 답하세요.\n\n"
    "[근거]\n{context}\n\n"
    "[질문] {question}\n"
    "[답변]"
)


# --- [1] 읽기 ---------------------------------------------------------------
def load_pdf(path: Path):
    # PyPDFLoader는 한 쪽을 Document 하나로 만든다. metadata["page"]는 0부터 센다.
    pages = PyPDFLoader(str(path)).load()
    total = sum(len(p.page_content) for p in pages)
    print(f"    {path.name}: {len(pages)}쪽, {total:,}자")
    return pages


def count_truncated(chunks, embeddings) -> int:
    """임베딩 모델이 읽는 길이(max_seq_length)를 넘어 뒷부분이 버려지는 조각 수."""
    model = embeddings.client  # 안에 든 SentenceTransformer
    limit = model.max_seq_length
    over = sum(len(model.tokenizer(c.page_content)["input_ids"]) > limit for c in chunks)
    print(f"    {limit}토큰을 넘어 뒷부분이 잘리는 조각: {over}개 / {len(chunks)}개")
    return over


def build_or_load_index(doc: str, rebuild: bool):
    path = DOCS[doc]["path"]
    chunk_size, overlap = DOCS[doc]["chunk"]
    index_dir = DATA_DIR / "index" / f"q0023_{doc}_c{chunk_size}_o{overlap}"
    embeddings = get_local_embeddings(EMBED_MODEL)

    if index_dir.exists() and not rebuild:
        print(f"[1] 읽기: 저장해 둔 인덱스를 쓴다 ({index_dir.name}/)")
        return FAISS.load_local(str(index_dir), embeddings, allow_dangerous_deserialization=True)

    print("[1] 읽기: PDF를 쪽 단위로 읽는다")
    pages = load_pdf(path)
    # 쪽 단위로 먼저 나뉘어 있으므로, 조각은 쪽 경계를 넘지 않는다. 그래서 조각마다 쪽 번호가 정확하다.
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=overlap
    ).split_documents(pages)
    print(f"[1-2] 자르기: 조각 {len(chunks)}개 ({chunk_size}자, {overlap}자 겹침)")
    count_truncated(chunks, embeddings)
    store = FAISS.from_documents(chunks, embeddings)
    store.save_local(str(index_dir))  # 같은 폴더가 있으면 덮어쓴다
    return store


# --- [4] 생성 ---------------------------------------------------------------
def page_of(doc) -> int:
    return doc.metadata["page"] + 1  # 사람이 보는 쪽 번호는 1부터


def format_docs(docs) -> str:
    return "\n\n".join(f"({i}) [p.{page_of(d)}]\n{d.page_content}" for i, d in enumerate(docs, 1))


def main():
    args = sys.argv[1:]
    rebuild = "--rebuild" in args
    doc = "summary"
    if "--doc" in args:
        doc = args[args.index("--doc") + 1]
        args = [a for a in args if a not in ("--doc", doc)]
    questions = [a for a in args if a != "--rebuild"] or DOCS[doc]["questions"]

    store = build_or_load_index(doc, rebuild)
    print(f"[2] 저장: FAISS 벡터 {store.index.ntotal}개, {store.index.d}차원")

    chain = PROMPT | get_groq_llm() | StrOutputParser() if os.getenv("GROQ_API_KEY") else None

    for question in questions:
        print(f"\n{'=' * 62}\n질문: {question}")
        hits = store.similarity_search_with_score(question, k=TOP_K)
        print(f"[3] 검색: 가까운 조각 {len(hits)}개")
        for chunk, score in hits:
            head = " ".join(chunk.page_content.split())[:55]
            print(f"    {score:6.2f}  [p.{page_of(chunk):>3}] {head}")

        inputs = {"context": format_docs([chunk for chunk, _ in hits]), "question": question}
        if chain:
            print(f"[4] 답변: {chain.invoke(inputs)}")
        else:
            print("[4] GROQ_API_KEY가 없어 LLM에 들어갈 프롬프트를 보여준다\n")
            print(PROMPT.invoke(inputs).to_string())


if __name__ == "__main__":
    main()
