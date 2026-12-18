"""
Q0024 · 랭체인 메모리로 대화형 RAG를 만들려면? (InMemoryChatMessageHistory, RunnableWithMessageHistory, 질문 다시 쓰기)

책 5장 4단계. Q0023의 지속가능성 보고서 요약본 PDF로 '이어지는 대화'를 한다.

    사용자: HMGMA는 어떤 태양광 계약을 맺었나요?
    사용자: 그 공장은 어느 나라에 있나요?      <- '그 공장'이 HMGMA라는 걸 알아야 한다

    [1]   읽기, 저장  PDF를 200자 조각으로 잘라 FAISS 인덱스에 넣는다 (Q0023 함수를 그대로 쓴다)
    [2]   체인       다시 쓰기 → 검색 → 답변을 한 줄로 잇고, 메모리 감싸개를 씌운다
    [3]   대화       질문마다 기록을 꺼내 쓰고, 답한 뒤 기록에 더한다

[2]에 쓰는 메모리 부품은 세 가지다.
    [메모리]      InMemoryChatMessageHistory  대화 한 건의 메시지를 쌓아 두는 저장소
    [자동 기록]   RunnableWithMessageHistory  체인을 부를 때 기록을 꺼내 넣고, 끝나면 새 메시지를 저장한다
    [다시 쓰기]   질문 다시 쓰기 체인          '그 공장'을 'HMGMA'로 바꿔 혼자서도 뜻이 통하는 질문을 만든다

다시 쓰기가 왜 필요한지 보려고 두 방식을 같은 대화로 비교한다.
    --mode memory   기록은 LLM에만 넘기고, 검색은 사용자가 친 질문 그대로 한다
    --mode rewrite  기록으로 질문을 다시 쓴 뒤 그 질문으로 검색한다 (기본)

실행: .venv/bin/python code/Q0024_hyundai_memory_rag.py
      .venv/bin/python code/Q0024_hyundai_memory_rag.py --mode memory
      .venv/bin/python code/Q0024_hyundai_memory_rag.py --chat      # 직접 입력 (빈 줄로 종료)
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.runnables.history import RunnableWithMessageHistory

from config.settings import get_groq_llm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from Q0021_hyundai_basic_rag import TOP_K
from Q0023_hyundai_pdf_rag import build_or_load_index, format_docs, page_of

# 정답은 PDF에서 직접 확인했다 (괄호 안은 쪽). 뒤 질문은 앞 질문 없이는 뜻이 통하지 않게 짰다.
SCRIPT = [
    ("A", "HMGMA는 어떤 태양광 계약을 맺었나요?"),             # 147MW 태양광 PPA (3)
    ("A", "그 공장은 어느 나라에 있나요?"),                     # 미국 조지아주 (3)
    ("A", "IIHS 평가에서 최고 등급을 받은 현대차 차종은 몇 개인가요?"),  # 16개 (4)
    ("A", "그중 전기차 모델은 뭐가 있나요?"),                   # 아이오닉 5, 6, 9 (9)
    ("A", "현대자동차 대표이사는 누구인가요?"),                 # 호세 무뇨스 (3)
    ("A", "그분이 밝힌 2025년 순수 전기차 판매량은요?"),        # 27만 6천 대 (3)
    ("A", "제가 처음에 물어본 게 뭐였죠?"),                     # 검색이 아니라 기록으로 답해야 한다
    ("B", "제가 처음에 물어본 게 뭐였죠?"),                     # 다른 대화(B)는 A의 기록을 모른다
]

# --- [메모리] 대화마다 저장소를 하나씩 둔다 -----------------------------------------
# session_id가 대화를 구분하는 열쇠다. 같은 id로 부르면 같은 기록을 이어 쓴다.
# InMemory라서 프로그램이 끝나면 사라진다. 오래 남기려면 파일이나 DB 저장소로 바꾼다.
STORE: dict[str, InMemoryChatMessageHistory] = {}


def get_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in STORE:
        STORE[session_id] = InMemoryChatMessageHistory()
    return STORE[session_id]


# --- [다시 쓰기] 기록을 보고 혼자서도 뜻이 통하는 질문으로 바꾼다 --------------------------
REWRITE = ChatPromptTemplate.from_messages([
    ("system",
     "대화 기록을 보고, 마지막 질문을 기록 없이도 뜻이 통하는 완전한 질문으로 바꾸세요.\n"
     "'그 공장', '그중', '그분' 같은 말만 실제 대상으로 바꾸고, 나머지는 그대로 두세요.\n"
     "이미 완전한 질문이면 그대로 쓰세요. 바꾼 질문 한 줄만 출력하세요."),
    MessagesPlaceholder("history"),   # 여기에 지난 대화 메시지가 들어간다
    ("human", "{question}"),
])

# --- [생성] 기록과 근거를 함께 넘겨 답한다 ---------------------------------------------
ANSWER = ChatPromptTemplate.from_messages([
    ("system",
     "당신은 현대자동차 지속가능성 보고서를 안내하는 담당자입니다.\n"
     "아래 [근거]와 지난 대화만 사용해 한국어로 간결하게 답하세요.\n"
     "근거에서 답을 찾았으면 끝에 [p.쪽]을 적으세요.\n"
     "근거에도 지난 대화에도 답이 없으면 '자료에서 찾을 수 없습니다'라고 답하세요.\n\n"
     "[근거]\n{context}"),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])


def build_chain(store, llm, mode: str):
    retriever = store.as_retriever(search_kwargs={"k": TOP_K})
    rewrite_chain = REWRITE | llm | StrOutputParser()

    def standalone(x: dict) -> str:
        # 첫 질문(기록 없음)이거나 memory 모드면 다시 쓰지 않는다. LLM 호출을 한 번 아낀다.
        if mode == "memory" or not x["history"]:
            return x["question"]
        return rewrite_chain.invoke(x).strip()

    chain = (
        RunnablePassthrough.assign(search_query=RunnableLambda(standalone))
        | RunnablePassthrough.assign(docs=lambda x: retriever.invoke(x["search_query"]))
        | RunnablePassthrough.assign(context=lambda x: format_docs(x["docs"]))
        | RunnablePassthrough.assign(answer=ANSWER | llm | StrOutputParser())
    )

    # 주의: langchain-core 1.x에서 RunnableWithMessageHistory는 지원 중단 예고(deprecated) 상태라
    # 실행하면 경고가 뜬다. 공식 문서는 LangGraph의 체크포인터(InMemorySaver + thread_id)를 권한다.
    # 메모리가 하는 일을 눈으로 보기에는 이쪽이 단순해서 책 순서대로 이것부터 본다.
    #
    # 이 감싸개가 '메모리'의 핵심이다. 부를 때마다 세 가지를 알아서 한다.
    #   1) config의 session_id로 get_history를 불러 지난 메시지를 꺼낸다
    #   2) 그 메시지를 입력의 "history" 칸에 넣어 체인을 돌린다
    #   3) 끝나면 이번 질문(question)과 답(answer)을 기록에 더한다
    return RunnableWithMessageHistory(
        chain,
        get_history,
        input_messages_key="question",
        history_messages_key="history",
        output_messages_key="answer",
    )


def ask(chat, session_id: str, question: str):
    out = chat.invoke({"question": question}, config={"configurable": {"session_id": session_id}})
    print(f"\n[{session_id}] 질문: {question}  (기록에 있던 메시지 {len(get_history(session_id).messages) - 2}개)")
    if out["search_query"] != question:
        print(f"    다시 쓴 질문: {out['search_query']}")
    print(f"    검색한 조각: {', '.join(f'p.{page_of(d)}' for d in out['docs'])}")
    print(f"    답변: {out['answer']}")


def main():
    args = sys.argv[1:]
    mode = args[args.index("--mode") + 1] if "--mode" in args else "rewrite"
    if not os.getenv("GROQ_API_KEY"):
        sys.exit("대화형 RAG는 LLM이 꼭 필요하다. .env에 GROQ_API_KEY를 넣어 주세요.")

    print(f"Q0024 · 대화형 RAG (mode={mode}, 문서: 지속가능성 보고서 요약본)\n")
    store = build_or_load_index("summary", rebuild=False)
    print(f"    FAISS 벡터 {store.index.ntotal}개, {store.index.d}차원")

    chat = build_chain(store, get_groq_llm(), mode)
    steps = "검색 → 답변" if mode == "memory" else "질문 다시 쓰기 → 검색 → 답변"
    print(f"[2] 체인: {steps}, 대화 기록은 session_id별로 따로 쌓는다")
    print("[3] 대화")

    if "--chat" in args:
        while question := input("\n질문> ").strip():
            ask(chat, "me", question)
    else:
        for session_id, question in SCRIPT:
            ask(chat, session_id, question)

    print(f"\n대화 A에 쌓인 메시지: {len(get_history('A').messages)}개 "
          f"(질문 {len(get_history('A').messages) // 2}개와 답 {len(get_history('A').messages) // 2}개)")


if __name__ == "__main__":
    main()
