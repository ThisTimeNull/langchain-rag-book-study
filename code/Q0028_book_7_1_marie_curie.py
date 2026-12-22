"""
Q0028 · 책 7.1 예제를 그대로 따라 하면? (마리 퀴리 글로 그래프 만들고 묻기, 셀 순서대로 한 단계씩)

책 7장 1단계의 예제 노트북(7.1_Langchain_GraphRAG.ipynb)을 셀 순서 그대로 옮겼다.
Q0027은 같은 흐름을 현대자동차 글로 돌렸다. 이 파일은 책처럼 마리 퀴리 글, 같은 허용 목록, 같은 질문을 쓴다.

    [셀 1]   LLM과 글 준비
    [셀 2]   글을 Document로 만들고 그래프로 바꾸기 (자유 추출)
    [셀 3]   뽑을 노드와 관계의 종류를 정해 주고 다시 추출하기 (제한 추출)
    [셀 4]   NetworkX 그래프에 담기
    [확인]   그래프 안을 직접 들여다보기 (책에 없는 단계)
    [셀 5]   GraphQAChain 만들기
    [셀 6~8] 질문 세 개 (책과 같이 영어 이름으로 묻는다)
    [다시]   노드 이름이 한글로 뽑혔으면 한글 이름으로 바꿔 다시 묻기 (책에 없는 단계)
    [실험 1~5] 옵션, 허용 목록, 글을 바꿔 가며 다시 해 보기 (책에 없는 단계)

실행: .venv/bin/python code/Q0028_book_7_1_marie_curie.py
      .venv/bin/python code/Q0028_book_7_1_marie_curie.py --step      # 단계마다 멈춘다. Enter로 넘어간다
      .venv/bin/python code/Q0028_book_7_1_marie_curie.py "Pierre Curie가 누구야?"
      python record_run.py Q0028                                      # 실행하면서 출력 전체를 logs/runs/Q0028.txt에 남긴다
필요: .env의 GROQ_API_KEY

책과 다른 점 (코드 안에서 '책:'으로 표시했다)
  - LLM     책은 gpt-4o, 여기는 Groq 무료 모델
  - import  랭체인 1.x에서 위치가 바뀌었다
  - 글      책의 마리 퀴리 소개 글과 같은 사실을 담아 새로 썼다
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# 책: from langchain.chains import GraphQAChain
from langchain_community.chains.graph_qa.base import GraphQAChain
from langchain_community.graphs.networkx_graph import NetworkxEntityGraph
from langchain_core.documents import Document
# 책: from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_neo4j import LLMGraphTransformer

from config.settings import get_groq_llm

# 사람과 기관 이름 뒤에 영어 표기를 괄호로 붙였다. 이 표기가 노드 이름에 어떻게 반영되는지 [셀 2]에서 본다.
TEXT = """
마리 퀴리(Marie Curie)는 1867년에 태어난 폴란드 출신의 물리학자이자 화학자이며, 나중에 프랑스 국적을 얻었습니다. 방사능 연구의 길을 연 사람입니다.
노벨상을 받은 첫 여성이고, 노벨상을 두 번 받은 첫 사람이며, 서로 다른 두 과학 분야에서 노벨상을 받은 유일한 사람입니다.
첫 노벨상은 남편 피에르 퀴리(Pierre Curie)와 함께 받았고, 두 사람은 노벨상을 받은 첫 부부가 되었습니다. 퀴리 집안은 모두 다섯 개의 노벨상을 받았습니다.
1906년에는 파리 대학교(Université de Paris)의 첫 여성 교수가 되었습니다.
"""

# [실험 4]에서 쓰는 글. 사람과 기관의 한글 이름을 지우고 영어 표기만 남겼다.
TEXT_ENGLISH_NAMES = (
    TEXT.replace("마리 퀴리(Marie Curie)", "Marie Curie")
    .replace("피에르 퀴리(Pierre Curie)", "Pierre Curie")
    .replace("파리 대학교(Université de Paris)", "Université de Paris")
)

# 책과 같은 허용 목록
ALLOWED_NODES = ["Person", "Country", "Organization"]
ALLOWED_RELATIONSHIPS = ["NATIONALITY", "LOCATED_IN", "WORKED_AT", "SPOUSE"]

# 책과 같은 질문 세 개
BOOK_QUESTIONS = [
    "Marie Curie가 누구야?",
    "Marie Curie가 태어난 곳은?",
    "Marie Curie의 출신은?",
]

# 같은 사람을 가리키는 두 표기. 글에는 둘 다 있고, LLM이 어느 쪽을 노드 이름으로 고를지는 실행해 봐야 안다.
ENGLISH_NAME = "Marie Curie"
KOREAN_NAME = "마리 퀴리"

# 책의 gpt-4o는 구조화 출력(정해진 JSON 틀에 맞춰 답하기)으로 추출한다.
# Groq의 gpt-oss-120b는 그 요청에 400 오류를 내므로, 프롬프트로 JSON을 쓰게 하는 방식을 쓴다.
EXTRACT_OPTIONS = {"ignore_tool_usage": True}

STEP_MODE = False


def cell(name: str, title: str, watch: str):
    """단계 제목과 '볼 것'을 출력한다. --step이면 앞 단계 결과를 읽을 시간을 준다."""
    if STEP_MODE:
        input("\n(Enter를 누르면 다음 단계로 넘어갑니다) ")
    print(f"\n{'=' * 70}\n[{name}] {title}\n{'=' * 70}")
    print(f"  볼 것: {watch}\n")


def show_graph_document(graph_doc):
    print(f"  노드 {len(graph_doc.nodes)}개")
    for node in graph_doc.nodes:
        print(f"    ({node.type}) {node.id}")
    print(f"  관계 {len(graph_doc.relationships)}개")
    for rel in graph_doc.relationships:
        print(f"    {rel.source.id} -[{rel.type}]-> {rel.target.id}")


# --- [실험]에서 쓰는 도우미 ----------------------------------------------------
def build_graph(llm, documents, nodes, relationships) -> NetworkxEntityGraph:
    """허용 목록을 주고 추출한 뒤 NetworkX 그래프에 담는다. [셀 3]과 [셀 4]를 한 번에 한다."""
    print(f"  allowed_nodes         = {nodes}")
    print(f"  allowed_relationships = {relationships}\n")
    graph_doc = LLMGraphTransformer(
        llm=llm, allowed_nodes=nodes, allowed_relationships=relationships, **EXTRACT_OPTIONS
    ).convert_to_graph_documents(documents)[0]
    show_graph_document(graph_doc)
    graph = NetworkxEntityGraph()
    for node in graph_doc.nodes:
        graph.add_node(node.id)
    for edge in graph_doc.relationships:
        graph._graph.add_edge(edge.source.id, edge.target.id, relation=edge.type)
    return graph


def pick_name(graph, korean: str, english: str) -> str:
    """두 표기 가운데 그래프에 노드로 있는 쪽을 고른다. 추출 결과가 실행마다 달라도 질문이 근거를 찾게 하려는 것이다."""
    return english if graph._graph.has_node(english) else korean


def ask(chain, question: str):
    print(f"\n  질문: {question}")
    result = chain.invoke({"query": question})
    print(f"\n  답변: {result['result']}")


def run_experiments(llm, graph, documents):
    """책의 셀을 다 돌린 뒤, 조건을 하나씩 바꿔 무엇이 달라지는지 본다. graph는 [셀 4]에서 만든 그래프다."""
    cell("실험 1", "그래프에 없는 표기로 묻기, 그리고 verbose 끄기 (책에 없는 단계)",
         "Full Context가 비었는데도 답이 나오는지. verbose=False면 근거가 비었다는 사실이 보이지 않는다.")
    in_graph = pick_name(graph, KOREAN_NAME, ENGLISH_NAME)
    missing = KOREAN_NAME if in_graph == ENGLISH_NAME else ENGLISH_NAME
    print(f"  그래프에 있는 표기: {in_graph!r}, 없는 표기: {missing!r}")
    question = BOOK_QUESTIONS[1].replace(ENGLISH_NAME, missing)
    print("\n  (1) verbose=True")
    ask(GraphQAChain.from_llm(llm=llm, graph=graph, verbose=True), question)
    print("\n  (2) verbose=False, 같은 질문")
    ask(GraphQAChain.from_llm(llm=llm, graph=graph, verbose=False), question)

    cell("실험 2", "허용 목록에 태어난 해를 더하기 (책에 없는 단계)",
         "Year 노드와 BORN_IN_YEAR 관계가 그래프에 들어왔는지, 태어난 해를 답하는지.")
    graph_with_year = build_graph(
        llm, documents, ALLOWED_NODES + ["Year"], ALLOWED_RELATIONSHIPS + ["BORN_IN_YEAR"]
    )
    name = pick_name(graph_with_year, KOREAN_NAME, ENGLISH_NAME)
    ask(GraphQAChain.from_llm(llm=llm, graph=graph_with_year, verbose=True), f"{name}는 몇 년에 태어났어?")

    cell("실험 3", "허용 목록에서 LOCATED_IN 빼기 (책에 없는 단계)",
         "글에는 파리 대학교가 어느 나라에 있는지 적혀 있지 않다. 그 관계가 그래프에서 사라졌는지.")
    build_graph(llm, documents, ALLOWED_NODES, [r for r in ALLOWED_RELATIONSHIPS if r != "LOCATED_IN"])

    cell("실험 4", "글에서 한글 이름을 지우고 영어 표기만 남기기 (책에 없는 단계)",
         "노드 이름이 영어로 바뀌는지, 책의 질문(영어 이름)이 이번에는 근거를 찾는지.")
    english_documents = [Document(page_content=TEXT_ENGLISH_NAMES)]
    print("  글:" + TEXT_ENGLISH_NAMES.replace("\n", "\n    "))
    english_graph = build_graph(llm, english_documents, ALLOWED_NODES, ALLOWED_RELATIONSHIPS)
    english_chain = GraphQAChain.from_llm(llm=llm, graph=english_graph, verbose=True)
    ask(english_chain, BOOK_QUESTIONS[0])
    ask(english_chain, BOOK_QUESTIONS[1])

    cell("실험 5", "관계의 반대쪽 사람으로 묻기 (책에 없는 단계)",
         "SPOUSE 관계가 피에르 퀴리 쪽에서도 나가는지. 마리 퀴리 쪽에서만 나가면 근거가 비어 있다.")
    print("  [셀 4]의 그래프에서 SPOUSE 관계:")
    for source, target, relation in graph.get_triples():
        if relation == "SPOUSE":
            print(f"    {source} -[{relation}]-> {target}")
    name = pick_name(graph, "피에르 퀴리", "Pierre Curie")
    ask(GraphQAChain.from_llm(llm=llm, graph=graph, verbose=True), f"{name}가 누구야?")


def main():
    global STEP_MODE
    args = sys.argv[1:]
    if "--step" in args:
        STEP_MODE = True
        args.remove("--step")
    questions = args or BOOK_QUESTIONS

    # --- [셀 1] LLM과 글 준비 ------------------------------------------------
    print(f"{'=' * 70}\n[셀 1] LLM과 글 준비\n{'=' * 70}")
    print("  볼 것: 글에 어떤 사실이 들어 있는지 먼저 읽어 둔다. 뒤에서 그래프에 남는 것과 빠지는 것을 견준다.\n")
    # 책: llm = ChatOpenAI(model="gpt-4o", temperature=0)
    llm = get_groq_llm(temperature=0)
    print(f"  LLM: {llm.model_name} (temperature=0)")
    print("  글:" + TEXT.replace("\n", "\n    "))

    # --- [셀 2] 글을 그래프로 바꾸기 (자유 추출) ---------------------------------
    cell("셀 2", "글을 Document로 만들고 그래프로 바꾸기 (자유 추출)",
         "LLM이 스스로 정한 노드 종류와 관계 이름. 노드 이름이 한글인지 영어인지도 본다.")
    # Document는 랭체인이 만든 클래스다(메서드가 아니다). 글(page_content)과 부가 정보(metadata)를 한데 담는다.
    # Document(...)는 그 클래스로 객체 하나를 만드는 코드다. 랭체인의 로더, 분할기, 변환기는 모두 Document를 주고받는다.
    documents = [Document(page_content=TEXT)]
    llm_transformer = LLMGraphTransformer(llm=llm, **EXTRACT_OPTIONS)
    graph_documents = llm_transformer.convert_to_graph_documents(documents)
    # 결과는 문서마다 GraphDocument 하나다. 안에 nodes, relationships, source(원래 문서)가 들어 있다.
    print(f"  결과 타입: {type(graph_documents[0]).__name__}, 문서 {len(graph_documents)}개")
    show_graph_document(graph_documents[0])

    # --- [셀 3] 뽑을 노드와 관계의 종류를 정해 주고 다시 추출하기 (제한 추출) ---------------------------
    cell("셀 3", "뽑을 노드와 관계의 종류를 정해 주고 다시 추출하기 (제한 추출)",
         "[셀 2]에 있던 것 가운데 무엇이 사라졌는지. 태어난 해, 노벨상, 교수 같은 정보가 남았는지 본다.")
    # 자유 추출: [셀 2]처럼 아무 조건 없이 맡긴다. 노드 종류와 관계 이름을 LLM이 그때그때 지어낸다.
    # 제한 추출: 쓸 수 있는 노드 종류와 관계 이름의 목록을 미리 준다. LLM은 그 목록 안에서만 뽑는다.
    #            목록에 없는 종류(태어난 해, 노벨상 등)는 그래프에 들어가지 않는다.
    print(f"  allowed_nodes         = {ALLOWED_NODES}")
    print(f"  allowed_relationships = {ALLOWED_RELATIONSHIPS}\n")
    llm_transformer_filtered = LLMGraphTransformer(
        llm=llm,
        allowed_nodes=ALLOWED_NODES,
        allowed_relationships=ALLOWED_RELATIONSHIPS,
        **EXTRACT_OPTIONS,
    )
    graph_documents_filtered = llm_transformer_filtered.convert_to_graph_documents(documents)
    show_graph_document(graph_documents_filtered[0])

    # --- [셀 4] NetworkX 그래프에 담기 -----------------------------------------
    cell("셀 4", "NetworkX 그래프에 담기",
         "노드는 이름(id)만 들어간다. 종류(Person 등)는 버린다. 관계 종류는 간선의 relation 속성에 들어간다.")
    graph = NetworkxEntityGraph()  # 빈 그래프. 안쪽의 graph._graph가 networkx의 DiGraph(방향 그래프)다
    for node in graph_documents_filtered[0].nodes:
        graph.add_node(node.id)
    for edge in graph_documents_filtered[0].relationships:
        graph._graph.add_edge(
            edge.source.id,      # 관계가 나가는 쪽
            edge.target.id,      # 관계가 들어오는 쪽
            relation=edge.type,  # 관계의 종류
        )
    print(f"  {type(graph._graph).__name__}: 노드 {graph.get_number_of_nodes()}개, "
          f"간선 {graph._graph.number_of_edges()}개")

    # --- [확인] 그래프 안을 직접 들여다보기 (책에 없는 단계) -------------------------
    cell("확인", "그래프 안을 직접 들여다보기 (책에 없는 단계)",
         "체인이 쓰는 조회 함수를 손으로 불러 본다. 이름이 글자 그대로 같아야 하고, 나가는 관계만 나온다.")
    print("  graph.get_triples()  그래프의 모든 (출발, 도착, 관계)")
    for source, target, relation in graph.get_triples():
        print(f"    ({source!r}, {target!r}, {relation!r})")
    # 조회할 이름은 방금 만든 그래프에서 고른다. 추출 결과가 실행마다 조금 달라도 이 단계가 돌아가게 하려는 것이다.
    nodes = list(graph._graph.nodes)
    leaves = [n for n in nodes if graph._graph.out_degree(n) == 0][:1]  # 나가는 관계가 없는 노드 하나
    probes = dict.fromkeys([KOREAN_NAME, ENGLISH_NAME, KOREAN_NAME.replace(" ", ""), *leaves])
    print("\n  graph.get_entity_knowledge(이름)  그 이름에서 나가는 관계")
    for name in probes:
        mark = "노드 있음" if graph._graph.has_node(name) else "노드 없음"
        print(f"    {name!r} ({mark}) → {graph.get_entity_knowledge(name)}")

    # --- [셀 5] GraphQAChain 만들기 --------------------------------------------
    cell("셀 5", "GraphQAChain 만들기",
         "체인 안에 LLM 호출이 두 개 있다. 질문에서 이름을 뽑는 것과, 근거를 받아 답을 쓰는 것이다.")
    # GraphQAChain은 '그래프에서 근거를 찾아 질문에 답하는 절차'를 묶어 둔 랭체인 클래스다.
    # invoke(질문) 한 번에 ① LLM이 질문에서 이름을 뽑고 ② 그래프에서 그 이름의 관계를 가져오고
    # ③ LLM이 그 관계를 근거로 답을 쓴다.
    chain = GraphQAChain.from_llm(
        llm=llm,
        graph=graph,   # [셀 4]에서 만든 그래프
        verbose=True,  # 뽑은 이름(Entities Extracted)과 가져온 근거(Full Context)를 보여 준다
    )
    print("  ① 이름 뽑기 프롬프트 (entity_extraction_chain) 앞부분")
    print("    " + chain.entity_extraction_chain.prompt.template.strip().splitlines()[0])
    print("  ② 답 쓰기 프롬프트 (qa_chain)")
    print("    " + chain.qa_chain.prompt.template.strip().replace("\n", "\n    "))

    # --- [셀 6~8] 질문 ---------------------------------------------------------
    for number, question in enumerate(questions, 6):
        cell(f"셀 {number}", f"질문: {question}",
             "Entities Extracted의 이름이 그래프의 노드 이름과 같은지, Full Context에 답할 근거가 있는지.")
        # 책: chain.invoke(question). 입력 키가 query 하나라서 글자만 넘겨도 같은 뜻이다.
        result = chain.invoke({"query": question})
        print(f"\n  답변: {result['result']}")

    # --- [다시] 한글 이름으로 바꿔 묻기 (책에 없는 단계) -----------------------------
    # 책의 실행에서는 노드 이름이 'Marie Curie'로 뽑혀서 위 질문이 근거를 찾았다.
    # 이름이 한글로 뽑힌 실행에서는 위 질문의 Full Context가 비어 있다. 그때만 이름을 바꿔 다시 묻는다.
    # 질문을 직접 준 실행은 여기서 끝낸다. [다시]와 [실험]은 책의 질문으로 돌릴 때만 실행한다.
    if questions is not BOOK_QUESTIONS:
        return
    if graph._graph.has_node(ENGLISH_NAME) or not graph._graph.has_node(KOREAN_NAME):
        print(f"\n[다시] 건너뜀: 노드 이름이 {KOREAN_NAME!r}로 뽑힌 실행에서만 다시 묻는다.")
    else:
        for question in BOOK_QUESTIONS:
            question = question.replace(ENGLISH_NAME, KOREAN_NAME)
            cell("다시", f"질문: {question}",
                 "같은 질문인데 이름만 바꿨다. Full Context가 채워졌는지, 답이 근거 안에서만 나오는지 본다.")
            result = chain.invoke({"query": question})
            print(f"\n  답변: {result['result']}")

    # --- [실험 1~5] 조건을 바꿔 다시 해 보기 (책에 없는 단계) -------------------------
    run_experiments(llm, graph, documents)


if __name__ == "__main__":
    main()
