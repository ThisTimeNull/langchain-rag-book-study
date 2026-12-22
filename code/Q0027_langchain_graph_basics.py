"""
Q0027 · 랭체인에서 그래프를 쓰려면? (LLMGraphTransformer로 글에서 그래프 뽑기, NetworkX에 담기, GraphQAChain으로 묻기)

책 7장 1단계. Neo4j 없이 파이썬 메모리 안에서 그래프를 만들고 묻는다.
책은 마리 퀴리 소개 글을 쓰지만, 여기서는 5장에서 쓰던 현대자동차 회사 개요(company.md)를 쓴다.

    [1] 읽기        company.md를 Document 하나로 만든다
    [2] 추출(자유)  LLMGraphTransformer가 글에서 노드와 관계를 뽑는다. 종류는 LLM이 정한다
    [3] 추출(제한)  allowed_nodes, allowed_relationships로 뽑을 종류를 정해 준다
    [4] 담기        뽑은 노드와 관계를 NetworkxEntityGraph(메모리 안의 그래프)에 넣는다
    [5] 묻기        GraphQAChain이 질문에서 이름을 뽑고, 그 이름에서 나가는 관계를 근거로 답한다
    [실험 1~3]      이름의 글자, 거리, 방향을 하나씩 바꿔 다시 묻는다

실행: .venv/bin/python code/Q0027_langchain_graph_basics.py
      .venv/bin/python code/Q0027_langchain_graph_basics.py "포니는 누가 만들었나요?"
      python record_run.py Q0027      # 실행하면서 출력 전체를 logs/runs/Q0027.txt에 남긴다
필요: .env의 GROQ_API_KEY
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_community.chains.graph_qa.base import GraphQAChain
from langchain_community.graphs.networkx_graph import NetworkxEntityGraph
from langchain_core.documents import Document
from langchain_neo4j import LLMGraphTransformer

from config.settings import DATA_DIR, get_groq_llm

SOURCE = DATA_DIR / "hyundai" / "company.md"

# [3]에서 허용할 종류. 책은 Person, Country, Organization과 관계 4개를 준다.
ALLOWED_NODES = ["Company", "Person", "Brand", "Model", "Place"]
ALLOWED_RELATIONSHIPS = ["FOUNDED", "LOCATED_IN", "ACQUIRED", "HAS_BRAND", "RELEASED", "PARTNERED_WITH"]

# LLMGraphTransformer는 기본으로 "구조화 출력"(정해진 JSON 틀에 맞춰 답하게 하는 기능)을 쓴다.
# 책의 gpt-4o는 이 방식이 되지만, Groq의 무료 모델(gpt-oss-120b)은 400 오류(json_validate_failed)를 낸다.
# ignore_tool_usage=True를 주면 프롬프트로 "JSON으로 답해라"라고 시키고, 받은 글을 직접 읽어 들인다.
EXTRACT_OPTIONS = {"ignore_tool_usage": True}

DEFAULT_QUESTIONS = [
    "현대자동차는 어떤 회사인가요?",          # 책의 "Marie Curie가 누구야?"에 해당
    "현대자동차는 언제 창립했나요?",          # 책의 "태어난 곳은?"에 해당. 제한 추출에서 빠진 정보를 묻는다
    "현대자동차를 창립한 사람은 누구인가요?",  # 관계의 방향 때문에 갈리는 질문
    "정주영은 무엇을 창립했나요?",            # 같은 사실을 반대쪽 이름에서 묻는다
]


# [실험 3]에서 쓰는 허용 관계. (출발 노드 종류, 관계, 도착 노드 종류) 세 값으로 방향까지 정해 준다.
# 창립 관계를 회사에서 사람으로 나가게 했다. "현대자동차를 창립한 사람"을 현대자동차에서 찾게 하려는 것이다.
DIRECTED_RELATIONSHIPS = [
    ("Company", "FOUNDED_BY", "Person"),
    ("Company", "LOCATED_IN", "Place"),
    ("Company", "ACQUIRED", "Company"),
    ("Company", "HAS_BRAND", "Brand"),
    ("Company", "RELEASED", "Model"),
    ("Brand", "RELEASED", "Model"),
    ("Company", "PARTNERED_WITH", "Company"),
]


def section(n, title):
    print(f"\n{'=' * 66}\n[{n}] {title}\n{'=' * 66}")


# --- [1] 읽기 ---------------------------------------------------------------
def load_document() -> Document:
    """출처 줄은 추출 대상이 아니라서 뺀다. 나머지는 글 그대로 한 덩어리로 넘긴다."""
    lines = [
        line for line in SOURCE.read_text(encoding="utf-8").splitlines()
        if not line.startswith("출처:")
    ]
    return Document(page_content="\n".join(lines).strip(), metadata={"source": SOURCE.name})


# --- [2][3] 추출 ------------------------------------------------------------
def show_graph_document(graph_doc):
    print(f"  노드 {len(graph_doc.nodes)}개")
    for node in graph_doc.nodes:
        print(f"    ({node.type}) {node.id}")
    print(f"  관계 {len(graph_doc.relationships)}개")
    for rel in graph_doc.relationships:
        print(f"    {rel.source.id} -[{rel.type}]-> {rel.target.id}")


# --- [4] 담기 ---------------------------------------------------------------
def to_networkx(graph_doc) -> NetworkxEntityGraph:
    """그래프 문서를 NetworkX 그래프로 옮긴다. 관계 종류는 간선의 relation 속성에 적는다."""
    graph = NetworkxEntityGraph()
    for node in graph_doc.nodes:
        graph.add_node(node.id)
    for rel in graph_doc.relationships:
        graph._graph.add_edge(rel.source.id, rel.target.id, relation=rel.type)
    return graph


def main():
    questions = sys.argv[1:] or DEFAULT_QUESTIONS
    llm = get_groq_llm()

    section(1, "읽기: 회사 개요 글을 Document 하나로 만든다")
    doc = load_document()
    print(f"  {doc.metadata['source']}, {len(doc.page_content)}자")
    print("  " + doc.page_content.replace("\n", "\n  "))

    section(2, "추출(자유): 노드와 관계의 종류를 LLM이 정한다")
    free = LLMGraphTransformer(llm=llm, **EXTRACT_OPTIONS).convert_to_graph_documents([doc])[0]
    show_graph_document(free)

    section(3, "추출(제한): 뽑을 종류를 정해 준다")
    print(f"  허용 노드: {ALLOWED_NODES}")
    print(f"  허용 관계: {ALLOWED_RELATIONSHIPS}")
    filtered = LLMGraphTransformer(
        llm=llm,
        allowed_nodes=ALLOWED_NODES,
        allowed_relationships=ALLOWED_RELATIONSHIPS,
        **EXTRACT_OPTIONS,
    ).convert_to_graph_documents([doc])[0]
    show_graph_document(filtered)

    section(4, "담기: 제한 추출 결과를 NetworkX 그래프에 넣는다")
    graph = to_networkx(filtered)
    nx_graph = graph._graph
    print(f"  노드 {nx_graph.number_of_nodes()}개, 간선 {nx_graph.number_of_edges()}개 ({type(nx_graph).__name__})")
    print("  노드별로 나가는 간선 수 (GraphQAChain은 나가는 간선만 따라간다)")
    for node, out_degree in sorted(nx_graph.out_degree, key=lambda pair: -pair[1]):
        print(f"    {out_degree}개  {node}")

    section(5, "묻기: GraphQAChain")
    # verbose=True면 체인이 질문에서 뽑은 이름(Entities Extracted)과
    # 그래프에서 가져온 근거(Full Context)를 그대로 보여 준다.
    chain = GraphQAChain.from_llm(llm=llm, graph=graph, verbose=True)
    for question in questions:
        print(f"\n{'-' * 66}\n질문: {question}")
        result = chain.invoke({"query": question})
        print(f"답변: {result['result']}")

    # 질문을 직접 준 실행은 여기서 끝낸다. 실험은 기본 질문으로 돌릴 때만 실행한다.
    if questions is not DEFAULT_QUESTIONS:
        return

    def ask(target_chain, question):
        print(f"\n질문: {question}")
        result = target_chain.invoke({"query": question})
        print(f"답변: {result['result']}")

    section("실험 1", "이름의 글자: 노드 이름과 다른 표기로 묻는다")
    print("  볼 것: 질문에서 뽑은 이름이 '현대차'일 때 Full Context가 비는지.")
    ask(chain, "현대차는 어떤 회사인가요?")

    section("실험 2", "거리: 두 칸을 가야 답이 나오는 질문")
    print("  볼 것: 답에 필요한 관계는 '아이오닉 RELEASED 아이오닉 5'다. Full Context에 이 줄이 들어오는지.")
    ask(chain, "현대자동차의 브랜드가 내놓은 모델은 무엇인가요?")

    section("실험 3", "방향: 관계를 (출발, 관계, 도착) 세 값으로 주고 다시 추출한다")
    print("  볼 것: 창립 관계가 현대자동차에서 나가는지. [5]에서 못 찾던 질문이 근거를 찾는지.")
    print(f"  허용 관계: {DIRECTED_RELATIONSHIPS}")
    directed = LLMGraphTransformer(
        llm=llm,
        allowed_nodes=ALLOWED_NODES,
        allowed_relationships=DIRECTED_RELATIONSHIPS,
        **EXTRACT_OPTIONS,
    ).convert_to_graph_documents([doc])[0]
    show_graph_document(directed)
    directed_chain = GraphQAChain.from_llm(llm=llm, graph=to_networkx(directed), verbose=True)
    ask(directed_chain, "현대자동차를 창립한 사람은 누구인가요?")


if __name__ == "__main__":
    main()
