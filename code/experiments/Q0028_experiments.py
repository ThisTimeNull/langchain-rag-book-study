"""
Q0028 실험 · 책 7.1에 없는 확인과 실험

그래프가 메모리에만 있어서 이 파일도 추출부터 다시 한다. 추출 결과는 실행마다 조금 다를 수 있다.

    확인    그래프 안을 조회 함수로 직접 보기
    다시    그래프에 있는 표기로 책의 질문 다시 묻기
    실험 1  그래프에 없는 표기로 묻기, 그리고 verbose 끄기
    실험 2  허용 목록에 태어난 해 더하기
    실험 3  허용 목록에서 LOCATED_IN 빼기
    실험 4  글에서 한글 이름을 지우고 영어 표기만 남기기
    실험 5  관계의 반대쪽 사람으로 묻기

실행: .venv/bin/python code/experiments/Q0028_experiments.py
기록: logs/runs/Q0028-experiments.txt (python record_run.py Q0028 --experiments)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from langchain_community.chains.graph_qa.base import GraphQAChain
from langchain_community.graphs.networkx_graph import NetworkxEntityGraph
from langchain_core.documents import Document
from langchain_neo4j import LLMGraphTransformer

from config.settings import get_groq_llm

TEXT = """
마리 퀴리(Marie Curie)는 1867년에 태어난 폴란드 출신의 물리학자이자 화학자이며, 나중에 프랑스 국적을 얻었습니다. 방사능 연구의 길을 연 사람입니다.
노벨상을 받은 첫 여성이고, 노벨상을 두 번 받은 첫 사람이며, 서로 다른 두 과학 분야에서 노벨상을 받은 유일한 사람입니다.
첫 노벨상은 남편 피에르 퀴리(Pierre Curie)와 함께 받았고, 두 사람은 노벨상을 받은 첫 부부가 되었습니다. 퀴리 집안은 모두 다섯 개의 노벨상을 받았습니다.
1906년에는 파리 대학교(Université de Paris)의 첫 여성 교수가 되었습니다.
"""
ALLOWED_NODES = ["Person", "Country", "Organization"]
ALLOWED_RELATIONSHIPS = ["NATIONALITY", "LOCATED_IN", "WORKED_AT", "SPOUSE"]
BOOK_QUESTIONS = ["Marie Curie가 누구야?", "Marie Curie가 태어난 곳은?", "Marie Curie의 출신은?"]

llm = get_groq_llm(temperature=0)


def section(title: str):
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def build_graph(text: str, nodes, relationships) -> NetworkxEntityGraph:
    """핵심 코드의 3~4번과 같다. 제한 추출을 하고 NetworkX 그래프에 담는다."""
    graph_doc = LLMGraphTransformer(
        llm=llm, allowed_nodes=nodes, allowed_relationships=relationships, ignore_tool_usage=True
    ).convert_to_graph_documents([Document(page_content=text)])[0]
    graph = NetworkxEntityGraph()
    for node in graph_doc.nodes:
        graph.add_node(node.id)
        print(f"   ({node.type}) {node.id}")
    for rel in graph_doc.relationships:
        graph._graph.add_edge(rel.source.id, rel.target.id, relation=rel.type)
        print(f"   {rel.source.id} -[{rel.type}]-> {rel.target.id}")
    return graph


def name_in(graph, korean: str, english: str) -> str:
    """두 표기 가운데 그래프에 노드로 있는 쪽을 고른다. 추출 결과가 실행마다 달라도 질문이 근거를 찾게 한다."""
    return english if graph._graph.has_node(english) else korean


def ask(graph, question: str, verbose: bool = True):
    print(f"\n질문: {question}")
    chain = GraphQAChain.from_llm(llm=llm, graph=graph, verbose=verbose)
    print(f"답변: {chain.invoke({'query': question})['result']}")


section("준비. 핵심 코드와 같은 그래프 만들기")
graph = build_graph(TEXT, ALLOWED_NODES, ALLOWED_RELATIONSHIPS)
marie = name_in(graph, "마리 퀴리", "Marie Curie")
other = "마리 퀴리" if marie == "Marie Curie" else "Marie Curie"
print(f"그래프에 있는 표기: {marie!r}, 없는 표기: {other!r}")

section("확인. 그래프 안을 조회 함수로 직접 보기")
print("graph.get_triples(): 그래프의 모든 (출발, 도착, 관계)")
for triple in graph.get_triples():
    print("  ", triple)
print("graph.get_entity_knowledge(이름): 그 이름에서 나가는 관계. 체인이 근거를 가져올 때 쓰는 함수다")
leaf = next((n for n in graph._graph.nodes if graph._graph.out_degree(n) == 0), marie)  # 나가는 관계가 없는 노드
for name in [marie, other, marie.replace(" ", ""), leaf]:
    print(f"   {name!r} → {graph.get_entity_knowledge(name)}")

section("다시. 그래프에 있는 표기로 책의 질문 다시 묻기")
for question in BOOK_QUESTIONS:
    ask(graph, question.replace("Marie Curie", marie))

section("실험 1. 그래프에 없는 표기로 묻기, 그리고 verbose 끄기")
question = BOOK_QUESTIONS[1].replace("Marie Curie", other)
print("(1) verbose=True")
ask(graph, question)
print("\n(2) verbose=False, 같은 질문")
ask(graph, question, verbose=False)

section("실험 2. 허용 목록에 태어난 해 더하기 (Year, BORN_IN_YEAR)")
graph_with_year = build_graph(TEXT, ALLOWED_NODES + ["Year"], ALLOWED_RELATIONSHIPS + ["BORN_IN_YEAR"])
ask(graph_with_year, f"{name_in(graph_with_year, '마리 퀴리', 'Marie Curie')}는 몇 년에 태어났어?")

section("실험 3. 허용 목록에서 LOCATED_IN 빼기")
build_graph(TEXT, ALLOWED_NODES, [r for r in ALLOWED_RELATIONSHIPS if r != "LOCATED_IN"])

section("실험 4. 글에서 한글 이름을 지우고 영어 표기만 남기기")
english_text = (
    TEXT.replace("마리 퀴리(Marie Curie)", "Marie Curie")
    .replace("피에르 퀴리(Pierre Curie)", "Pierre Curie")
    .replace("파리 대학교(Université de Paris)", "Université de Paris")
)
english_graph = build_graph(english_text, ALLOWED_NODES, ALLOWED_RELATIONSHIPS)
ask(english_graph, BOOK_QUESTIONS[0])
ask(english_graph, BOOK_QUESTIONS[1])

section("실험 5. 관계의 반대쪽 사람으로 묻기")
print("준비에서 만든 그래프의 SPOUSE 관계:", [t for t in graph.get_triples() if t[2] == "SPOUSE"])
ask(graph, f"{name_in(graph, '피에르 퀴리', 'Pierre Curie')}가 누구야?")
