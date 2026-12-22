"""
Q0027 실험 · 이름의 글자, 거리, 방향을 바꿔 다시 묻기

그래프가 메모리에만 있어서 이 파일도 추출부터 다시 한다. 추출 결과는 실행마다 조금 다를 수 있다.

    실험 1  노드 이름과 다른 표기로 묻기
    실험 2  두 칸을 가야 답이 나오는 질문
    실험 3  관계를 (출발, 관계, 도착) 세 값으로 주고 다시 추출하기

실행: .venv/bin/python code/experiments/Q0027_experiments.py
기록: logs/runs/Q0027-experiments.txt (python record_run.py Q0027 --experiments)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from langchain_community.chains.graph_qa.base import GraphQAChain
from langchain_community.graphs.networkx_graph import NetworkxEntityGraph
from langchain_core.documents import Document
from langchain_neo4j import LLMGraphTransformer

from config.settings import DATA_DIR, get_groq_llm

ALLOWED_NODES = ["Company", "Person", "Brand", "Model", "Place"]
ALLOWED_RELATIONSHIPS = ["FOUNDED", "LOCATED_IN", "ACQUIRED", "HAS_BRAND", "RELEASED", "PARTNERED_WITH"]
# 실험 3에서 쓴다. 창립 관계를 회사에서 사람으로 나가게 했다.
DIRECTED_RELATIONSHIPS = [
    ("Company", "FOUNDED_BY", "Person"),
    ("Company", "LOCATED_IN", "Place"),
    ("Company", "ACQUIRED", "Company"),
    ("Company", "HAS_BRAND", "Brand"),
    ("Company", "RELEASED", "Model"),
    ("Brand", "RELEASED", "Model"),
    ("Company", "PARTNERED_WITH", "Company"),
]

llm = get_groq_llm()
lines = (DATA_DIR / "hyundai" / "company.md").read_text(encoding="utf-8").splitlines()
doc = Document(page_content="\n".join(line for line in lines if not line.startswith("출처:")).strip())


def section(title: str):
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def build_chain(relationships) -> GraphQAChain:
    """핵심 코드의 3~5번과 같다. 제한 추출을 하고 그래프에 담아 체인을 만든다."""
    graph_doc = LLMGraphTransformer(
        llm=llm, allowed_nodes=ALLOWED_NODES, allowed_relationships=relationships, ignore_tool_usage=True
    ).convert_to_graph_documents([doc])[0]
    graph = NetworkxEntityGraph()
    for node in graph_doc.nodes:
        graph.add_node(node.id)
    for rel in graph_doc.relationships:
        graph._graph.add_edge(rel.source.id, rel.target.id, relation=rel.type)
        print(f"   {rel.source.id} -[{rel.type}]-> {rel.target.id}")
    return GraphQAChain.from_llm(llm=llm, graph=graph, verbose=True)


def ask(chain, question: str):
    print(f"\n질문: {question}")
    print(f"답변: {chain.invoke({'query': question})['result']}")


section("준비. 핵심 코드와 같은 그래프 만들기")
chain = build_chain(ALLOWED_RELATIONSHIPS)

section("실험 1. 노드 이름과 다른 표기로 묻기")
ask(chain, "현대차는 어떤 회사인가요?")

section("실험 2. 두 칸을 가야 답이 나오는 질문")
ask(chain, "현대자동차의 브랜드가 내놓은 모델은 무엇인가요?")

section("실험 3. 관계를 (출발, 관계, 도착) 세 값으로 주고 다시 추출하기")
directed_chain = build_chain(DIRECTED_RELATIONSHIPS)
ask(directed_chain, "현대자동차를 창립한 사람은 누구인가요?")
