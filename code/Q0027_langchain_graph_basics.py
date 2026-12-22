"""
Q0027 · 랭체인에서 그래프를 쓰려면? (LLMGraphTransformer로 글에서 그래프 뽑기, NetworkX에 담기, GraphQAChain으로 묻기)

책 7.1의 흐름을 5장에서 쓰던 현대자동차 회사 개요(company.md)로 돌린다. 책의 글 그대로는 Q0028에 있다.

    1. 글을 Document 하나로 만든다
    2. 글에서 노드와 관계를 뽑는다 (자유 추출)
    3. 뽑을 종류를 정해 주고 다시 뽑는다 (제한 추출)
    4. NetworkX 그래프에 담는다
    5. GraphQAChain으로 묻는다

실행: .venv/bin/python code/Q0027_langchain_graph_basics.py
기록: logs/runs/Q0027.txt
실험: code/experiments/Q0027_experiments.py (이름의 글자, 거리, 방향을 바꿔 다시 묻기)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_community.chains.graph_qa.base import GraphQAChain
from langchain_community.graphs.networkx_graph import NetworkxEntityGraph
from langchain_core.documents import Document
from langchain_neo4j import LLMGraphTransformer

from config.settings import DATA_DIR, get_groq_llm

llm = get_groq_llm()

# 1. 글을 Document 하나로 만든다. 출처 줄은 추출 대상이 아니라서 뺀다
lines = (DATA_DIR / "hyundai" / "company.md").read_text(encoding="utf-8").splitlines()
doc = Document(page_content="\n".join(line for line in lines if not line.startswith("출처:")).strip())
print(f"1. 글 {len(doc.page_content)}자\n{doc.page_content}")

# 2. 자유 추출. 노드와 관계의 종류를 LLM이 정한다
# ignore_tool_usage=True: Groq 모델은 구조화 출력 요청에 오류를 내서, 프롬프트로 JSON을 쓰게 한다
free = LLMGraphTransformer(llm=llm, ignore_tool_usage=True).convert_to_graph_documents([doc])[0]
print(f"\n2. 자유 추출: 노드 {len(free.nodes)}개, 관계 {len(free.relationships)}개")
for node in free.nodes:
    print(f"   ({node.type}) {node.id}")
for rel in free.relationships:
    print(f"   {rel.source.id} -[{rel.type}]-> {rel.target.id}")

# 3. 제한 추출. 쓸 수 있는 노드 종류와 관계 이름을 목록으로 준다
filtered = LLMGraphTransformer(
    llm=llm,
    allowed_nodes=["Company", "Person", "Brand", "Model", "Place"],
    allowed_relationships=["FOUNDED", "LOCATED_IN", "ACQUIRED", "HAS_BRAND", "RELEASED", "PARTNERED_WITH"],
    ignore_tool_usage=True,
).convert_to_graph_documents([doc])[0]
print(f"\n3. 제한 추출: 노드 {len(filtered.nodes)}개, 관계 {len(filtered.relationships)}개")
for node in filtered.nodes:
    print(f"   ({node.type}) {node.id}")
for rel in filtered.relationships:
    print(f"   {rel.source.id} -[{rel.type}]-> {rel.target.id}")

# 4. NetworkX 그래프(메모리 안의 그래프)에 담는다. 관계 종류는 간선의 relation 속성에 적는다
graph = NetworkxEntityGraph()
for node in filtered.nodes:
    graph.add_node(node.id)
for rel in filtered.relationships:
    graph._graph.add_edge(rel.source.id, rel.target.id, relation=rel.type)
print(f"\n4. 그래프: 노드 {graph._graph.number_of_nodes()}개, 간선 {graph._graph.number_of_edges()}개")

# 5. GraphQAChain으로 묻는다
# 체인은 ① LLM으로 질문에서 이름을 뽑고 ② 그래프에서 그 이름에서 나가는 관계를 가져와 ③ LLM으로 답을 쓴다.
chain = GraphQAChain.from_llm(llm=llm, graph=graph, verbose=True)  # verbose: 뽑은 이름과 가져온 근거를 보여 준다
for question in [
    "현대자동차는 어떤 회사인가요?",
    "현대자동차는 언제 창립했나요?",          # 제한 추출에서 빠진 정보를 묻는다
    "현대자동차를 창립한 사람은 누구인가요?",  # 관계의 방향 때문에 갈리는 질문
    "정주영은 무엇을 창립했나요?",            # 같은 사실을 반대쪽 이름에서 묻는다
]:
    print(f"\n5. 질문: {question}")
    result = chain.invoke({"query": question})
    print(f"답변: {result['result']}")
