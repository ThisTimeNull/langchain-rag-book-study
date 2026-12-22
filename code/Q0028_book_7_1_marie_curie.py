"""
Q0028 · 책 7.1 예제를 그대로 따라 하면? (마리 퀴리 글로 그래프 만들고 묻기)

    1. LLM과 글을 준비한다                        (책 셀 1)
    2. 글을 그래프로 바꾼다 (자유 추출)             (책 셀 2)
    3. 뽑을 종류를 정해 주고 다시 바꾼다 (제한 추출)  (책 셀 3)
    4. NetworkX 그래프에 담는다                   (책 셀 4)
    5. GraphQAChain을 만든다                     (책 셀 5)
    6. 질문한다                                  (책 셀 6~8)

실행: .venv/bin/python code/Q0028_book_7_1_marie_curie.py
기록: logs/runs/Q0028.txt
실험: code/experiments/Q0028_experiments.py (책에 없는 확인과 실험)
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

# 1. LLM과 글을 준비한다
# 책: llm = ChatOpenAI(model="gpt-4o", temperature=0)
llm = get_groq_llm(temperature=0)
# 책의 마리 퀴리 소개 글과 같은 사실을 담아 새로 쓴 글이다
text = """
마리 퀴리(Marie Curie)는 1867년에 태어난 폴란드 출신의 물리학자이자 화학자이며, 나중에 프랑스 국적을 얻었습니다. 방사능 연구의 길을 연 사람입니다.
노벨상을 받은 첫 여성이고, 노벨상을 두 번 받은 첫 사람이며, 서로 다른 두 과학 분야에서 노벨상을 받은 유일한 사람입니다.
첫 노벨상은 남편 피에르 퀴리(Pierre Curie)와 함께 받았고, 두 사람은 노벨상을 받은 첫 부부가 되었습니다. 퀴리 집안은 모두 다섯 개의 노벨상을 받았습니다.
1906년에는 파리 대학교(Université de Paris)의 첫 여성 교수가 되었습니다.
"""

# 2. 글을 그래프로 바꾼다 (자유 추출). 노드 종류와 관계 이름을 LLM이 정한다
documents = [Document(page_content=text)]  # Document는 글(page_content)과 부가 정보(metadata)를 담는 랭체인 클래스
# 책: llm_transformer = LLMGraphTransformer(llm=llm)
# ignore_tool_usage=True: Groq 모델은 구조화 출력 요청에 오류를 내서, 프롬프트로 JSON을 쓰게 한다
llm_transformer = LLMGraphTransformer(llm=llm, ignore_tool_usage=True)
graph_documents = llm_transformer.convert_to_graph_documents(documents)
print("2. 자유 추출")
for node in graph_documents[0].nodes:
    print(f"   ({node.type}) {node.id}")
for rel in graph_documents[0].relationships:
    print(f"   {rel.source.id} -[{rel.type}]-> {rel.target.id}")

# 3. 뽑을 종류를 정해 주고 다시 바꾼다 (제한 추출). LLM은 이 목록 안에서만 뽑는다
llm_transformer_filtered = LLMGraphTransformer(
    llm=llm,
    allowed_nodes=["Person", "Country", "Organization"],
    allowed_relationships=["NATIONALITY", "LOCATED_IN", "WORKED_AT", "SPOUSE"],
    ignore_tool_usage=True,
)
graph_documents_filtered = llm_transformer_filtered.convert_to_graph_documents(documents)
print("\n3. 제한 추출")
for node in graph_documents_filtered[0].nodes:
    print(f"   ({node.type}) {node.id}")
for rel in graph_documents_filtered[0].relationships:
    print(f"   {rel.source.id} -[{rel.type}]-> {rel.target.id}")

# 4. NetworkX 그래프에 담는다. 노드는 이름만 들어가고 종류(Person 등)는 버린다
graph = NetworkxEntityGraph()  # 메모리 안의 빈 그래프
for node in graph_documents_filtered[0].nodes:
    graph.add_node(node.id)
for edge in graph_documents_filtered[0].relationships:
    graph._graph.add_edge(
        edge.source.id,      # 관계가 나가는 쪽
        edge.target.id,      # 관계가 들어오는 쪽
        relation=edge.type,  # 관계의 종류
    )
print(f"\n4. 그래프: 노드 {graph.get_number_of_nodes()}개, 간선 {graph._graph.number_of_edges()}개")

# 5. GraphQAChain을 만든다
# 체인은 ① LLM으로 질문에서 이름을 뽑고 ② 그래프에서 그 이름에서 나가는 관계를 가져와 ③ LLM으로 답을 쓴다.
chain = GraphQAChain.from_llm(
    llm=llm,
    graph=graph,
    verbose=True,  # 뽑은 이름(Entities Extracted)과 가져온 근거(Full Context)를 보여 준다
)

# 6. 질문한다. 책과 같이 영어 이름으로 묻는다
for question in ["Marie Curie가 누구야?", "Marie Curie가 태어난 곳은?", "Marie Curie의 출신은?"]:
    print(f"\n6. 질문: {question}")
    # 책: chain.invoke(question)
    result = chain.invoke({"query": question})
    print(f"답변: {result['result']}")
