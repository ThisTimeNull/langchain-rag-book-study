"""
Q0029 실험 · 책 7.2에 없는 확인과 실험

먼저 code/Q0029_book_7_2_football.py를 실행해 축구 데이터를 넣어 둔다.

    확인    Cypher를 직접 써서 데이터 세기
    실험 1  top_k=30으로 '모든 선수' 다시 묻기
    실험 2  return_direct=False로 문장 답 받기
    실험 3  선수 수를 세는 질문
    실험 4  팀 이름을 한글로 묻기
    실험 5  같은 이름의 노드가 30개인 선수의 급여 묻기
    실험 6  include_types 없이 전체 스키마로 묻기

실행: .venv/bin/python code/experiments/Q0029_experiments.py
기록: logs/runs/Q0029-experiments.txt (python record_run.py Q0029 --experiments)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from langchain_neo4j import GraphCypherQAChain

from config.settings import get_groq_llm, get_neo4j_graph

graph = get_neo4j_graph()
llm = get_groq_llm(temperature=0)


def section(title: str):
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def ask(question: str, **options):
    """핵심 코드와 같은 체인으로 묻는다. 실험마다 바꿀 옵션만 넘긴다."""
    chain = GraphCypherQAChain.from_llm(**{
        "graph": graph, "llm": llm, "verbose": True, "return_direct": True, "allow_dangerous_requests": True,
        "include_types": ["Team", "Player", "Wage", "Part_of", "Paid"], **options,
    })
    print(f"\n질문: {question}")
    result = chain.invoke({"query": question})["result"]
    if isinstance(result, str):  # return_direct=False면 LLM이 쓴 문장이다
        print(f"답변: {result}")
        return
    print(f"결과 {len(result)}줄")
    for row in result:
        print("  ", row)


section("확인. Cypher를 직접 써서 데이터 세기")
checks = {
    "Manchester United의 선수 수":
        "MATCH (p:Player)-[:Part_of]->(t:Team {Name: 'Manchester United'}) RETURN count(p) AS players",
    "이름이 Son Heung-min인 Player 노드 수":
        "MATCH (p:Player {Name: 'Son Heung-min'}) RETURN count(p) AS nodes",
    "Son Heung-min 노드 세 개가 속한 팀과 급여":
        "MATCH (w:Wage)<-[:Paid]-(p:Player {Name: 'Son Heung-min'})-[:Part_of]->(t:Team) "
        "RETURN t.Name AS team, round(w.Euro) AS euro LIMIT 3",
}
for title, cypher in checks.items():
    print(f"{title}: {graph.query(cypher)}")

section("실험 1. top_k=30으로 '모든 선수' 다시 묻기")
ask("Manchester United에 소속된 모든 선수를 알려줘", top_k=30)

section("실험 2. return_direct=False로 문장 답 받기")
ask("Manchester United 선수 한 명과 급여를 알려줘", return_direct=False)

section("실험 3. 선수 수를 세는 질문")
ask("Manchester United 선수는 모두 몇 명이야?")

section("실험 4. 팀 이름을 한글로 묻기")
ask("맨체스터 유나이티드에 소속된 모든 선수를 알려줘")

section("실험 5. 같은 이름의 노드가 30개인 선수의 급여 묻기")
ask("Son Heung-min의 급여는 얼마야?")

section("실험 6. include_types 없이 전체 스키마로 묻기")
ask("Manchester United에 소속된 모든 선수를 알려줘", include_types=[])
