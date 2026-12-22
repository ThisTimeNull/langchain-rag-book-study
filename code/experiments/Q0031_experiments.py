"""
Q0031 실험 · 책 7.4에 없는 확인과 실험

먼저 code/Q0031_book_7_4_movie.py를 실행해 영화 데이터를 넣어 둔다.

    확인    데이터의 모양 세기
    실험 1  프롬프트에 한 줄을 더해 이름을 번역하지 않게 하기
    실험 2  배우 수를 세는 질문
    실험 3  제목을 줄여 묻기
    실험 4  제목 후보를 먼저 찾아 질문에 붙이기
    실험 5  두 칸을 가는 질문
    실험 6  같은 데이터를 MERGE로 만들어 견주기

실행: .venv/bin/python code/experiments/Q0031_experiments.py
기록: logs/runs/Q0031-experiments.txt (python record_run.py Q0031 --experiments)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from langchain_core.prompts import PromptTemplate
from langchain_neo4j import GraphCypherQAChain
from langchain_neo4j.chains.graph_qa.prompts import CYPHER_GENERATION_PROMPT

from config.settings import get_groq_llm, get_neo4j_graph

graph = get_neo4j_graph()
llm = get_groq_llm(temperature=0)


def section(title: str):
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def make_chain(include_types=("Movie", "Actor", "ACTED_IN"), **options):
    """핵심 코드와 같은 체인을 만든다. 실험마다 바꿀 옵션만 넘긴다."""
    return GraphCypherQAChain.from_llm(
        llm, graph=graph, verbose=True, return_direct=True, allow_dangerous_requests=True,
        include_types=list(include_types), **options,
    )


def ask(chain, question: str):
    print(f"\n질문: {question}")
    rows = chain.invoke({"query": question})["result"]
    print(f"결과 {len(rows)}줄")
    for row in rows:
        print("  ", row)
    return rows


chain = make_chain()

# 체인의 기본 프롬프트에서 'Note:' 줄 앞에 한 줄을 끼워 넣는다. 프롬프트가 영어라서 영어로 적는다.
# 뜻: 사람 이름과 제목은 질문에 적힌 글자 그대로 쓴다. 번역하거나 로마자로 바꾸지 않는다.
KEEP_NAMES_RULE = "Use names and titles exactly as they are written in the question. Do not translate or romanize them.\n"
keep_names_prompt = PromptTemplate(
    input_variables=CYPHER_GENERATION_PROMPT.input_variables,
    template=CYPHER_GENERATION_PROMPT.template.replace("Note:", KEEP_NAMES_RULE + "Note:", 1),
)

# --- 확인 --------------------------------------------------------------------
section("확인. 데이터의 모양 세기")
checks = {
    "노드와 관계 수": "MATCH (a:Actor)-[r:ACTED_IN]->(m:Movie) "
                "RETURN count(DISTINCT m) AS movies, count(DISTINCT a) AS actors, count(r) AS relationships",
    "서로 다른 배우 이름 수": "MATCH (a:Actor) RETURN count(DISTINCT a.Name) AS names",
    "이름이 '조니 뎁'인 노드 수": "MATCH (a:Actor {Name: '조니 뎁'}) RETURN count(a) AS nodes",
    "이름이 가장 많이 겹치는 배우": "MATCH (a:Actor) RETURN a.Name AS name, count(*) AS nodes ORDER BY nodes DESC LIMIT 2",
}
for title, cypher in checks.items():
    print(f"{title}: {graph.query(cypher)}")

# --- 실험 1 ------------------------------------------------------------------
section("실험 1. 프롬프트에 한 줄을 더해 이름을 번역하지 않게 하기")
print("체인의 기본 프롬프트:\n")
print("  | " + CYPHER_GENERATION_PROMPT.template.replace("\n", "\n  | "))
print(f"\n'Note:' 줄 앞에 더한 한 줄: {KEEP_NAMES_RULE.strip()}")
ask(make_chain(cypher_prompt=keep_names_prompt), "조니 뎁이 출연한 영화는?")

# --- 실험 2 ------------------------------------------------------------------
section("실험 2. 배우 수를 세는 질문")
ask(chain, "어벤져스: 엔드게임에 출연한 배우는 모두 몇 명인가요?")
print("직접 세면:", graph.query(
    "MATCH (a:Actor)-[:ACTED_IN]->(:Movie {Name: '어벤져스: 엔드게임'}) "
    "RETURN count(a) AS nodes, count(DISTINCT a.Name) AS names"
))

# --- 실험 3 ------------------------------------------------------------------
section("실험 3. 제목을 줄여 묻기")
ask(chain, "엔드게임에 출연한 배우는 누구인가요?")

# --- 실험 4 ------------------------------------------------------------------
section("실험 4. 제목 후보를 먼저 찾아 질문에 붙이기")
# LLM에게 묻기 전에 데이터에서 실제 제목을 찾는다. 여기서는 낱말 하나를 CONTAINS(부분 일치)로 찾는다.
titles = [row["name"] for row in graph.query(
    "MATCH (m:Movie) WHERE m.Name CONTAINS $keyword RETURN m.Name AS name", params={"keyword": "엔드게임"}
)]
print(f"'엔드게임'이 들어간 영화 제목: {titles}")
ask(chain, f"엔드게임에 출연한 배우는 누구인가요? (데이터에 있는 영화 제목: {', '.join(titles)})")

# --- 실험 5 ------------------------------------------------------------------
section("실험 5. 두 칸을 가는 질문 (배우 → 영화 → 다른 배우)")
# 이름이 번역되면 두 칸을 갔는지 볼 수 없어서 실험 1의 프롬프트를 함께 쓴다. 28줄을 다 보려고 top_k를 늘린다.
ask(make_chain(cypher_prompt=keep_names_prompt, top_k=30), "조니 뎁과 같은 영화에 출연한 다른 배우는 누구인가요?")

# --- 실험 6 ------------------------------------------------------------------
section("실험 6. 같은 데이터를 MERGE로 만들어 견주기")
# MERGE는 같은 노드가 있으면 그것을 쓰고, 없을 때만 만든다. 실험용 라벨에 만들고 끝나면 지운다.
graph.query("MATCH (n:MergedMovie|MergedActor) DETACH DELETE n")
graph.query(
    """
    UNWIND $movies AS movieName
    MERGE (m:MergedMovie {Name: movieName})
    WITH m
    UNWIND $actors AS actorName
    MERGE (a:MergedActor {Name: actorName})
    MERGE (a)-[:ACTED_IN]->(m)
    """,
    params={
        "movies": [row["name"] for row in graph.query("MATCH (m:Movie) RETURN m.Name AS name")],
        "actors": [row["name"] for row in graph.query("MATCH (a:Actor) RETURN DISTINCT a.Name AS name")],
    },
)
graph.refresh_schema()
print("MERGE로 만든 데이터:", graph.query(
    "MATCH (a:MergedActor)-[r:ACTED_IN]->(m:MergedMovie) "
    "RETURN count(DISTINCT m) AS movies, count(DISTINCT a) AS actors, count(r) AS relationships"
))
question = "이 데이터에 배우는 모두 몇 명인가요?"
print("\n① CREATE로 만든 데이터 (책)")
ask(chain, question)
print("\n② MERGE로 만든 데이터")
ask(make_chain(include_types=("MergedMovie", "MergedActor", "ACTED_IN")), question)
graph.query("MATCH (n:MergedMovie|MergedActor) DETACH DELETE n")
graph.refresh_schema()
print("\n실험용 MergedMovie, MergedActor 노드를 지웠다")
