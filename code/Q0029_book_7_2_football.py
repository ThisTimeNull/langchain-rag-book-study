"""
Q0029 · 책 7.2 예제를 그대로 따라 하면? (축구 데이터를 Neo4j에 넣고 GraphCypherQAChain으로 묻기)

    1. Neo4j에 연결한다                 (책 셀 2)
    2. 축구 데이터를 넣는다              (책 7.2.1)
    3. 스키마를 읽는다                  (책 셀 3)
    4. GraphCypherQAChain을 만든다      (책 셀 4)
    5. 질문한다                         (책 셀 4~6)

실행: .venv/bin/python code/Q0029_book_7_2_football.py
기록: logs/runs/Q0029.txt
실험: code/experiments/Q0029_experiments.py (책에 없는 확인과 실험)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_neo4j import GraphCypherQAChain

from config.settings import get_groq_llm, get_neo4j_graph

# 책 7.2.1의 데이터 생성 Cypher 그대로다.
#   UNWIND 목록 AS 변수   목록의 값마다 아래 줄들을 한 번씩 되풀이한다 (파이썬의 for)
#   CREATE (t:Team {...})  Team 라벨과 Name 속성을 가진 노드를 만든다
#   WITH t                다음 줄로 넘길 변수를 고른다
# 팀 UNWIND 안에 선수 UNWIND가 있어서 팀 30개마다 선수 29명과 급여 29개를 새로 만든다 (30 × 29 = 870)
CREATE_FOOTBALL = """
UNWIND ['Real Madrid', 'Barcelona', 'Bayern Munich', 'Paris Saint-Germain', 'Manchester United',
        'Chelsea', 'Juventus', 'AC Milan', 'Arsenal', 'Liverpool', 'Tottenham Hotspur', 'Atletico Madrid',
        'Borussia Dortmund', 'Inter Milan', 'Lyon', 'Roma', 'Manchester City', 'Bayer Leverkusen', 'Sevilla',
        'Napoli', 'RB Leipzig', 'Benfica', 'Porto', 'Ajax', 'Shakhtar Donetsk', 'Zenit Saint Petersburg',
        'Olympique Marseille', 'Valencia', 'Everton', 'Wolverhampton Wanderers'] AS teamName
CREATE (t:Team {Name: teamName})
WITH t
UNWIND ['Karim Benzema', 'Lionel Messi', 'Robert Lewandowski', 'Kylian Mbappé', 'Cristiano Ronaldo',
        'Neymar', 'Sergio Ramos', 'Mohamed Salah', 'Eden Hazard', 'Gerard Piqué', 'Luka Modric',
        'Virgil van Dijk', 'Kevin De Bruyne', 'Harry Kane', 'Raheem Sterling', 'Gareth Bale', 'Paul Pogba',
        'Sadio Mané', 'Thiago Silva', 'Marco Verratti', 'Ciro Immobile', 'Jan Oblak', 'Hugo Lloris',
        'Son Heung-min', 'Zlatan Ibrahimović', 'Erling Haaland', 'Phil Foden', 'Frenkie de Jong',
        'Joshua Kimmich'] AS playerName
CREATE (p:Player {Name: playerName})
CREATE (p)-[:Part_of]->(t)
WITH p
CREATE (w:Wage {Euro: 50000 + (rand() * 100000)})
CREATE (p)-[:Paid]->(w)
"""

# 1. Neo4j에 연결한다
# 책: graph = Neo4jGraph(url="bolt://localhost:7687", username="neo4j", password="...")
graph = get_neo4j_graph()  # 접속 정보를 .env에서 읽어 같은 Neo4jGraph를 만든다

# 2. 축구 데이터를 넣는다
# 책: Neo4j 브라우저에 Cypher를 붙여 넣는다.
# 급여가 rand()로 정해져서 다시 넣으면 값이 바뀐다. 그래서 데이터가 없을 때만 넣는다.
if graph.query("MATCH (t:Team) RETURN count(t) AS count")[0]["count"] == 0:
    graph.query(CREATE_FOOTBALL)
print("2. 노드 수:", graph.query("MATCH (n:Team|Player|Wage) RETURN labels(n)[0] AS label, count(*) AS count"))

# 3. 스키마를 읽는다. 스키마에는 노드, 속성, 관계의 종류만 있고 선수 이름 같은 값은 없다
graph.refresh_schema()
# 책: print(graph.schema)
print("3. 스키마 (다른 실습의 라벨도 함께 나온다)")
print(graph.schema)

# 4. GraphCypherQAChain을 만든다
# 책: llm = ChatOpenAI(model="gpt-4o", temperature=0)
llm = get_groq_llm(temperature=0)
# 체인은 ① LLM이 스키마를 보고 질문을 Cypher로 바꾸고 ② 그 Cypher를 Neo4j에서 실행해 ③ 결과를 돌려준다.
chain = GraphCypherQAChain.from_llm(
    graph=graph,
    llm=llm,
    verbose=True,                   # LLM이 쓴 Cypher를 보여 준다
    return_direct=True,             # Cypher 실행 결과를 그대로 돌려준다. False면 LLM이 문장으로 다시 쓴다
    allow_dangerous_requests=True,  # LLM이 쓴 Cypher를 실행해도 된다는 동의. 없으면 체인이 만들어지지 않는다
    include_types=["Team", "Player", "Wage", "Part_of", "Paid"],  # 책에 없는 옵션. 다른 실습의 라벨을 스키마에서 뺀다
)

# 5. 질문한다
for question in [
    "Manchester United에 소속된 모든 선수를 알려줘",
    "Manchester United 선수 한 명과 급여를 알려줘",
    "Manchester United에 소속된 선수 한 명과 그 선수의 급여를 알려줘",
]:
    print(f"\n5. 질문: {question}")
    # 책: response = chain.invoke({"query": question})
    response = chain.invoke({"query": question})
    rows = response["result"]  # 앞의 top_k줄(기본 10)만 들어 있다
    print(f"결과 {len(rows)}줄")
    for row in rows:
        print("  ", row)
