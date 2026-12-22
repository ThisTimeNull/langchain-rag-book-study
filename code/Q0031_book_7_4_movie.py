"""
Q0031 · 책 7.4 예제를 그대로 따라 하면? (영화 데이터를 Neo4j에 넣고 한글 이름으로 묻기)

    1. Neo4j에 연결한다                 (책 셀 2~3)
    2. 영화 데이터를 넣는다              (책 7.4.1)
    3. GraphCypherQAChain을 만든다      (책 셀 3)
    4. 질문한다                         (책 셀 3, 셀 4)

실행: .venv/bin/python code/Q0031_book_7_4_movie.py
기록: logs/runs/Q0031.txt
실험: code/experiments/Q0031_experiments.py (책에 없는 확인과 실험)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_neo4j import GraphCypherQAChain

from config.settings import get_groq_llm, get_neo4j_graph

MOVIES = [
    "어벤져스: 엔드게임", "타이타닉", "다크 나이트", "스파이더맨: 노 웨이 홈", "아바타",
    "쥬라기 월드", "라이온 킹", "겨울왕국 II", "인셉션", "블랙 팬서", "아이언맨",
    "어벤져스", "스타워즈: 깨어난 포스", "호빗: 뜻밖의 여정", "가디언즈 오브 갤럭시",
    "라이온 킹(1994)", "스타워즈: 마지막 제다이", "해리 포터와 죽음의 성물", "캐리비안의 해적",
    "스파이더맨 2", "닥터 스트레인지", "슈렉 2", "헝거게임: 캣칭 파이어", "겨울왕국", "쥬만지: 새로운 세계",
    "토이 스토리 4", "트랜스포머: 최후의 기사", "인크레더블", "니모를 찾아서", "매트릭스",
]
ACTORS = [
    "로버트 다우니 주니어", "레오나르도 디카프리오", "크리스티안 베일", "톰 홀랜드", "샘 워딩턴",
    "크리스 프랫", "도날드 글로버", "이디나 멘젤", "레오나르도 디카프리오", "채드윅 보스만", "크리스 헴스워스",
    "스칼렛 조핸슨", "크리스 에반스", "마크 러팔로", "톰 히들스턴", "젠다야", "라이언 레이놀즈", "엠마 스톤",
    "키아누 리브스", "해리슨 포드", "조니 뎁", "윌 스미스", "잭 블랙", "케이트 윈슬렛", "안젤리나 졸리",
    "맷 데이먼", "드웨인 존슨", "브래드 피트", "에디 머피", "모건 프리먼",
]

# 1. Neo4j에 연결한다
# 책: graph = Neo4jGraph(url=neo4j_url, username=neo4j_username, password=neo4j_password)
graph = get_neo4j_graph()  # 접속 정보를 .env에서 읽어 같은 Neo4jGraph를 만든다

# 2. 영화 데이터를 넣는다
# 책: Neo4j 브라우저에 Cypher를 붙여 넣는다. 영화와 배우 목록을 Cypher 안에 적는다.
graph.query("MATCH (n:Movie|Actor) DETACH DELETE n")  # 다시 실행해도 데이터가 겹치지 않게 먼저 지운다
graph.query(
    """
    UNWIND $movies AS movieName
    CREATE (m:Movie {Name: movieName})
    WITH m
    UNWIND $actors AS actorName
    CREATE (a:Actor {Name: actorName})
    CREATE (a)-[:ACTED_IN]->(m)
    """,
    params={"movies": MOVIES, "actors": ACTORS},
)
graph.refresh_schema()  # 방금 넣은 Movie, Actor를 스키마에 반영한다
# 영화 UNWIND 안에 배우 UNWIND가 있어서 영화 30편마다 배우 노드 30개를 새로 만든다 (30 × 30 = 900)
print("노드 수:", graph.query("MATCH (n:Movie|Actor) RETURN labels(n)[0] AS label, count(*) AS count"))

# 3. GraphCypherQAChain을 만든다
# 책: llm = ChatOpenAI(model_name="gpt-4o", temperature=0)
llm = get_groq_llm(temperature=0)
# 책: qa_chain = GraphCypherQAChain.from_llm(llm, graph=graph, verbose=True, return_direct=True, allow_dangerous_requests=True)
chain = GraphCypherQAChain.from_llm(
    llm,
    graph=graph,
    verbose=True,                   # LLM이 쓴 Cypher를 보여 준다
    return_direct=True,             # Cypher 실행 결과를 그대로 돌려준다
    allow_dangerous_requests=True,  # LLM이 쓴 Cypher를 실행해도 된다는 동의
    include_types=["Movie", "Actor", "ACTED_IN"],  # 책에 없는 옵션. 다른 실습의 라벨을 스키마에서 뺀다
)

# 4. 질문한다
for question in ["어벤져스: 엔드게임의 배우는 누구인가요?", "조니 뎁이 출연한 영화는?"]:
    print(f"\n질문: {question}")
    # 책: response = qa_chain.invoke({"query": user_question})
    response = chain.invoke({"query": question})
    rows = response["result"]  # 앞의 top_k줄(기본 10)만 들어 있다
    print(f"결과 {len(rows)}줄")
    for row in rows:
        print("  ", row)
