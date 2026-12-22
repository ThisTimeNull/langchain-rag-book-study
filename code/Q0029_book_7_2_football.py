"""
Q0029 · 책 7.2 예제를 그대로 따라 하면? (축구 데이터를 Neo4j에 넣고 GraphCypherQAChain으로 묻기, 셀 순서대로 한 단계씩)

책 7장 2단계. 7.1은 글에서 그래프를 뽑아 메모리에 담았다. 7.2는 방향이 다르다.
그래프는 Cypher로 직접 만들어 Neo4j에 넣고, LLM은 질문을 Cypher로 바꾸는 일만 한다.

    [셀 2]   Neo4j에 연결하기
    [7.2.1]  축구 데이터 넣기 (책은 Neo4j 브라우저에 Cypher를 붙여 넣는다)
    [셀 3]   스키마 읽기
    [확인]   Cypher를 직접 써서 데이터 세어 보기 (책에 없는 단계)
    [셀 4]   GraphCypherQAChain 만들고 첫 질문 하기
    [셀 5~6] 질문 두 개 더
    [실험 1~6] 옵션과 질문을 바꿔 가며 다시 묻기 (책에 없는 단계)

실행: .venv/bin/python code/Q0029_book_7_2_football.py
      .venv/bin/python code/Q0029_book_7_2_football.py --step       # 단계마다 멈춘다. Enter로 넘어간다
      .venv/bin/python code/Q0029_book_7_2_football.py --rebuild    # 축구 데이터를 지우고 다시 넣는다 (급여가 바뀐다)
      .venv/bin/python code/Q0029_book_7_2_football.py "Son Heung-min이 뛰는 팀은 몇 개야?"
      python record_run.py Q0029                                   # 실행하면서 출력 전체를 logs/runs/Q0029.txt에 남긴다
필요: Neo4j 실행(brew services start neo4j), .env의 NEO4J_*와 GROQ_API_KEY

책과 다른 점 (코드 안에서 '책:'으로 표시했다)
  - LLM      책은 gpt-4o, 여기는 Groq 무료 모델
  - 데이터    책은 브라우저(http://localhost:7474)에서 넣고, 여기는 파이썬에서 같은 Cypher를 실행한다
  - 스키마    이 Neo4j에는 예전 실습(Q0010~Q0017) 데이터가 함께 있어서, 체인에는 축구 쪽만 보여 준다
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_neo4j import GraphCypherQAChain

from config.settings import get_groq_llm, get_neo4j_graph

# 이 파일이 만드는 노드 종류(라벨)와 관계 종류. 지울 때와 스키마를 고를 때 쓴다.
FOOTBALL_LABELS = ["Team", "Player", "Wage"]
FOOTBALL_RELATIONSHIPS = ["Part_of", "Paid"]

# 책 7.2.1의 데이터 생성 Cypher와 같은 일을 한다. 줄마다 하는 일은 설명 문서에 풀어 썼다.
#   UNWIND 목록 AS 변수   목록의 값마다 아래 줄들을 한 번씩 되풀이한다 (파이썬의 for)
#   CREATE (t:Team {...})  Team 라벨과 Name 속성을 가진 노드를 만든다
#   WITH t                다음 줄로 넘길 변수를 고른다
# 팀 UNWIND 안에 선수 UNWIND가 들어 있어서, 팀 30개마다 선수 29명을 새로 만든다.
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

# 책과 같은 질문 세 개
BOOK_QUESTIONS = [
    "Manchester United에 소속된 모든 선수를 알려줘",
    "Manchester United 선수 한 명과 급여를 알려줘",
    "Manchester United에 소속된 선수 한 명과 그 선수의 급여를 알려줘",
]

# (이름, 제목, 볼 것, 기본 체인에서 바꿀 옵션, 질문). 책의 질문만 돌릴 때 [셀 6] 뒤에 차례로 실행한다.
EXPERIMENTS = [
    ("실험 1", "top_k=30으로 '모든 선수' 다시 묻기",
     "[셀 4]와 Cypher는 같은데 결과 줄 수가 달라지는지.",
     {"top_k": 30}, BOOK_QUESTIONS[0]),
    ("실험 2", "return_direct=False로 문장 답 받기",
     "Full Context(Cypher 결과)가 보이고, LLM이 그것을 문장으로 다시 쓴다. LLM 호출이 한 번 늘어난다.",
     {"return_direct": False}, BOOK_QUESTIONS[1]),
    ("실험 3", "선수 수를 세는 질문",
     "LLM이 count를 쓰는지. 결과가 한 줄이면 top_k에 잘리지 않는다.",
     {}, "Manchester United 선수는 모두 몇 명이야?"),
    ("실험 4", "팀 이름을 한글로 묻기",
     "Cypher에 들어간 팀 이름. LLM은 스키마만 보므로 데이터에 'Manchester United'라고 적혀 있는지 모른다.",
     {}, "맨체스터 유나이티드에 소속된 모든 선수를 알려줘"),
    ("실험 5", "같은 이름의 노드가 30개인 선수의 급여 묻기",
     "결과가 몇 줄인지, 급여가 줄마다 다른지.",
     {}, "Son Heung-min의 급여는 얼마야?"),
    ("실험 6", "include_types 없이 전체 스키마로 묻기",
     "예전 실습의 라벨(팀, 사람, 서비스)이 섞인 스키마에서도 LLM이 Team, Player를 고르는지.",
     {"include_types": []}, BOOK_QUESTIONS[0]),
]

STEP_MODE = False


def cell(name: str, title: str, watch: str, first: bool = False):
    """단계 제목과 '볼 것'을 출력한다. --step이면 앞 단계 결과를 읽을 시간을 준다."""
    if STEP_MODE and not first:
        input("\n(Enter를 누르면 다음 단계로 넘어갑니다) ")
    print(f"\n{'=' * 70}\n[{name}] {title}\n{'=' * 70}")
    print(f"  볼 것: {watch}\n")


def count_football_nodes(graph) -> dict:
    """라벨별 노드 수를 센다. 아직 없는 라벨은 0으로 둔다."""
    rows = graph.query(
        "MATCH (n) UNWIND labels(n) AS label "
        "WITH label, count(*) AS c WHERE label IN $labels RETURN label, c",
        params={"labels": FOOTBALL_LABELS},
    )
    counts = dict.fromkeys(FOOTBALL_LABELS, 0)
    counts.update({row["label"]: row["c"] for row in rows})
    return counts


def show_rows(rows, limit: int = 10):
    for row in rows[:limit]:
        print(f"    {row}")
    if len(rows) > limit:
        print(f"    … (모두 {len(rows)}줄)")


def show_result(result):
    """return_direct=True면 결과가 줄(딕셔너리)의 리스트이고, False면 LLM이 쓴 문장이다."""
    if isinstance(result, list):
        print(f"\n  결과 {len(result)}줄")
        show_rows(result, limit=30)
    else:
        print(f"\n  답변: {result}")


def main():
    global STEP_MODE
    args = sys.argv[1:]
    STEP_MODE = "--step" in args
    rebuild = "--rebuild" in args
    questions = [a for a in args if not a.startswith("--")] or BOOK_QUESTIONS

    # --- [셀 2] Neo4j에 연결하기 -----------------------------------------------
    cell("셀 2", "Neo4j에 연결하기",
         "연결 객체의 타입. 접속 주소와 계정은 .env에서 읽는다.", first=True)
    # 책: graph = Neo4jGraph(url="bolt://localhost:7687", username="neo4j", password="...")
    # get_neo4j_graph()가 같은 코드를 감싸고 있다 (config/settings.py). 비밀번호를 코드에 적지 않으려는 것이다.
    # Neo4jGraph는 연결하자마자 APOC으로 스키마를 한 번 읽는다. APOC이 없으면 여기서 오류가 난다.
    graph = get_neo4j_graph()
    print(f"  {type(graph).__name__} 연결 성공")

    # --- [7.2.1] 축구 데이터 넣기 ----------------------------------------------
    cell("7.2.1", "축구 데이터 넣기",
         "팀, 선수, 급여 노드가 각각 몇 개 생겼는지. 팀은 30개, 선수 이름은 29개다.")
    counts = count_football_nodes(graph)
    if any(counts.values()) and rebuild:
        # 이 파일이 만든 세 라벨의 노드만 지운다. 예전 실습 데이터는 건드리지 않는다.
        graph.query("MATCH (n) WHERE n:Team OR n:Player OR n:Wage DETACH DELETE n")
        print(f"  기존 축구 데이터를 지웠다: {counts}")
        counts = dict.fromkeys(FOOTBALL_LABELS, 0)
    if any(counts.values()):
        print("  기존 축구 데이터를 다시 쓴다 (--rebuild를 주면 새로 넣는다)")
    else:
        # graph.query(Cypher)는 Cypher를 Neo4j에 보내 실행하고, 결과를 딕셔너리의 리스트로 돌려준다.
        graph.query(CREATE_FOOTBALL)
        print("  Cypher를 실행해 데이터를 넣었다")
        counts = count_football_nodes(graph)
    print(f"  노드 수: {counts}")

    # --- [셀 3] 스키마 읽기 ----------------------------------------------------
    cell("셀 3", "스키마 읽기",
         "스키마는 '어떤 종류의 노드, 속성, 관계가 있는가'를 적은 글이다. 실제 선수 이름 같은 값은 들어 있지 않다.")
    graph.refresh_schema()  # 방금 넣은 Team, Player, Wage가 스키마에 잡히도록 다시 읽는다
    print(graph.schema)
    print("\n  위 스키마에는 예전 실습 데이터(Document, 팀, 사람, 서비스)도 함께 나온다. 책의 Neo4j에는 축구 데이터만 있다.")

    # --- [확인] Cypher를 직접 써서 세어 보기 (책에 없는 단계) -----------------------
    cell("확인", "Cypher를 직접 써서 데이터 세어 보기 (책에 없는 단계)",
         "LLM이 쓸 Cypher를 사람이 먼저 써 본다. 여기서 센 숫자를 [셀 4]의 결과와 견준다.")
    checks = [
        ("Manchester United의 선수 수",
         "MATCH (p:Player)-[:Part_of]->(t:Team {Name: 'Manchester United'}) RETURN count(p) AS players"),
        ("이름이 Son Heung-min인 Player 노드 수",
         "MATCH (p:Player {Name: 'Son Heung-min'}) RETURN count(p) AS nodes"),
        ("Son Heung-min 노드 하나가 속한 팀과 급여",
         "MATCH (w:Wage)<-[:Paid]-(p:Player {Name: 'Son Heung-min'})-[:Part_of]->(t:Team) "
         "RETURN t.Name AS team, round(w.Euro) AS euro LIMIT 3"),
    ]
    for title, cypher in checks:
        print(f"  {title}\n    Cypher: {cypher}")
        show_rows(graph.query(cypher))
        print()

    # --- [셀 4] GraphCypherQAChain 만들기 --------------------------------------
    cell("셀 4", "GraphCypherQAChain 만들기",
         "체인이 LLM에 보여 줄 스키마. LLM은 데이터를 보지 못하고 이 스키마만 보고 Cypher를 쓴다.")
    # 책: llm = ChatOpenAI(model="gpt-4o", temperature=0)
    llm = get_groq_llm(temperature=0)
    # GraphCypherQAChain은 invoke(질문) 한 번에 ① LLM이 스키마를 보고 질문을 Cypher로 바꾸고
    # ② 그 Cypher를 Neo4j에서 실행하고 ③ 결과를 돌려준다.
    chain = GraphCypherQAChain.from_llm(
        graph=graph,                    # Cypher를 실행할 Neo4j 연결
        llm=llm,
        verbose=True,                   # LLM이 쓴 Cypher(Generated Cypher)를 보여 준다
        return_direct=True,             # Cypher 실행 결과를 그대로 돌려준다. False면 LLM이 결과를 문장으로 다시 쓴다
        allow_dangerous_requests=True,  # LLM이 쓴 Cypher를 그대로 실행해도 된다고 동의하는 표시. 없으면 체인이 만들어지지 않는다
        # 책에 없는 옵션. 체인에 축구 쪽 스키마만 보여 준다. 예전 실습 데이터의 라벨과 섞이지 않게 하려는 것이다.
        include_types=FOOTBALL_LABELS + FOOTBALL_RELATIONSHIPS,
    )
    print(f"  LLM: {llm.model_name}")
    print(f"  top_k = {chain.top_k}  (Cypher 결과에서 앞의 몇 줄만 쓸지 정하는 값. 책은 기본값을 그대로 둔다)")
    print("  체인이 LLM에 보여 줄 스키마:\n")
    print("    " + chain.graph_schema.replace("\n", "\n    "))

    # --- [셀 4~6] 질문 ---------------------------------------------------------
    watches = [
        "'모든 선수'를 물었다. 결과가 몇 줄인지 세고 [확인]에서 센 선수 수와 견준다.",
        "LLM이 관계 두 개(Part_of, Paid)를 한 Cypher 안에 이었는지 본다.",
        "앞 질문과 말만 조금 다르다. Cypher가 같은지 본다.",
    ]
    for index, question in enumerate(questions):
        watch = watches[index] if questions is BOOK_QUESTIONS else "Generated Cypher가 질문의 뜻과 맞는지 본다."
        cell(f"셀 {index + 4}", f"질문: {question}", watch)
        # 책: response = chain.invoke({"query": question})
        response = chain.invoke({"query": question})
        show_result(response["result"])

    # --- [실험 1~6] 옵션과 질문을 바꿔 다시 묻기 (책에 없는 단계) ----------------------
    # 질문을 직접 준 실행에서는 돌리지 않는다.
    if questions is not BOOK_QUESTIONS:
        return
    base_options = dict(
        graph=graph, llm=llm, verbose=True, return_direct=True, allow_dangerous_requests=True,
        include_types=FOOTBALL_LABELS + FOOTBALL_RELATIONSHIPS,
    )
    for name, title, watch, overrides, question in EXPERIMENTS:
        cell(name, f"{title} (책에 없는 단계)", watch)
        print(f"  바꾼 옵션: {overrides or '없음 (질문만 바꿈)'}")
        print(f"  질문: {question}")
        experiment_chain = GraphCypherQAChain.from_llm(**{**base_options, **overrides})
        response = experiment_chain.invoke({"query": question})
        show_result(response["result"])


if __name__ == "__main__":
    main()
