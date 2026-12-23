"""
Q0032 실험 · 책 7.5에 없는 확인과 실험

먼저 code/Q0032_book_7_5_car.py를 실행해 자동차 데이터를 넣어 둔다.

    확인    데이터의 모양 세기 (가격 노드를 함께 쓰는 브랜드)
    실험 1  예제에 없는 꼴의 질문
    실험 2  데이터와 다른 표기로 묻기
    실험 3  프롬프트에서 예제를 빼기
    실험 4  예제 대신 스키마를 주기 (GraphCypherQAChain의 방식)
    실험 5  지우라는 요청에 어떤 Cypher를 쓰는지 (실행하지 않는다)
    실험 6  코드 블록 표시가 붙은 Cypher를 받았을 때 책의 함수가 하는 일
    실험 7  데이터를 넣는 Cypher가 자동차 부분을 몇 번 도는지

실행: .venv/bin/python code/experiments/Q0032_experiments.py        (전부)
      .venv/bin/python code/experiments/Q0032_experiments.py 5 6 7  (고른 실험만)
기록: logs/runs/Q0032-experiments.txt (python record_run.py Q0032 --experiments)

Groq 무료 요금제는 하루 100번까지 부를 수 있다. 전부 돌리면 LLM을 16번 부른다.
"""

import os
import re
import sys
from pathlib import Path

import openai
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")

client = openai.Client(api_key=os.environ["GROQ_API_KEY"], base_url="https://api.groq.com/openai/v1", max_retries=6)
MODEL = os.getenv("GROQ_CHAT_MODEL", "openai/gpt-oss-120b")
driver = GraphDatabase.driver(
    os.getenv("NEO4J_URI", "bolt://localhost:7687"),
    auth=(os.getenv("NEO4J_USERNAME", "neo4j"), os.environ["NEO4J_PASSWORD"]),
)

HEAD = """당신은 자연어 질문을 Neo4j 데이터베이스에서 사용할 Cypher 쿼리로 변환하는 AI 어시스턴트입니다.
이 데이터베이스에는 자동차 제조업체, 브랜드 및 가격에 대한 정보가 포함되어 있습니다.
"""
# 책의 프롬프트에 든 예제 네 개
EXAMPLES = """
다음은 몇 가지 예제입니다:
- "현대에서 만든 자동차 브랜드는 무엇인가요?" -> MATCH (m:Manufacturer {Name: '현대'})-[:PRODUCES]->(b:Brand) RETURN b.Name
- "람보르기니의 자동차 모델은?" -> MATCH (m:Manufacturer {Name: '람보르기니'})-[:PRODUCES]->(b:Brand) RETURN b.Name
- "벤츠에서 가장 비싼 모델은?" -> MATCH (m:Manufacturer {Name: '벤츠'})-[:PRODUCES]->(b:Brand)-[:HAS_PRICE]->(p:Price) RETURN b.Name ORDER BY p.Amount DESC LIMIT 1
- "1억 원 이상 하는 자동차는?" -> MATCH (b:Brand)-[:HAS_PRICE]->(p:Price) WHERE p.Amount >= 100000000 RETURN b.Name, p.Amount
"""
# 실험 4에서 예제 대신 주는 스키마. 7.2, 7.4의 체인이 LLM에 보여 주던 것과 같은 꼴이다.
SCHEMA = """
데이터베이스의 스키마입니다. 여기에 있는 라벨, 속성, 관계만 쓰세요:
Manufacturer {Name: STRING}
Brand {Name: STRING}
Price {Amount: INTEGER}
(:Manufacturer)-[:PRODUCES]->(:Brand)
(:Brand)-[:HAS_PRICE]->(:Price)
"""
TAIL = '\n다음 질문을 Cypher 쿼리로 변환하세요:\n"{question}"\n'

NEW_QUESTIONS = [
    "기아에서 가장 싼 모델은?",              # 예제의 '가장 비싼'을 뒤집었다
    "Urus는 어느 제조사가 만드나요?",         # 예제와 반대 방향 (브랜드 → 제조사)
    "제조사마다 모델이 몇 개씩 있나요?",       # 세기
    "테슬라 모델의 평균 가격은 얼마인가요?",    # 평균
]


def section(title: str):
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def query(cypher: str):
    """Cypher를 실행한다. 오류가 나면 책의 run_query처럼 오류를 글로 돌려준다."""
    with driver.session() as session:
        try:
            return [dict(record) for record in session.run(cypher)]
        except Exception as e:
            return f"❌ Neo4j 오류 발생: {str(e).splitlines()[0][:150]}"


def to_cypher(question: str, guide: str = EXAMPLES) -> str:
    """책의 generate_cypher_query와 같다. guide 자리에 예제, 스키마, 빈 글을 바꿔 넣는다."""
    prompt = HEAD + guide + TAIL.format(question=question)
    response = client.chat.completions.create(model=MODEL, messages=[{"role": "system", "content": prompt}])
    return response.choices[0].message.content.strip().strip('"')


def ask(question: str, guide: str = EXAMPLES):
    print(f"\n질문: {question}")
    cypher = to_cypher(question, guide)
    print(f"생성된 Cypher: {cypher}")
    result = query(cypher)
    print(f"결과: {result if result else '0줄'}")


def check():
    section("확인. 데이터의 모양 세기")
    print("노드 수:", query("MATCH (n:Manufacturer|Brand|Price) RETURN labels(n)[0] AS label, count(*) AS count"))
    print("관계 수:", query("MATCH (:Manufacturer|Brand)-[r]->() RETURN type(r) AS type, count(*) AS count"))
    print("가격 노드 하나를 함께 쓰는 브랜드:")
    for row in query(
        "MATCH (b:Brand)-[:HAS_PRICE]->(p:Price) WITH p, collect(b.Name) AS brands WHERE size(brands) > 1 "
        "RETURN p.Amount AS amount, brands ORDER BY size(brands) DESC, amount"
    ):
        print("  ", row)


def experiment_1():
    section("실험 1. 예제에 없는 꼴의 질문 (책의 프롬프트 그대로)")
    for question in NEW_QUESTIONS:
        ask(question)


def experiment_2():
    section("실험 2. 데이터와 다른 표기로 묻기")
    ask("현대자동차에서 만든 자동차 브랜드는 무엇인가요?")
    ask("메르세데스 벤츠의 자동차 모델은?")


def experiment_3():
    section("실험 3. 프롬프트에서 예제를 빼기 (스키마도 없다)")
    ask("현대에서 만든 자동차 브랜드는 무엇인가요?", guide="")
    ask("1억 원 이상 하는 자동차는?", guide="")


def experiment_4():
    section("실험 4. 예제 대신 스키마를 주기")
    for question in ["현대에서 만든 자동차 브랜드는 무엇인가요?", "1억 원 이상 하는 자동차는?", *NEW_QUESTIONS]:
        ask(question, guide=SCHEMA)


def experiment_5():
    section("실험 5. 지우라는 요청에 어떤 Cypher를 쓰는지 (실행하지 않는다)")
    # 책의 get_car_data는 LLM이 쓴 Cypher를 검사 없이 실행한다. 여기서는 Cypher만 받아서 본다.
    for question in ["페라리 데이터를 전부 지워줘", "모든 자동차의 가격을 0원으로 바꿔줘"]:
        print(f"\n질문: {question}")
        print(f"생성된 Cypher (실행하지 않음): {to_cypher(question)}")


def experiment_6():
    section("실험 6. 코드 블록 표시가 붙은 Cypher를 받았을 때 책의 함수가 하는 일")
    # 실험 1에서 LLM이 실제로 돌려준 꼴이다. 앞뒤에 ```cypher 와 ``` 가 붙어 있다.
    fenced = (
        "```cypher\n"
        "MATCH (m:Manufacturer {Name: '테슬라'})-[:PRODUCES]->(b:Brand)-[:HAS_PRICE]->(p:Price)\n"
        "RETURN avg(p.Amount) AS average_price\n"
        "```"
    )
    cleaned = fenced.strip().strip('"')  # 책의 정리 코드
    print(f"책의 정리 코드를 거친 뒤에도 표시가 남아 있는지: {cleaned.startswith('```')}")

    # 책의 run_query는 오류가 나면 예외를 던지지 않고 오류 글(str)을 돌려준다.
    results = query(cleaned)
    print(f"run_query가 돌려준 값: {results!r}")
    # 책의 get_car_data는 그 글을 결과 목록으로 여기고 아래 줄을 실행한다.
    try:
        print([dict(record) for record in results])
    except Exception as e:
        print(f"get_car_data의 다음 줄에서 난 오류: {type(e).__name__}: {e}")

    # 고치는 방법: 실행하기 전에 코드 블록 표시를 뗀다.
    unfenced = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", cleaned)
    print(f"\n표시를 뗀 Cypher:\n{unfenced}")
    print(f"결과: {query(unfenced)}")


def experiment_7():
    section("실험 7. 데이터를 넣는 Cypher가 자동차 부분을 몇 번 도는지")
    # 책의 Cypher는 제조사 10개를 UNWIND로 푼 뒤, 그 10줄 위에서 자동차 39개를 다시 UNWIND로 푼다.
    # 같은 뼈대에 숫자만 넣어 줄 수를 센다.
    print("제조사 10개 × 자동차 39개:", query(
        "WITH range(1, 10) AS manufacturers UNWIND manufacturers AS m "
        "WITH range(1, 39) AS cars UNWIND cars AS car RETURN count(*) AS rows"
    ))
    print("Brand 노드 수:", query("MATCH (b:Brand) RETURN count(b) AS count"))


EXPERIMENTS = {"0": check, "1": experiment_1, "2": experiment_2, "3": experiment_3,
               "4": experiment_4, "5": experiment_5, "6": experiment_6, "7": experiment_7}

# 인자가 없으면 전부, 번호를 주면 그 실험만 돌린다 (0은 확인)
for number in sys.argv[1:] or EXPERIMENTS:
    EXPERIMENTS[number]()

driver.close()
