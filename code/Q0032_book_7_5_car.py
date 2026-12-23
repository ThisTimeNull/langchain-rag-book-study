"""
Q0032 · 책 7.5 예제를 그대로 따라 하면? (랭체인 없이 LLM 클라이언트와 Neo4j 드라이버로 자동차 데이터 묻기)

7.2와 7.4에서 GraphCypherQAChain이 해 주던 일을 직접 짠다. 랭체인을 쓰지 않는다.

    1. LLM 클라이언트와 Neo4j 접속 정보를 준비한다     (책 셀 2)
    2. Neo4j 드라이버를 감싼 클래스를 만든다            (책 셀 3)
    3. 자동차 데이터를 넣는다                          (책 7.5.1)
    4. 질문을 Cypher로 바꾸는 함수를 만든다             (책 셀 4)
    5. 질문을 받아 데이터를 조회하는 함수를 만든다       (책 셀 5)
    6. 질문한다                                       (책 셀 6~8)

실행: .venv/bin/python code/Q0032_book_7_5_car.py
기록: logs/runs/Q0032.txt
실험: code/experiments/Q0032_experiments.py (책에 없는 확인과 실험)
"""

import os
from pathlib import Path

import openai
from dotenv import load_dotenv
from neo4j import GraphDatabase  # Neo4j와 연결할 수 있는 드라이버

load_dotenv(Path(__file__).resolve().parent.parent / ".env")  # 키와 비밀번호를 .env에서 읽는다

# 1. LLM 클라이언트와 Neo4j 접속 정보를 준비한다
# 책: openai_client = openai.Client(api_key="sk")
# Groq는 OpenAI와 같은 API 규격을 쓴다. 주소(base_url)만 바꾸면 같은 클라이언트로 부를 수 있다.
openai_client = openai.Client(
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1",
    max_retries=6,  # 무료 요금제의 분당 요청 제한에 걸리면 기다렸다가 다시 보낸다
)
MODEL = os.getenv("GROQ_CHAT_MODEL", "openai/gpt-oss-120b")  # 책: "gpt-4"

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.environ["NEO4J_PASSWORD"]  # 책은 비밀번호를 코드에 적는다


# 2. Neo4j 드라이버를 감싼 클래스를 만든다 (책과 같다)
class Neo4jDatabase:
    # Neo4j 데이터베이스에 연결
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    # Neo4j 연결을 닫는 함수
    def close(self):
        self.driver.close()

    # Cypher 쿼리를 실행하는 함수
    def run_query(self, query, parameters={}):
        # 세션을 열어 데이터베이스와 통신한다
        with self.driver.session() as session:
            try:
                result = session.run(query, parameters)
                return [record for record in result]
            except Exception as e:
                return f"❌ Neo4j 오류 발생: {str(e)}"


db = Neo4jDatabase(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)

# 3. 자동차 데이터를 넣는다
# 책: Neo4j 브라우저에 아래 Cypher를 붙여 넣는다.
# 7.2, 7.4와 달리 CREATE 대신 MERGE를 쓴다. 같은 노드가 있으면 다시 쓰므로 여러 번 실행해도 겹치지 않는다.
CREATE_CARS = """
WITH ['현대', '기아', '벤츠', 'BMW', '아우디', '토요타', '포드', '페라리', '테슬라', '람보르기니'] AS manufacturers
UNWIND manufacturers AS manufacturerName
MERGE (m:Manufacturer {Name: manufacturerName})

WITH [
  {brand: '제네시스', manufacturer: '현대', price: 70000000},
  {brand: '쏘나타', manufacturer: '현대', price: 35000000},
  {brand: '아반떼', manufacturer: '현대', price: 25000000},
  {brand: '그랜저', manufacturer: '현대', price: 50000000},
  {brand: 'K5', manufacturer: '기아', price: 32000000},
  {brand: 'K7', manufacturer: '기아', price: 45000000},
  {brand: 'K9', manufacturer: '기아', price: 65000000},
  {brand: '모닝', manufacturer: '기아', price: 18000000},
  {brand: 'C-Class', manufacturer: '벤츠', price: 75000000},
  {brand: 'E-Class', manufacturer: '벤츠', price: 90000000},
  {brand: 'S-Class', manufacturer: '벤츠', price: 150000000},
  {brand: 'GLC', manufacturer: '벤츠', price: 80000000},
  {brand: '3 Series', manufacturer: 'BMW', price: 60000000},
  {brand: '5 Series', manufacturer: 'BMW', price: 85000000},
  {brand: '7 Series', manufacturer: 'BMW', price: 130000000},
  {brand: 'X5', manufacturer: 'BMW', price: 95000000},
  {brand: 'A3', manufacturer: '아우디', price: 40000000},
  {brand: 'A4', manufacturer: '아우디', price: 55000000},
  {brand: 'A6', manufacturer: '아우디', price: 75000000},
  {brand: 'Q5', manufacturer: '아우디', price: 85000000},
  {brand: 'Camry', manufacturer: '토요타', price: 40000000},
  {brand: 'Corolla', manufacturer: '토요타', price: 30000000},
  {brand: 'Supra', manufacturer: '토요타', price: 80000000},
  {brand: 'RAV4', manufacturer: '토요타', price: 45000000},
  {brand: 'Mustang', manufacturer: '포드', price: 90000000},
  {brand: 'F-150', manufacturer: '포드', price: 60000000},
  {brand: 'Explorer', manufacturer: '포드', price: 75000000},
  {brand: 'Escape', manufacturer: '포드', price: 50000000},
  {brand: '488 GTB', manufacturer: '페라리', price: 400000000},
  {brand: 'Roma', manufacturer: '페라리', price: 350000000},
  {brand: 'F8 Tributo', manufacturer: '페라리', price: 450000000},
  {brand: 'SF90', manufacturer: '페라리', price: 600000000},
  {brand: 'Model S', manufacturer: '테슬라', price: 110000000},
  {brand: 'Model 3', manufacturer: '테슬라', price: 60000000},
  {brand: 'Model X', manufacturer: '테슬라', price: 120000000},
  {brand: 'Model Y', manufacturer: '테슬라', price: 75000000},
  {brand: 'Aventador', manufacturer: '람보르기니', price: 500000000},
  {brand: 'Huracan', manufacturer: '람보르기니', price: 400000000},
  {brand: 'Urus', manufacturer: '람보르기니', price: 300000000}
] AS cars
UNWIND cars AS car
MATCH (m:Manufacturer {Name: car.manufacturer})  // 앞에서 만든 제조사를 찾는다
MERGE (b:Brand {Name: car.brand})
MERGE (p:Price {Amount: car.price})
MERGE (b)-[:HAS_PRICE]->(p)   // 브랜드 → 가격
MERGE (m)-[:PRODUCES]->(b)    // 제조사 → 브랜드
"""
db.run_query(CREATE_CARS)
print("3. 노드 수:", [dict(r) for r in db.run_query(
    "MATCH (n:Manufacturer|Brand|Price) RETURN labels(n)[0] AS label, count(*) AS count"
)])


# 4. 질문을 Cypher로 바꾸는 함수를 만든다 (책과 같다. 모델 이름만 다르다)
# GraphCypherQAChain은 LLM에게 스키마를 보여 줬다. 여기서는 스키마 없이 예제 네 개를 보여 준다.
def generate_cypher_query(question):
    prompt = f"""
    당신은 자연어 질문을 Neo4j 데이터베이스에서 사용할 Cypher 쿼리로 변환하는 AI 어시스턴트입니다.
    이 데이터베이스에는 자동차 제조업체, 브랜드 및 가격에 대한 정보가 포함되어 있습니다.

    다음은 몇 가지 예제입니다:
    - "현대에서 만든 자동차 브랜드는 무엇인가요?" -> MATCH (m:Manufacturer {{Name: '현대'}})-[:PRODUCES]->(b:Brand) RETURN b.Name
    - "람보르기니의 자동차 모델은?" -> MATCH (m:Manufacturer {{Name: '람보르기니'}})-[:PRODUCES]->(b:Brand) RETURN b.Name
    - "벤츠에서 가장 비싼 모델은?" -> MATCH (m:Manufacturer {{Name: '벤츠'}})-[:PRODUCES]->(b:Brand)-[:HAS_PRICE]->(p:Price) RETURN b.Name ORDER BY p.Amount DESC LIMIT 1
    - "1억 원 이상 하는 자동차는?" -> MATCH (b:Brand)-[:HAS_PRICE]->(p:Price) WHERE p.Amount >= 100000000 RETURN b.Name, p.Amount

    다음 질문을 Cypher 쿼리로 변환하세요:
    "{question}"
    """

    # LLM에게 프롬프트를 보내 Cypher를 쓰게 한다
    response = openai_client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": prompt}],
    )

    # 응답의 앞뒤 공백과 따옴표를 뗀다
    cypher_query = response.choices[0].message.content.strip().strip('"')

    print(f"생성된 Cypher 쿼리: {cypher_query}")
    return cypher_query


# 5. 질문을 받아 데이터를 조회하는 함수를 만든다 (책과 같다)
def get_car_data(question):
    cypher_query = generate_cypher_query(question)  # 질문을 Cypher로 바꾼다
    results = db.run_query(cypher_query)            # Cypher를 실행한다
    if results:
        return [dict(record) for record in results]
    else:
        return "해당 정보를 찾을 수 없습니다."


# 6. 질문한다
for user_question in ["현대에서 만든 자동차 브랜드는 무엇인가요?", "람보르기니의 자동차 모델은?", "1억 원 이상 하는 자동차는?"]:
    print(f"\n6. 질문: {user_question}")
    response = get_car_data(user_question)
    print(response)

db.close()
