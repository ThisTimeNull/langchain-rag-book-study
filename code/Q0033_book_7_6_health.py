"""
Q0033 · 책 7.6 예제를 그대로 따라 하면? (건강 데이터를 Neo4j에 넣고 직접 쓴 프롬프트로 증상에 맞는 질병 묻기)

    1. Neo4j에 연결한다                          (책 셀 1, 셀 3)
    2. 건강 데이터를 넣는다                       (책 7.6.1)
    3. Cypher를 만들 프롬프트를 직접 쓴다          (책 셀 5)
    4. 프롬프트를 넣어 GraphCypherQAChain을 만든다 (책 셀 4, 셀 6)
    5. 질문한다                                  (책 셀 7~9)

실행: .venv/bin/python code/Q0033_book_7_6_health.py
기록: logs/runs/Q0033.txt
실험: code/experiments/Q0033_experiments.py (책에 없는 확인과 실험)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.prompts import PromptTemplate
from langchain_neo4j import GraphCypherQAChain

from config.settings import get_groq_llm, get_neo4j_graph

# 책 7.6.1의 Cypher. 질병 하나가 한 줄이고, 줄의 값마다 노드를 따로 두어 관계로 잇는다.
# 줄의 순서: 질병, 발열, 기침, 피로, 호흡곤란, 나이, 성별, 혈압, 콜레스테롤, 진단 결과
CREATE_HEALTH = """
MERGE (bp_high:BloodPressure {Level: "High"})
MERGE (bp_normal:BloodPressure {Level: "Normal"})
MERGE (bp_low:BloodPressure {Level: "Low"})
MERGE (ch_high:CholesterolLevel {Level: "High"})
MERGE (ch_normal:CholesterolLevel {Level: "Normal"})
MERGE (outcome_pos:Outcome {Result: "Positive"})
MERGE (outcome_neg:Outcome {Result: "Negative"})
MERGE (gender_male:Gender {Type: "Male"})
MERGE (gender_female:Gender {Type: "Female"})

FOREACH (age IN [20, 25, 30, 35, 40, 45, 50, 55, 60, 65] |
    MERGE (:Age {Value: age})
)

MERGE (f_yes:Fever {Status: "Yes"})
MERGE (f_no:Fever {Status: "No"})
MERGE (c_yes:Cough {Status: "Yes"})
MERGE (c_no:Cough {Status: "No"})
MERGE (fa_yes:Fatigue {Status: "Yes"})
MERGE (fa_no:Fatigue {Status: "No"})
MERGE (db_yes:DifficultyBreathing {Status: "Yes"})
MERGE (db_no:DifficultyBreathing {Status: "No"})

WITH [
    ["Influenza", "Yes", "Yes", "Yes", "No", 30, "Male", "High", "Normal", "Positive"],
    ["Common Cold", "No", "Yes", "No", "No", 25, "Female", "Normal", "Normal", "Negative"],
    ["Asthma", "Yes", "No", "Yes", "Yes", 35, "Male", "High", "High", "Positive"],
    ["Diabetes", "No", "No", "Yes", "No", 40, "Female", "Normal", "High", "Positive"],
    ["Hypertension", "Yes", "Yes", "Yes", "No", 45, "Male", "High", "High", "Positive"],
    ["Migraine", "No", "Yes", "No", "No", 29, "Female", "Normal", "Normal", "Negative"],
    ["Pneumonia", "Yes", "Yes", "Yes", "Yes", 50, "Male", "High", "Normal", "Positive"],
    ["Bronchitis", "Yes", "No", "Yes", "Yes", 32, "Female", "Normal", "Normal", "Positive"],
    ["Allergic Rhinitis", "No", "Yes", "Yes", "No", 38, "Male", "Low", "Normal", "Negative"],
    ["Stroke", "Yes", "No", "Yes", "No", 65, "Female", "High", "Low", "Positive"]
] AS data

UNWIND data AS row
MERGE (d:Disease {Name: row[0]})
WITH row, d

MATCH (f:Fever {Status: row[1]})
MATCH (c:Cough {Status: row[2]})
MATCH (fa:Fatigue {Status: row[3]})
MATCH (db:DifficultyBreathing {Status: row[4]})
MERGE (d)-[:HAS_SYMPTOM]->(f)
MERGE (d)-[:HAS_SYMPTOM]->(c)
MERGE (d)-[:HAS_SYMPTOM]->(fa)
MERGE (d)-[:HAS_SYMPTOM]->(db)

WITH row, d

MATCH (a:Age {Value: row[5]})
MATCH (g:Gender {Type: row[6]})
MERGE (d)-[:HAS_DEMOGRAPHIC]->(a)
MERGE (d)-[:HAS_DEMOGRAPHIC]->(g)

WITH row, d

MATCH (bp:BloodPressure {Level: row[7]})
MATCH (ch:CholesterolLevel {Level: row[8]})
MERGE (d)-[:HAS_HEALTH_INDICATOR]->(bp)
MERGE (d)-[:HAS_HEALTH_INDICATOR]->(ch)

WITH row, d

MATCH (o:Outcome {Result: row[9]})
MERGE (d)-[:HAS_OUTCOME]->(o)
"""

# 책 셀 5의 프롬프트. {schema}와 {question}은 체인이 채운다.
PROMPT_TEMPLATE = """
천천히 단계별로 생각해 봅시다:
1단계: 작업(Task)
목표:
그래프 데이터베이스에서 질의할 효과적이고 간결한 Cypher 쿼리를 생성합니다.
쿼리는 256자 이하여야 합니다.
코드에 주석을 달지 마세요.

2단계: 데이터베이스 스키마 이해하기
제공된 데이터베이스 스키마: {schema}
데이터베이스에 어떤 노드, 관계, 속성이 있는지 확인합니다.

3단계: 생성 규칙
Cypher 쿼리를 작성할 때 반드시 지켜야 할 규칙:

쿼리에서 반드시 제공된 스키마에 있는 관계 유형과 속성만 사용하세요.
사용자 질문에 나와 있더라도, 스키마에 없는 관계 또는 속성을 사용하지 마세요.
나이(Age) 관련 규칙
절대 나이를 직접 사용하지 마세요.
예: "24세" → 사용하지 말 것, 대신 "20세 이상"과 같은 범위를 사용하세요.
나이 비교에서는 항상 '초과'만 사용 (greater than)
'이하(less than)' 또는 '같음(equal)'을 사용하지 마세요.
데이터베이스에 없는 속성(Property)은 절대 사용하지 마세요.

4단계: Cypher 쿼리 예제
아래는 특정 질문에 대한 Cypher 쿼리 예제입니다.

4.1 고혈압을 유발하는 질병은?
MATCH (d:Disease)-[:HAS_HEALTH_INDICATOR]->(bp:BloodPressure)
WHERE bp.Level = 'High'
RETURN d.Name

4.2 고혈압 지표를 가진 질병은?
MATCH (d:Disease)-[:HAS_HEALTH_INDICATOR]->(bp:BloodPressure)
MATCH (d)-[:HAS_OUTCOME]->(o:Outcome)
WHERE bp.Level = 'High' AND o.Result = 'Positive'
RETURN d, properties(d) AS disease_properties, bp, properties(bp) AS blood_pressure_properties, o, properties(o) AS outcome_properties


4.3 고혈압, 고콜레스테롤, 발열, 피로 증상을 보이는 노인 질병은?
MATCH (d:Disease)-[:HAS_HEALTH_INDICATOR]->(bp:BloodPressure)
MATCH (d)-[:HAS_HEALTH_INDICATOR]->(ch:CholesterolLevel)
MATCH (d)-[:HAS_SYMPTOM]->(f:Fever)
MATCH (d)-[:HAS_SYMPTOM]->(fa:Fatigue)
MATCH (d)-[:HAS_DEMOGRAPHIC]->(a:Age)
WHERE bp.Level = 'High'
  AND ch.Level = 'High'
  AND f.Status = 'Yes'
  AND fa.Status = 'Yes'
  AND a.Value > 40
RETURN d.Name


4.4 고콜레스테롤이 있는 환자가 발열과 피로를 보이며 기침, 호흡곤란이 없는 경우 유발하는 질병은?
MATCH (d:Disease)-[:HAS_SYMPTOM]->(f:Fever)
MATCH (d)-[:HAS_SYMPTOM]->(fa:Fatigue)
MATCH (d)-[:HAS_SYMPTOM]->(c:Cough)
MATCH (d)-[:HAS_SYMPTOM]->(db:DifficultyBreathing)
MATCH (d)-[:HAS_HEALTH_INDICATOR]->(ch:CholesterolLevel)
MATCH (d)-[:HAS_OUTCOME]->(o:Outcome)
WHERE f.Status = 'Yes'
  AND fa.Status = 'Yes'
  AND c.Status = 'No'
  AND db.Status = 'No'
  AND ch.Level = 'High'
  AND o.Result = 'Positive'
RETURN d, properties(d) AS disease_properties, ch, properties(ch) AS cholesterol_properties, o, properties(o) AS outcome_properties


5단계: 각 속성에 대한 허용값
발열(Fever): 환자가 발열이 있는지 여부 (Yes/No)
기침(Cough): 환자가 기침이 있는지 여부 (Yes/No)
피로(Fatigue): 환자가 피로를 느끼는지 여부 (Yes/No)
호흡곤란(Difficulty Breathing): 환자가 호흡곤란이 있는지 여부 (Yes/No)
나이(Age): 환자의 나이 (20세 이상 등 범위로 사용)
성별(Gender): 환자의 성별 (Male/Female)
혈압(Blood Pressure): 혈압 수준 (Normal/High)
콜레스테롤 수치(Cholesterol Level): 콜레스테롤 수준 (Normal/High)
질병 결과(Outcome Variable): 질병 진단 결과 (Positive/Negative)

6단계: 사용자의 질문을 Cypher 쿼리로 변환
{question}을 기반으로 위의 규칙을 적용하여 Cypher 쿼리를 생성하세요."""

# 건강 데이터의 노드 라벨과 관계 종류. 다른 실습의 데이터를 스키마에서 빼는 데 쓴다.
HEALTH_TYPES = [
    "Disease", "Fever", "Cough", "Fatigue", "DifficultyBreathing", "Age", "Gender",
    "BloodPressure", "CholesterolLevel", "Outcome",
    "HAS_SYMPTOM", "HAS_DEMOGRAPHIC", "HAS_HEALTH_INDICATOR", "HAS_OUTCOME",
]

# 1. Neo4j에 연결한다
# 책: graph = Neo4jGraph(url=url, username=username, password=password, database=database)
graph = get_neo4j_graph()  # 접속 정보를 .env에서 읽어 같은 Neo4jGraph를 만든다

# 2. 건강 데이터를 넣는다
# 책: Neo4j 브라우저에 Cypher를 붙여 넣는다. 모두 MERGE라서 다시 실행해도 데이터가 겹치지 않는다.
graph.query(CREATE_HEALTH)
graph.refresh_schema()  # 방금 넣은 라벨과 관계를 스키마에 반영한다
print("질병 수:", graph.query("MATCH (d:Disease) RETURN count(d) AS diseases"))
print("관계 수:", graph.query("MATCH (:Disease)-[r]->() RETURN type(r) AS type, count(*) AS count ORDER BY type"))

# 3. Cypher를 만들 프롬프트를 직접 쓴다
# 책: cypher_prompt = PromptTemplate(input_variables=["schema","question"], template=prompt_template)
cypher_prompt = PromptTemplate(input_variables=["schema", "question"], template=PROMPT_TEMPLATE)

# 4. 프롬프트를 넣어 GraphCypherQAChain을 만든다
# 책: llm = ChatOpenAI(model_name="gpt-4o", temperature=0)
llm = get_groq_llm(temperature=0)
# 책: GraphCypherQAChain.from_llm(llm=llm, graph=graph, verbose=True, cypher_prompt=cypher_prompt,
#                                allow_dangerous_requests=True, top_k=10)
chain = GraphCypherQAChain.from_llm(
    llm=llm,
    graph=graph,
    verbose=True,                   # LLM이 쓴 Cypher와 실행 결과를 보여 준다
    cypher_prompt=cypher_prompt,    # Cypher를 만드는 단계의 프롬프트를 바꾼다
    allow_dangerous_requests=True,  # LLM이 쓴 Cypher를 실행해도 된다는 동의
    top_k=10,                       # 실행 결과에서 앞의 10줄만 답을 쓰는 LLM에게 넘긴다
    include_types=HEALTH_TYPES,     # 책에 없는 옵션. 다른 실습의 라벨을 스키마에서 뺀다
)

# 5. 질문한다
questions = [
    "45세 남성이고, 고혈압, 발열, 호흡곤란 증상이 있어. 가능한 질환은?",
    "나이는 30세이고 남성이야, 고열, 피로, 기침 증상이 있어. 가능한 질환은?",
    "나이는 55세이고 남성이야, 고혈압에 고콜레스테롤, 발열 증상이 있어. 가능한 질환은?",
]
for question in questions:
    print(f"\n질문: {question}")
    # 책: cypherChain.invoke("""45세 남성이고, 고혈압, 발열, 호흡곤란 증상이 있어. 가능한 질환은?""")
    response = chain.invoke(question)
    print("답:", response["result"])
