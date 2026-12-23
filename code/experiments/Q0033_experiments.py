"""
Q0033 실험 · 책 7.6에 없는 확인과 실험

먼저 code/Q0033_book_7_6_health.py를 실행해 건강 데이터를 넣어 둔다.

    확인    데이터의 모양 세기 (관계가 빠진 질병 찾기)             LLM 0번
    실험 1  나이 조건을 바꿔 가며 직접 세기                       LLM 0번
    실험 2  프롬프트에서 나이 규칙 빼기                           LLM 3번
    실험 3  체인의 기본 프롬프트로 같은 질문 하기                  LLM 3번
    실험 4  관계가 빠진 질병을 찾는 질문                          LLM 3번
    실험 5  답을 쓰는 단계에 같은 검색 결과를 두 번 넣기            LLM 2번
    실험 6  프롬프트의 예제와 LLM이 쓴 Cypher의 글자 수 세기       LLM 0번

실행: .venv/bin/python code/experiments/Q0033_experiments.py        (전부)
      .venv/bin/python code/experiments/Q0033_experiments.py 0 1 6  (고른 실험만, 0은 확인)
기록: logs/runs/Q0033-experiments.txt (python record_run.py Q0033 --experiments)
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from langchain_core.prompts import PromptTemplate
from langchain_neo4j import GraphCypherQAChain
from langchain_neo4j.chains.graph_qa.prompts import CYPHER_QA_PROMPT

from config.settings import get_groq_llm, get_neo4j_graph

# 책의 프롬프트와 질문은 핵심 코드에 있는 것을 글자 그대로 읽어 온다 (핵심 코드를 실행하지는 않는다).
core_source = (ROOT / "code" / "Q0033_book_7_6_health.py").read_text(encoding="utf-8")
PROMPT_TEMPLATE = re.search(r'PROMPT_TEMPLATE = """(.*?)"""', core_source, re.DOTALL).group(1)
HEALTH_TYPES = [
    "Disease", "Fever", "Cough", "Fatigue", "DifficultyBreathing", "Age", "Gender",
    "BloodPressure", "CholesterolLevel", "Outcome",
    "HAS_SYMPTOM", "HAS_DEMOGRAPHIC", "HAS_HEALTH_INDICATOR", "HAS_OUTCOME",
]
BOOK_QUESTIONS = [
    "45세 남성이고, 고혈압, 발열, 호흡곤란 증상이 있어. 가능한 질환은?",
    "나이는 30세이고 남성이야, 고열, 피로, 기침 증상이 있어. 가능한 질환은?",
    "나이는 55세이고 남성이야, 고혈압에 고콜레스테롤, 발열 증상이 있어. 가능한 질환은?",
]
# 책 7.6.1의 데이터 열 줄 (질병, 발열, 기침, 피로, 호흡곤란, 나이, 성별, 혈압, 콜레스테롤, 진단 결과)
ROWS = [
    ["Influenza", "Yes", "Yes", "Yes", "No", 30, "Male", "High", "Normal", "Positive"],
    ["Common Cold", "No", "Yes", "No", "No", 25, "Female", "Normal", "Normal", "Negative"],
    ["Asthma", "Yes", "No", "Yes", "Yes", 35, "Male", "High", "High", "Positive"],
    ["Diabetes", "No", "No", "Yes", "No", 40, "Female", "Normal", "High", "Positive"],
    ["Hypertension", "Yes", "Yes", "Yes", "No", 45, "Male", "High", "High", "Positive"],
    ["Migraine", "No", "Yes", "No", "No", 29, "Female", "Normal", "Normal", "Negative"],
    ["Pneumonia", "Yes", "Yes", "Yes", "Yes", 50, "Male", "High", "Normal", "Positive"],
    ["Bronchitis", "Yes", "No", "Yes", "Yes", 32, "Female", "Normal", "Normal", "Positive"],
    ["Allergic Rhinitis", "No", "Yes", "Yes", "No", 38, "Male", "Low", "Normal", "Negative"],
    ["Stroke", "Yes", "No", "Yes", "No", 65, "Female", "High", "Low", "Positive"],
]

graph = get_neo4j_graph()
llm = get_groq_llm(temperature=0)


def section(title: str):
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def make_chain(template: str | None = PROMPT_TEMPLATE):
    """핵심 코드와 같은 체인. 결과를 그대로 받아(return_direct) 질문 하나에 LLM을 한 번만 쓴다."""
    options = {}
    if template is not None:
        options["cypher_prompt"] = PromptTemplate(input_variables=["schema", "question"], template=template)
    return GraphCypherQAChain.from_llm(
        llm=llm, graph=graph, allow_dangerous_requests=True, top_k=10, include_types=HEALTH_TYPES,
        return_direct=True, return_intermediate_steps=True, **options,
    )


def ask(chain, question: str):
    print(f"\n질문: {question}")
    try:
        response = chain.invoke(question)
    except Exception as error:  # LLM이 쓴 Cypher가 문법에 맞지 않으면 여기로 온다
        print(f"오류: {type(error).__name__}: {str(error)[:300]}")
        return None
    cypher = response["intermediate_steps"][0]["query"]
    print(f"LLM이 쓴 Cypher ({len(cypher)}자):")
    print("  | " + cypher.replace("\n", "\n  | "))
    rows = response["result"]
    print(f"결과 {len(rows)}줄: {rows}")
    return rows


def names(cypher: str) -> list[str]:
    return [row["name"] for row in graph.query(cypher)]


def check():
    section("확인. 데이터의 모양 세기")
    print("라벨별 노드 수:", graph.query(
        "MATCH (n) WHERE any(l IN labels(n) WHERE l IN $labels) "
        "RETURN labels(n)[0] AS label, count(*) AS count ORDER BY label", params={"labels": HEALTH_TYPES}
    ))
    print("\n질병별 관계 수 (다 들어가면 증상 4, 나이와 성별 2, 건강 지표 2, 진단 결과 1):")
    for row in graph.query(
        """
        MATCH (d:Disease)
        RETURN d.Name AS name,
               COUNT { (d)-[:HAS_SYMPTOM]->() } AS symptom,
               COUNT { (d)-[:HAS_DEMOGRAPHIC]->() } AS demographic,
               COUNT { (d)-[:HAS_HEALTH_INDICATOR]->() } AS indicator,
               COUNT { (d)-[:HAS_OUTCOME]->() } AS outcome
        ORDER BY demographic, indicator, name
        """
    ):
        print("  ", row)
    ages = {row["value"] for row in graph.query("MATCH (a:Age) RETURN a.Value AS value")}
    cholesterol = {row["level"] for row in graph.query("MATCH (c:CholesterolLevel) RETURN c.Level AS level")}
    print(f"\nAge 노드의 값: {sorted(ages)}")
    print(f"CholesterolLevel 노드의 값: {sorted(cholesterol)}")
    print("데이터 줄의 값 가운데 노드가 없는 것:")
    for row in ROWS:
        if row[5] not in ages:
            print(f"   {row[0]}: 나이 {row[5]}")
        if row[8] not in cholesterol:
            print(f"   {row[0]}: 콜레스테롤 {row[8]}")


def experiment_1():
    section("실험 1. 나이 조건을 바꿔 가며 직접 세기 (LLM 없이)")
    cases = {
        "책 질문 1 (45세 남성, 고혈압, 발열, 호흡곤란)": (
            "MATCH (d:Disease)-[:HAS_HEALTH_INDICATOR]->(:BloodPressure {Level: 'High'}), "
            "(d)-[:HAS_SYMPTOM]->(:Fever {Status: 'Yes'}), (d)-[:HAS_SYMPTOM]->(:DifficultyBreathing {Status: 'Yes'}), "
            "(d)-[:HAS_DEMOGRAPHIC]->(:Gender {Type: 'Male'}), (d)-[:HAS_DEMOGRAPHIC]->(a:Age)",
            ["a.Value > 45", "a.Value > 40", "a.Value = 45", "a.Value >= 35"],
        ),
        "책 질문 2 (30세 남성, 고열, 피로, 기침)": (
            "MATCH (d:Disease)-[:HAS_SYMPTOM]->(:Fever {Status: 'Yes'}), (d)-[:HAS_SYMPTOM]->(:Fatigue {Status: 'Yes'}), "
            "(d)-[:HAS_SYMPTOM]->(:Cough {Status: 'Yes'}), "
            "(d)-[:HAS_DEMOGRAPHIC]->(:Gender {Type: 'Male'}), (d)-[:HAS_DEMOGRAPHIC]->(a:Age)",
            ["a.Value > 30", "a.Value > 20", "a.Value = 30"],
        ),
        "책 질문 3 (55세 남성, 고혈압, 고콜레스테롤, 발열)": (
            "MATCH (d:Disease)-[:HAS_HEALTH_INDICATOR]->(:BloodPressure {Level: 'High'}), "
            "(d)-[:HAS_HEALTH_INDICATOR]->(:CholesterolLevel {Level: 'High'}), (d)-[:HAS_SYMPTOM]->(:Fever {Status: 'Yes'}), "
            "(d)-[:HAS_DEMOGRAPHIC]->(:Gender {Type: 'Male'}), (d)-[:HAS_DEMOGRAPHIC]->(a:Age)",
            ["a.Value > 55", "a.Value > 50", "a.Value = 55", "a.Value < 55"],
        ),
    }
    for title, (match, conditions) in cases.items():
        print(f"\n{title}")
        rows = graph.query(f"{match} RETURN d.Name AS name, a.Value AS age ORDER BY age")
        print(f"   나이 조건 없이: {[(row['name'], row['age']) for row in rows]}")
        for condition in conditions:
            print(f"   {condition:<14}: {names(f'{match} WHERE {condition} RETURN d.Name AS name ORDER BY a.Value')}")


def experiment_2():
    section("실험 2. 프롬프트에서 나이 규칙 빼기")
    age_rule = PROMPT_TEMPLATE[PROMPT_TEMPLATE.index("나이(Age) 관련 규칙"):PROMPT_TEMPLATE.index("데이터베이스에 없는 속성(Property)")]
    age_values = "나이(Age): 환자의 나이 (20세 이상 등 범위로 사용)"
    assert age_values in PROMPT_TEMPLATE
    print("뺀 줄:\n  | " + age_rule.strip().replace("\n", "\n  | "))
    print(f"고친 줄: '{age_values}' → '나이(Age): 환자의 나이'")
    chain = make_chain(PROMPT_TEMPLATE.replace(age_rule, "").replace(age_values, "나이(Age): 환자의 나이"))
    for question in BOOK_QUESTIONS:
        ask(chain, question)


def experiment_3():
    section("실험 3. 체인의 기본 프롬프트로 같은 질문 하기 (cypher_prompt 없이)")
    chain = make_chain(template=None)
    for question in BOOK_QUESTIONS:
        ask(chain, question)


def experiment_4():
    section("실험 4. 관계가 빠진 질병을 찾는 질문")
    chain = make_chain()
    print("데이터 줄에서 답이 되어야 하는 질병: Common Cold (25세), Migraine (29세)")
    ask(chain, "20대 여성이고 기침만 있어. 발열, 피로, 호흡곤란은 없어. 가능한 질환은?")
    print("\n데이터 줄에서 답이 되어야 하는 질병: Allergic Rhinitis (혈압 Low)")
    ask(chain, "혈압이 낮은 사람에게 가능한 질환은?")
    print("\n데이터 줄에서 답이 되어야 하는 질병: Stroke (콜레스테롤 Low)")
    ask(chain, "콜레스테롤 수치가 낮은 사람에게 가능한 질환은?")


def experiment_5():
    section("실험 5. 답을 쓰는 단계에 같은 검색 결과를 두 번 넣기")
    print("답을 쓰는 단계의 프롬프트 (체인의 기본값, 책은 바꾸지 않았다):\n")
    print("  | " + CYPHER_QA_PROMPT.template.replace("\n", "\n  | "))
    chain = make_chain()
    question = BOOK_QUESTIONS[1]
    # 핵심 코드를 실행했을 때 둘째 질문의 Cypher가 돌려준 검색 결과
    context = [{"d.Name": "Influenza"}, {"d.Name": "Hypertension"}, {"d.Name": "Pneumonia"}]
    print(f"\n질문: {question}\n검색 결과: {context}")
    for number in (1, 2):
        print(f"답 {number}: {chain.qa_chain.invoke({'question': question, 'context': context})}")


def experiment_6():
    section("실험 6. 프롬프트의 예제와 LLM이 쓴 Cypher의 글자 수 세기 (LLM 없이)")
    print("프롬프트의 규칙: 쿼리는 256자 이하여야 합니다.\n")
    for title, cypher in re.findall(r"(4\.\d [^\n]*)\n(MATCH.*?)\n\n", PROMPT_TEMPLATE, re.DOTALL):
        print(f"   예제 {title[:28]:<30} {len(cypher)}자")
    print("\n핵심 코드 실행 기록에서 LLM이 쓴 Cypher:")
    log = (ROOT / "logs" / "runs" / "Q0033.txt").read_text(encoding="utf-8")
    for number, cypher in enumerate(re.findall(r"Generated Cypher:\n(.*?)\nFull Context:", log, re.DOTALL), start=1):
        print(f"   질문 {number}: {len(cypher)}자")


EXPERIMENTS = {
    "0": check, "1": experiment_1, "2": experiment_2, "3": experiment_3,
    "4": experiment_4, "5": experiment_5, "6": experiment_6,
}

# 인자가 없으면 전부, 번호를 주면 그 실험만 돌린다 (0은 확인)
for number in sys.argv[1:] or EXPERIMENTS:
    EXPERIMENTS[number]()
