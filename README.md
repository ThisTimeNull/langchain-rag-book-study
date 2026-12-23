# 질문 주도형 RAG 학습 프로젝트

책 **「랭체인으로 RAG 개발하기: VectorRAG & GraphRAG」**(서지영, 길벗, 2025)를 따라가며,
내가 질문하고, 코드로 확인하고, 설명으로 남기는 흐름으로 공부하는 저장소입니다.

| 구분 | 사용하는 것 |
|---|---|
| LLM | Groq(무료), Azure AI Foundry gpt-5.4-mini, OpenAI, DeepSeek |
| 임베딩 | 로컬 다국어 MiniLM(무료), Azure text-embedding-3-small |
| 프레임워크 | LangChain 1.x |
| 벡터 검색 | FAISS |
| GraphRAG | Neo4j (Homebrew로 설치) |

---

## 책 목차와 질문 번호

2026-12-18부터 책 순서대로 복습해서 2026-12-23에 1회독을 마쳤습니다. 장마다 관련 질문 번호를 적습니다.

| 장 | 내용 | 질문 번호 |
|---|---|---|
| 1 | RAG, VectorRAG, GraphRAG 개념 | Q0001~Q0004 |
| 2, 3 | OpenAI와 DeepSeek 모델 원리 | Q0018 |
| 4 | 환경, Neo4j, Cypher | Q0009 |
| 5.1 | 자동차 데이터로 VectorRAG (CSV, 마크다운) | Q0021 (이전 공부: Q0005~Q0007) |
| 5.2 | 웹 문서로 VectorRAG | Q0022 |
| 5.3 | PDF로 VectorRAG | Q0023 (이전 공부: Q0019) |
| 5.4 | 메모리(대화형) VectorRAG | Q0024 (이전 공부: Q0019) |
| 5.5 | 여러 파일로 VectorRAG | Q0025 |
| 5.6 | 라마인덱스로 같은 일 하기 | 건너뜀 (2026-12-19 결정) |
| 5.7 | VectorRAG가 맞지 않는 사례 | Q0026 (이전 공부: Q0015) |
| 6 | 같은 실습을 DeepSeek로 | 건너뜀 (2026-12-19 결정) |
| 7.1 | 랭체인에서 그래프 사용하기 (NetworkX) | Q0027 (현대자동차 글), Q0028 (책 예제 그대로) (이전 공부: Q0010, Q0012) |
| 7.2 | 축구 데이터 검색하기 (Neo4j, Cypher) | Q0029 (책 예제 그대로) (이전 공부: Q0009, Q0014) |
| 7.3 | PDF 파일 불러와서 검색하기 (Neo4j 벡터 인덱스) | Q0030 (책 예제 그대로) (이전 공부: Q0023) |
| 7.4 | 영화 데이터 검색하기 (한글 이름, CREATE와 MERGE) | Q0031 (책 예제 그대로) (이전 공부: Q0014) |
| 7.5 | 자동차 데이터 검색하기 (랭체인 없이 직접 짜기, 예제를 넣은 프롬프트) | Q0032 (책 예제 그대로) (이전 공부: Q0014) |
| 7.6 | 건강 데이터 검색하기 (직접 쓴 Cypher 프롬프트, 규칙과 예제와 허용값) | Q0033 (책 예제 그대로) (이전 공부: Q0014) |
| 8 | Copilot 검색과 일반 RAG 비교 | Q0034 (개념 정리) (이전 공부: Q0026) |
| 8 | RAG의 한계, 하이브리드 검색, CoT-RAG, 멀티모달 RAG | Q0035 (개념 정리) (이전 공부: Q0013, Q0026) |
| 8 | AI Agent와 강화학습 | Q0036 (개념 정리) (이전 공부: Q0003, Q0020) |
| 8 | RAG의 사회적 영향, 인간 삶의 변화 | 1회독에서 다루지 않음 |

### 1회독에서 남긴 것

- 5.6 라마인덱스와 6장 DeepSeek 실습은 건너뛰기로 했습니다.
- 8장의 사회적 영향과 인간 삶의 변화는 다루지 않았습니다.
- 8장은 개념만 정리했습니다. 도구를 골라 쓰는 Agent를 직접 만드는 실습은 하지 않았습니다.

---

## 핵심 워크플로우

```
 ① 질문한다            ② 코드로 검증한다        ③ 설명으로 남긴다
 ┌──────────────┐      ┌──────────────┐         ┌──────────────┐
 │ python ask.py│ ───▶ │ code/QNNNN.py │  ───▶  │explanations/  │
 │  "질문..."   │      │ 작성 후 실행   │         │ QNNNN-….md    │
 └──────┬───────┘      └──────────────┘         └──────────────┘
        │
        ▼  자동 기록
   logs/questions.md  (모든 질문이 번호·날짜·링크와 함께 한 표에)
```

질문 하나 = **번호(QNNNN) 하나** = 로그 1줄 + 설명 1개 + 코드 1개. 셋이 같은 번호로 연결됩니다.

Q0027부터는 **실행 기록**도 함께 남깁니다. `logs/runs/QNNNN.txt`에 화면 출력 전체가 들어 있어서, 코드를 직접 돌리지 않고도 실행 흐름을 처음부터 끝까지 읽을 수 있습니다. 설명 문서 맨 위에 기록으로 가는 링크가 있습니다.

---

## 시작하기

### 1) 새 질문 등록

```bash
python ask.py "RAG는 왜 필요한가?"                      # 기본
python ask.py "임베딩은 어떻게 동작해?" --slug embedding --tag concept
python ask.py "그래프 질의 개념만" --tag graphrag --no-code   # 코드 없이 설명만
```

실행하면 자동으로:
- `logs/questions.md` 표에 새 줄 추가
- `explanations/QNNNN-질문.md` 설명 스텁 생성
- `code/QNNNN_slug.py` 코드 스텁 생성 (`--no-code`면 생략)

### 2) 코드 작성하고 실행

생성된 `code/QNNNN_*.py`를 채운 뒤:

```bash
python code/QNNNN_slug.py
```

`config/settings.py`의 헬퍼(`get_openai_llm`, `get_deepseek_llm`, `get_embeddings`, `get_neo4j_graph`)를 import 해서 씁니다.

실행하면서 출력 전체를 파일로 남기려면 `record_run.py`를 씁니다.

```bash
python record_run.py QNNNN                # logs/runs/QNNNN.txt 에 저장 (같은 이름이 있으면 덮어씀)
python record_run.py QNNNN --experiments  # code/experiments/QNNNN_*.py 를 실행해 logs/runs/QNNNN-experiments.txt 에 저장
```

### 3) 설명 정리

`explanations/QNNNN-*.md`의 빈 섹션(한 줄 답 / 설명 / 코드와 연결)을 채웁니다.
→ 이 과정은 보통 Claude에게 "이 질문 설명 채워줘"라고 요청하면 됩니다.

---

## 폴더 구조

```
.
├── ask.py                # 질문 등록 헬퍼 (로그+설명+코드 자동 생성)
├── record_run.py         # 질문 코드를 실행하고 출력 전체를 logs/runs/ 에 저장
├── config/settings.py    # OpenAI/DeepSeek/Neo4j 공통 헬퍼
├── logs/
│   ├── questions.md      # 전체 질문 로그 (자동 갱신)
│   └── runs/             # 질문별 실행 기록 (QNNNN.txt와 QNNNN-experiments.txt, Q0027부터)
├── explanations/         # 질문별 설명 md (QNNNN-….md)
├── code/                 # 질문별 실행 코드 (QNNNN_….py). Q0027부터는 책의 흐름만 담은 핵심 코드
│   └── experiments/      # 책에 없는 확인과 실험 (QNNNN_experiments.py, Q0027부터)
├── data/                 # 실습용 원본 데이터 (hyundai/, pdf/, sample/ 등)
│   └── index/            # 코드가 만든 FAISS 인덱스 (git에서 뺌, 지우면 다시 만듦)
├── requirements.txt
└── env.sample            # API 키 템플릿 (cp env.sample .env)
```

---

## 환경

`.venv`와 `.env`는 이미 구성되어 있습니다. 새로 세팅한다면:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp env.sample .env      # GROQ_API_KEY 등 필요한 키를 입력
```

### Neo4j (GraphRAG 질문용)

이 맥은 Docker 없이 Homebrew로 Neo4j를 띄웁니다.

```bash
brew services start neo4j
```

브라우저는 http://localhost:7474 에서 엽니다. `.env`의 `NEO4J_*` 값을 맞춰 주세요.
