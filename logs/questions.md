# 질문 로그 (Question Log)

이 워크스페이스에서 내가 던진 모든 질문의 기록입니다. `ask.py`가 자동으로 추가합니다.

| 번호 | 날짜 | 질문 | 태그 | 설명 | 코드 |
|------|------|------|------|------|------|
| Q0001 | 2026-06-27 | RAG는 왜 필요한가? | concept | [설명](../explanations/Q0001-rag는-왜-필요한가.md) | [코드](../code/Q0001_why_rag.py) |
| Q0002 | 2026-06-27 | 랭체인(LangChain)이란 무엇인가? | concept | [설명](../explanations/Q0002-랭체인-langchain-이란-무엇인가.md) | — |
| Q0003 | 2026-06-27 | 랭체인은 Agent 개발용 프레임워크인가? (Chain vs Agent) | concept | [설명](../explanations/Q0003-랭체인은-agent-개발용-프레임워크인가-chain-vs-agent.md) | — |
| Q0004 | 2026-08-18 | 데이터베이스는 종류별로 언제 써야 하나? (정형DB, 문서DB, VectorDB, GraphDB 선택 기준) | concept | [설명](../explanations/Q0004-데이터베이스는-종류별로-언제-써야-하나-정형db-문서db-vectordb.md) | [코드](../code/Q0004_db_selection.py) |
| Q0005 | 2026-08-18 | FAISS란 무엇인가? (벡터 DB와 벡터 검색 라이브러리의 차이) | vectorrag | [설명](../explanations/Q0005-faiss란-무엇인가-벡터-db와-벡터-검색-라이브러리의-차이.md) | [코드](../code/Q0005_faiss.py) |
| Q0006 | 2026-08-18 | 랭체인은 실제로 어떻게 사용하나? (LCEL 파이프 \| 로 조립하기) | concept | [설명](../explanations/Q0006-랭체인은-실제로-어떻게-사용하나-lcel-파이프-로-조립하기.md) | [코드](../code/Q0006_lcel_basics.py) |
| Q0007 | 2026-08-27 | RAG 파이프라인을 처음부터 끝까지 직접 만들어보자 (로드→청킹→임베딩→저장→검색→답변) | vectorrag | [설명](../explanations/Q0007-rag-파이프라인을-처음부터-끝까지-직접-만들어보자-로드-청킹-임베딩-저.md) | [코드](../code/Q0007_rag_pipeline.py) |
| Q0008 | 2026-08-27 | RAG 품질은 어떻게 튜닝하나? (chunk_size, k, 임베딩 모델을 바꿔가며 측정하기) | vectorrag | [설명](../explanations/Q0008-rag-품질은-어떻게-튜닝하나-chunk_size-k-임베딩-모델을-바꿔.md) | [코드](../code/Q0008_rag_tuning.py) |
| Q0009 | 2026-09-05 | Cypher란 무엇이고 APOC은 뭔가? (그래프 질의 언어와 플러그인 라이브러리) | graphrag | [설명](../explanations/Q0009-cypher란-무엇이고-apoc은-뭔가-그래프-질의-언어와-플러그인-라이.md) | [코드](../code/Q0009_cypher_apoc.py) |
| Q0010 | 2026-09-05 | GraphRAG는 VectorRAG와 무엇이 다른가? (LLM으로 문서에서 그래프를 만들고 질의하기) | graphrag | [설명](../explanations/Q0010-graphrag는-vectorrag와-무엇이-다른가-llm으로-문서에서-.md) | [코드](../code/Q0010_graphrag_pipeline.py) |
| Q0011 | 2026-09-06 | GraphRAG가 이기는 데이터는 어떤 모양인가? (관계가 얽힌 문서로 다시 붙여보기) | graphrag | [설명](../explanations/Q0011-graphrag가-이기는-데이터는-어떤-모양인가-관계가-얽힌-문서로-다시.md) | [코드](../code/Q0011_graphrag_wins.py) |
| Q0012 | 2026-09-06 | LLM 추출이 이득인 경우는 언제인가? (비정형 문서에서 그래프 만들기) | graphrag | [설명](../explanations/Q0012-llm-추출이-이득인-경우는-언제인가-비정형-문서에서-그래프-만들기.md) | [코드](../code/Q0012_prose_extraction.py) |
| Q0013 | 2026-09-09 | 하이브리드 검색은 어떻게 하나? (벡터로 진입점을 찾고 그래프로 확장하기) | graphrag | [설명](../explanations/Q0013-하이브리드-검색은-어떻게-하나-벡터로-진입점을-찾고-그래프로-확장하기.md) | [코드](../code/Q0013_hybrid_search.py) |
| Q0014 | 2026-09-12 | LLM이 짠 Cypher가 틀렸을 때 어떻게 고쳐서 다시 실행하나? (검증과 재시도) | graphrag | [설명](../explanations/Q0014-llm이-짠-cypher가-틀렸을-때-어떻게-고쳐서-다시-실행하나-검증과.md) | [코드](../code/Q0014_cypher_repair.py) |
| Q0015 | 2026-09-12 | 전역 요약 질문은 왜 그래프가 이기나? (문서 전체를 세어야 답이 나오는 질문) | graphrag | [설명](../explanations/Q0015-전역-요약-질문은-왜-그래프가-이기나-문서-전체를-세어야-답이-나오는-질.md) | [코드](../code/Q0015_global_summary.py) |
| Q0016 | 2026-09-13 | 상호참조 해결은 어떻게 하나? (대명사를 실체로 바꾸고 나서 추출하기) | graphrag | [설명](../explanations/Q0016-상호참조-해결은-어떻게-하나-대명사를-실체로-바꾸고-나서-추출하기.md) | [코드](../code/Q0016_coreference.py) |
| Q0017 | 2026-09-13 | 규칙과 LLM을 섞어 추출하면? (규칙으로 긁고 남은 것만 LLM에 넘기기) | graphrag | [설명](../explanations/Q0017-규칙과-llm을-섞어-추출하면-규칙으로-긁고-남은-것만-llm에-넘기기.md) | [코드](../code/Q0017_hybrid_extraction.py) |
| Q0018 | 2026-09-13 | OpenAI와 DeepSeek 모델은 어떻게 다른가? (트랜스포머, 추론 모델, 오픈 가중치) | concept | [설명](../explanations/Q0018-openai와-deepseek-모델은-어떻게-다른가-트랜스포머-추론-모델.md) | [코드](../code/Q0018_model_internals.py) |
| Q0019 | 2026-09-13 | 진짜 PDF로 대화형 RAG를 만들면 어디서 깨지나? (논문 3편, 메모리, 출처) | vectorrag | [설명](../explanations/Q0019-진짜-pdf로-대화형-rag를-만들면-어디서-깨지나-논문-3편-메모리-출.md) | [코드](../code/Q0019_pdf_chat.py) |
| Q0020 | 2026-09-19 | 생성 단계는 어떻게 평가하나? (정답셋, LLM 채점, 반복 실행) | vectorrag | [설명](../explanations/Q0020-생성-단계는-어떻게-평가하나-정답셋-llm-채점-반복-실행.md) | [코드](../code/Q0020_generation_eval.py) |
| Q0021 | 2026-12-18 | 현대자동차 데이터로 기본 VectorRAG를 만들려면? (CSV, 마크다운, FAISS, 무료 LLM) | vectorrag | [설명](../explanations/Q0021-현대자동차-데이터로-기본-vectorrag를-만들려면-csv-마크다운-f.md) | [코드](../code/Q0021_hyundai_basic_rag.py) |
| Q0022 | 2026-12-19 | 웹 문서로 RAG를 만들면 무엇이 달라지나? (WebBaseLoader, 본문만 골라내기, 텍스트 분할) | vectorrag | [설명](../explanations/Q0022-웹-문서로-rag를-만들면-무엇이-달라지나-webbaseloader-본문.md) | [코드](../code/Q0022_hyundai_web_rag.py) |
| Q0023 | 2026-12-19 | PDF로 RAG를 만들면 무엇이 달라지나? (PyPDFLoader, 쪽 번호, 표, 영문 문서를 한국어로 묻기) | vectorrag | [설명](../explanations/Q0023-pdf로-rag를-만들면-무엇이-달라지나-pypdfloader-쪽-번호-.md) | [코드](../code/Q0023_hyundai_pdf_rag.py) |
| Q0024 | 2026-12-19 | 랭체인 메모리로 대화형 RAG를 만들려면? (InMemoryChatMessageHistory, RunnableWithMessageHistory, 질문 다시 쓰기) | vectorrag | [설명](../explanations/Q0024-랭체인-메모리로-대화형-rag를-만들려면-inmemorychatmessa.md) | [코드](../code/Q0024_hyundai_memory_rag.py) |
| Q0025 | 2026-12-19 | 여러 파일에서 데이터를 가져와 한 번에 검색하려면? (파일 종류별 로더, DirectoryLoader, 출처 메타데이터, 필터) | vectorrag | [설명](../explanations/Q0025-여러-파일에서-데이터를-가져와-한-번에-검색하려면-파일-종류별-로더-di.md) | [코드](../code/Q0025_hyundai_multi_file_rag.py) |
| Q0026 | 2026-12-19 | VectorRAG가 맞지 않는 질문은 무엇이고 대신 어떻게 하나? (집계는 Text-to-SQL, 약어와 고유명사는 키워드 검색과 하이브리드) | vectorrag | [설명](../explanations/Q0026-vectorrag가-맞지-않는-질문은-무엇이고-대신-어떻게-하나-집계는-.md) | [코드](../code/Q0026_vectorrag_limits.py) |
| Q0027 | 2026-12-19 | 랭체인에서 그래프를 쓰려면? (LLMGraphTransformer로 글에서 그래프 뽑기, NetworkX에 담기, GraphQAChain으로 묻기) | graphrag | [설명](../explanations/Q0027-랭체인에서-그래프를-쓰려면-llmgraphtransformer로-글에서-.md) | [코드](../code/Q0027_langchain_graph_basics.py) |
| Q0028 | 2026-12-20 | 책 7.1 예제를 그대로 따라 하면? (마리 퀴리 글로 그래프 만들고 묻기, 셀 순서대로 한 단계씩) | graphrag | [설명](../explanations/Q0028-책-7-1-예제를-그대로-따라-하면-마리-퀴리-글로-그래프-만들고-묻기-.md) | [코드](../code/Q0028_book_7_1_marie_curie.py) |
| Q0029 | 2026-12-20 | 책 7.2 예제를 그대로 따라 하면? (축구 데이터를 Neo4j에 넣고 GraphCypherQAChain으로 묻기, 셀 순서대로 한 단계씩) | graphrag | [설명](../explanations/Q0029-책-7-2-예제를-그대로-따라-하면-축구-데이터를-neo4j에-넣고-gr.md) | [코드](../code/Q0029_book_7_2_football.py) |
| Q0030 | 2026-12-21 | 책 7.3 예제를 그대로 따라 하면? (PDF를 조각내 Neo4j에 벡터로 넣고 검색하기, 셀 순서대로 한 단계씩) | graphrag | [설명](../explanations/Q0030-책-7-3-예제를-그대로-따라-하면-pdf를-조각내-neo4j에-벡터로-.md) | [코드](../code/Q0030_book_7_3_pdf_neo4j_vector.py) |
| Q0031 | 2026-12-22 | 책 7.4 예제를 그대로 따라 하면? (영화 데이터를 Neo4j에 넣고 한글 이름으로 묻기, 셀 순서대로 한 단계씩) | graphrag | [설명](../explanations/Q0031-책-7-4-예제를-그대로-따라-하면-영화-데이터를-neo4j에-넣고-한글.md) | [코드](../code/Q0031_book_7_4_movie.py) |
| Q0032 | 2026-12-22 | 책 7.5 예제를 그대로 따라 하면? (랭체인 없이 LLM 클라이언트와 Neo4j 드라이버로 자동차 데이터 묻기) | graphrag | [설명](../explanations/Q0032-책-7-5-예제를-그대로-따라-하면-랭체인-없이-llm-클라이언트와-ne.md) | [코드](../code/Q0032_book_7_5_car.py) |
| Q0033 | 2026-12-23 | 책 7.6 예제를 그대로 따라 하면? (건강 데이터를 Neo4j에 넣고 직접 쓴 프롬프트로 증상에 맞는 질병 묻기) | graphrag | [설명](../explanations/Q0033-책-7-6-예제를-그대로-따라-하면-건강-데이터를-neo4j에-넣고-직접.md) | [코드](../code/Q0033_book_7_6_health.py) |
| Q0034 | 2026-12-23 | Copilot은 어떻게 검색하나? (시맨틱 인덱스의 벡터 검색, Microsoft Graph API, 일반 RAG와 비교) | concept | [설명](../explanations/Q0034-copilot은-어떻게-검색하나-시맨틱-인덱스의-벡터-검색-microso.md) | — |
| Q0035 | 2026-12-23 | RAG 다음 단계는 무엇인가? (RAG의 한계, 하이브리드 검색, CoT-RAG, 멀티모달 RAG) | concept | [설명](../explanations/Q0035-rag-다음-단계는-무엇인가-rag의-한계-하이브리드-검색-cot-rag.md) | — |
| Q0036 | 2026-12-23 | AI Agent와 강화학습은 RAG를 어떻게 바꾸나? (검색 전략, 응답 품질, 멀티에이전트) | concept | [설명](../explanations/Q0036-ai-agent와-강화학습은-rag를-어떻게-바꾸나-검색-전략-응답-품질.md) | — |
