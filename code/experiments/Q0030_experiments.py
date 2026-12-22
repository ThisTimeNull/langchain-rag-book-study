"""
Q0030 실험 · 책 7.3에 없는 확인과 실험

먼저 code/Q0030_book_7_3_pdf_neo4j_vector.py를 실행해 조각을 Neo4j에 넣어 둔다.

    확인 1  임베딩 모델이 조각을 어디까지 읽는지
    확인 2  Neo4j 안에 무엇이 생겼는지
    확인 3  점수를 직접 계산해 보기
    실험 1  세 질문마다 검색이 고른 조각
    실험 2  문서에 없는 내용 묻기
    실험 3  조각을 작게 나눠 다시 넣고 묻기
    실험 4  같은 라벨에 다시 넣기

실행: .venv/bin/python code/experiments/Q0030_experiments.py
기록: logs/runs/Q0030-experiments.txt (python record_run.py Q0030 --experiments)
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)

import numpy as np
from langchain_classic.chains import RetrievalQAWithSourcesChain
from langchain_community.document_loaders import PyPDFLoader
from langchain_neo4j import Neo4jVector
from langchain_text_splitters import CharacterTextSplitter

from config.settings import DATA_DIR, get_groq_llm, get_local_embeddings, get_neo4j_graph

PDF_PATH = DATA_DIR / "book" / "차세대 한국형 스마트팜 개발.pdf"
BOOK_QUESTIONS = ["스마트팜이란?", "스마트팜을 위한 ICT 기술은?", "스마트팜을 위한 ICT 기기는 어떤 것들이 있어?"]
TEST_LABEL, TEST_INDEX = "SmartFarmChunkTest", "smartfarm_vector_test"  # 실험 3~4에서 만들었다가 지운다

graph = get_neo4j_graph()
llm = get_groq_llm()
embeddings = get_local_embeddings("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
# 핵심 코드가 넣어 둔 조각과 인덱스에 연결만 한다. 임베딩을 다시 계산하지 않는다.
db = Neo4jVector.from_existing_index(embeddings, graph=graph, node_label="SmartFarmChunk", index_name="smartfarm_vector")
pages = PyPDFLoader(str(PDF_PATH)).load()
for page in pages:
    page.metadata["source"] = f"data/book/{PDF_PATH.name}"


def section(title: str):
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def token_lengths(chunks) -> list[int]:
    tokenizer = embeddings.client.tokenizer  # embeddings 안에 든 SentenceTransformer의 토크나이저
    return [len(tokenizer(c.page_content, verbose=False)["input_ids"]) for c in chunks]


def count_nodes(label: str) -> int:
    return graph.query(f"MATCH (n:`{label}`) RETURN count(n) AS c")[0]["c"]


def drop_test_store():
    graph.query(f"MATCH (n:`{TEST_LABEL}`) DETACH DELETE n")
    graph.query(f"DROP INDEX `{TEST_INDEX}` IF EXISTS")


def show_hits(store, question: str, k: int = 4):
    hits = store.similarity_search_with_score(question, k=k)
    print(f"\n검색: {question}")
    for doc, score in hits:
        text = " ".join(doc.page_content.split())
        print(f"   점수 {score:.4f} | {doc.metadata['page'] + 1}쪽 | {len(doc.page_content):4d}자 | {text[:40]}…")
    return hits


def ask(store, question: str):
    chain = RetrievalQAWithSourcesChain.from_chain_type(llm, chain_type="stuff", retriever=store.as_retriever())
    response = chain.invoke({"question": question}, return_only_outputs=True)
    print(f"답변: {response['answer'].strip()}")
    print(f"출처: {response['sources'] or '(없음)'}")


# --- 확인 1 ------------------------------------------------------------------
section("확인 1. 임베딩 모델이 조각을 어디까지 읽는지")
page_chunks = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0).split_documents(pages)
print(f"이 모델이 읽는 길이: 조각마다 앞의 {embeddings.client.max_seq_length}토큰")
print(f"조각별 토큰 수: {token_lengths(page_chunks)}")
print(f"쪽마다 든 빈 줄 수: {[p.page_content.count(chr(10) * 2) for p in pages]}")

# --- 확인 2 ------------------------------------------------------------------
section("확인 2. Neo4j 안에 무엇이 생겼는지")
print("노드 하나의 속성:", graph.query(
    "MATCH (c:SmartFarmChunk) WITH c ORDER BY c.page LIMIT 1 "
    "RETURN [k IN keys(c) WHERE k <> 'embedding'] AS properties, size(c.embedding) AS embedding, size(c.text) AS text"
))
print("벡터 인덱스:", graph.query(
    "SHOW INDEXES YIELD name, type, labelsOrTypes, properties, options WHERE name = 'smartfarm_vector' "
    "RETURN name, labelsOrTypes, properties, options.indexConfig AS config"
))
print("조각 노드에 붙은 관계:", graph.query("MATCH (c:SmartFarmChunk)-[r]-() RETURN count(r) AS count"))

# --- 확인 3 ------------------------------------------------------------------
section("확인 3. 점수를 직접 계산해 보기")
query = "스마트팜을 위한 ICT 기술은?"
top_doc, top_score = show_hits(db, query, k=5)[0]
a = np.array(embeddings.embed_query(query))
b = np.array(graph.query(
    "MATCH (c:SmartFarmChunk) WHERE c.page = $page RETURN c.embedding AS e", params={"page": top_doc.metadata["page"]}
)[0]["e"])
cosine = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
print(f"\n코사인 유사도 {cosine:.4f} → (1 + {cosine:.4f}) / 2 = {(1 + cosine) / 2:.4f} (Neo4j가 준 점수 {top_score:.4f})")

# --- 실험 1 ------------------------------------------------------------------
section("실험 1. 세 질문마다 검색이 고른 조각")
for question in BOOK_QUESTIONS:
    show_hits(db, question)

# --- 실험 2 ------------------------------------------------------------------
section("실험 2. 문서에 없는 내용 묻기")
# 앞 질문은 주제는 같지만 PDF에 답이 없고, 뒤 질문은 주제부터 다르다.
for question in ["스마트팜 온실 한 동을 짓는 데 드는 비용은 얼마야?", "Manchester United에 소속된 선수를 알려줘"]:
    show_hits(db, question)
    ask(db, question)

# --- 실험 3 ------------------------------------------------------------------
section("실험 3. 조각을 작게 나눠 다시 넣고 묻기")
# 구분자를 줄바꿈 하나로 바꾸면 쪽 안에서도 자른다. 한 조각을 300자 아래로 둔다.
small_chunks = CharacterTextSplitter(separator="\n", chunk_size=300, chunk_overlap=0).split_documents(pages)
lengths = [len(c.page_content) for c in small_chunks]
tokens = token_lengths(small_chunks)
print(f"조각 {len(small_chunks)}개, 길이 {min(lengths)}~{max(lengths)}자, 토큰 {min(tokens)}~{max(tokens)}개")
print(f"{embeddings.client.max_seq_length}토큰을 넘는 조각: {sum(t > embeddings.client.max_seq_length for t in tokens)}개")
drop_test_store()
small_db = Neo4jVector.from_documents(small_chunks, embeddings, graph=graph, node_label=TEST_LABEL, index_name=TEST_INDEX)
for question in BOOK_QUESTIONS:
    show_hits(small_db, question)
    ask(small_db, question)

# --- 실험 4 ------------------------------------------------------------------
section("실험 4. 같은 라벨에 다시 넣기")
before = count_nodes(TEST_LABEL)
Neo4jVector.from_documents(small_chunks, embeddings, graph=graph, node_label=TEST_LABEL, index_name=TEST_INDEX)
after_same = count_nodes(TEST_LABEL)
print(f"① 같은 조각 {len(small_chunks)}개를 한 번 더 넣기: 노드 {before}개 → {after_same}개")
Neo4jVector.from_documents(page_chunks, embeddings, graph=graph, node_label=TEST_LABEL, index_name=TEST_INDEX)
print(f"② 쪽 단위 조각 {len(page_chunks)}개를 같은 라벨에 넣기: 노드 {after_same}개 → {count_nodes(TEST_LABEL)}개")
show_hits(small_db, query)
drop_test_store()
print(f"\n실험용 {TEST_LABEL} 노드와 인덱스를 지웠다 (남은 노드 {count_nodes(TEST_LABEL)}개)")
