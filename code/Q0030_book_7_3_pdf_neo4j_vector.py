"""
Q0030 · 책 7.3 예제를 그대로 따라 하면? (PDF를 조각내 Neo4j에 벡터로 넣고 검색하기)

    1. PDF를 읽는다                              (책 셀 2)
    2. 조각으로 나눈다                            (책 셀 2)
    3. 조각을 임베딩해 Neo4j에 넣는다              (책 셀 2)
    4. 질문과 비슷한 조각을 찾는다                 (책 셀 2)
    5. RetrievalQAWithSourcesChain을 만든다      (책 셀 3)
    6. 질문한다                                  (책 셀 3~5)

실행: .venv/bin/python code/Q0030_book_7_3_pdf_neo4j_vector.py
기록: logs/runs/Q0030.txt
실험: code/experiments/Q0030_experiments.py (책에 없는 확인과 실험)
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Neo4j가 벡터 검색마다 보내는 "곧 없어질 기능" 알림을 끈다. 결과와는 관계가 없다.
logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)

from langchain_classic.chains import RetrievalQAWithSourcesChain
from langchain_community.document_loaders import PyPDFLoader
from langchain_neo4j import Neo4jVector
from langchain_text_splitters import CharacterTextSplitter

from config.settings import DATA_DIR, get_groq_llm, get_local_embeddings, get_neo4j_graph

PDF_PATH = DATA_DIR / "book" / "차세대 한국형 스마트팜 개발.pdf"

# 1. PDF를 읽는다. 쪽마다 Document가 하나씩 생긴다
# 책: loader = PyPDFLoader("d:/data/차세대 한국형 스마트팜 개발.pdf")
#     documents = loader.load()
pages = PyPDFLoader(str(PDF_PATH)).load()
for page in pages:
    page.metadata["source"] = f"data/book/{PDF_PATH.name}"  # 출처로 쓰일 값. 긴 절대 경로를 짧게 바꾼다
print(f"1. {len(pages)}쪽: {[len(p.page_content) for p in pages]}자")

# 2. 조각으로 나눈다
# 책: text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
#     docs = text_splitter.split_documents(documents)
text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
chunks = text_splitter.split_documents(pages)
# 이 분할기는 빈 줄에서만 자른다. 이 PDF에는 빈 줄이 없어서 조각이 쪽과 같다
print(f"2. 조각 {len(chunks)}개: {[len(c.page_content) for c in chunks]}자")

# 3. 조각을 임베딩해 Neo4j에 넣는다
# 책: embeddings = OpenAIEmbeddings()
embeddings = get_local_embeddings("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
# 책: db = Neo4jVector.from_documents(docs, embeddings, url=url, username=username, password=password, database="neo4j")
# from_documents 한 줄이 ① 조각마다 임베딩을 계산하고 ② 벡터 인덱스를 만들고 ③ 조각을 노드로 넣는다.
# 조각의 글이 같으면 같은 노드로 보기 때문에 다시 실행해도 노드가 늘지 않는다.
graph = get_neo4j_graph()  # 접속 정보를 .env에서 읽는다
db = Neo4jVector.from_documents(
    chunks,
    embeddings,
    graph=graph,
    node_label="SmartFarmChunk",    # 책은 기본값 "Chunk". 다른 실습과 섞이지 않게 이름을 준다
    index_name="smartfarm_vector",  # 책은 기본값 "vector"
)
print("3. Neo4j 노드 수:", graph.query("MATCH (c:SmartFarmChunk) RETURN count(c) AS count"))

# 4. 질문과 비슷한 조각을 찾는다. LLM은 쓰지 않는다
query = "스마트팜을 위한 ICT 기술은?"
# 책: docs_with_score = db.similarity_search_with_score(query, k=5)
docs_with_score = db.similarity_search_with_score(query, k=5)
print(f"4. '{query}'와 비슷한 조각 {len(docs_with_score)}개 (점수가 높을수록 비슷하다)")
for doc, score in docs_with_score:
    print(f"   점수 {score:.4f} | {doc.metadata['page'] + 1}쪽 | {' '.join(doc.page_content.split())[:40]}…")

# 5. 체인을 만든다
# 책: retriever = db.as_retriever()
retriever = db.as_retriever()  # 질문을 주면 조각 4개를 돌려주는 검색기
# 책: chain = RetrievalQAWithSourcesChain.from_chain_type(ChatOpenAI(temperature=0), chain_type="stuff", retriever=retriever)
# 이 체인은 ① 검색기로 조각을 가져와 ② 조각 전부와 질문을 프롬프트 하나에 넣고(stuff) ③ LLM에게 답과 출처를 쓰게 한다.
chain = RetrievalQAWithSourcesChain.from_chain_type(get_groq_llm(), chain_type="stuff", retriever=retriever)

# 6. 질문한다
for question in ["스마트팜이란?", "스마트팜을 위한 ICT 기술은?", "스마트팜을 위한 ICT 기기는 어떤 것들이 있어?"]:
    # 책: chain.invoke({"question": query}, return_only_outputs=True)
    response = chain.invoke({"question": question}, return_only_outputs=True)
    print(f"\n6. 질문: {question}")
    print(f"답변: {response['answer'].strip()}")
    print(f"출처: {response['sources'] or '(없음)'}")  # 체인이 답에서 'SOURCES:' 뒤 한 줄을 떼어 낸 것
