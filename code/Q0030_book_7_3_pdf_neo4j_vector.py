"""
Q0030 · 책 7.3 예제를 그대로 따라 하면? (PDF를 조각내 Neo4j에 벡터로 넣고 검색하기, 셀 순서대로 한 단계씩)

책 7장 3단계. 7.2는 Cypher로 만든 그래프에 Cypher로 물었다. 7.3은 다시 방향이 다르다.
PDF를 조각내 임베딩하고, 그 조각을 Neo4j에 노드로 넣어 벡터 검색을 한다.
관계는 하나도 만들지 않는다. Neo4j를 5장의 FAISS 자리에 놓은 VectorRAG다.

책의 셀 2는 한 셀에서 다섯 가지 일을 한다. 여기서는 다섯 단계로 나눴다.

    [셀 2-1] PDF 읽기
    [셀 2-2] 조각으로 나누기
    [셀 2-3] 임베딩 모델 준비하기
    [셀 2-4] 조각을 Neo4j에 넣기 (Neo4jVector)
    [확인]   Neo4j 안에 무엇이 생겼는지 Cypher로 보기 (책에 없는 단계)
    [셀 2-5] 질문과 비슷한 조각 찾기 (점수와 함께)
    [셀 3]   RetrievalQAWithSourcesChain 만들고 첫 질문 하기
    [셀 4~5] 질문 두 개 더
    [실험 1~4] 검색이 고른 조각 보기, 문서에 없는 질문, 조각 크기 바꾸기, 같은 라벨에 다시 넣기 (책에 없는 단계)

실행: .venv/bin/python code/Q0030_book_7_3_pdf_neo4j_vector.py
      .venv/bin/python code/Q0030_book_7_3_pdf_neo4j_vector.py --step       # 단계마다 멈춘다. Enter로 넘어간다
      .venv/bin/python code/Q0030_book_7_3_pdf_neo4j_vector.py --rebuild    # 넣어 둔 조각을 지우고 다시 넣는다
      .venv/bin/python code/Q0030_book_7_3_pdf_neo4j_vector.py "3세대 스마트팜의 목표는?"
      python record_run.py Q0030                                           # 실행하면서 출력 전체를 logs/runs/Q0030.txt에 남긴다
필요: Neo4j 실행(brew services start neo4j), .env의 NEO4J_*와 GROQ_API_KEY,
      data/book/차세대 한국형 스마트팜 개발.pdf (책의 예제 저장소 VectorRAG/files/ 에 있다)

책과 다른 점 (코드 안에서 '책:'으로 표시했다)
  - LLM      책은 ChatOpenAI 기본 모델, 여기는 Groq 무료 모델
  - 임베딩    책은 OpenAIEmbeddings(1536차원), 여기는 무료 로컬 모델(384차원, 128토큰까지만 읽는다)
  - 이름      책은 Neo4jVector의 기본 이름(노드 라벨 Chunk, 인덱스 vector)을 쓴다.
              여기는 다른 실습과 섞이지 않게 이름을 따로 준다
  - 다시 실행  책의 셀은 실행할 때마다 임베딩을 다시 계산한다. 여기는 넣어 둔 조각이 있으면 다시 쓴다
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Neo4j 2026 버전은 벡터 검색을 할 때마다 "db.index.vector.queryNodes는 곧 없어지고 SEARCH로 바뀐다"는
# 알림을 보낸다. 랭체인이 아직 옛 프로시저를 쓰기 때문이다. 검색마다 긴 줄이 찍혀서 이 알림만 끈다.
logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)

import numpy as np
from langchain_classic.chains import RetrievalQAWithSourcesChain
from langchain_community.document_loaders import PyPDFLoader
from langchain_neo4j import Neo4jVector
from langchain_text_splitters import CharacterTextSplitter

from config.settings import DATA_DIR, get_groq_llm, get_local_embeddings, get_neo4j_graph

PDF_PATH = DATA_DIR / "book" / "차세대 한국형 스마트팜 개발.pdf"

# 5장(Q0021~Q0026)에서 쓴 것과 같은 무료 다국어 임베딩 모델
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# 이 파일이 Neo4j에 만드는 노드 라벨과 벡터 인덱스 이름. 지울 때 이 이름만 지운다.
NODE_LABEL = "SmartFarmChunk"
INDEX_NAME = "smartfarm_vector"
# [실험 3~4]에서 잠깐 만들었다가 지우는 이름
TEST_LABEL = "SmartFarmChunkTest"
TEST_INDEX = "smartfarm_vector_test"

# 책의 [셀 2] 검색 질문
SEARCH_QUERY = "스마트팜을 위한 ICT 기술은?"

# 책과 같은 질문 세 개 ([셀 3], [셀 4], [셀 5])
BOOK_QUESTIONS = [
    "스마트팜이란?",
    "스마트팜을 위한 ICT 기술은?",
    "스마트팜을 위한 ICT 기기는 어떤 것들이 있어?",
]

# [실험 2]에서 묻는 질문. 앞의 것은 주제는 같지만 PDF에 답이 없고, 뒤의 것은 주제부터 다르다.
OFF_DOCUMENT_QUESTIONS = [
    "스마트팜 온실 한 동을 짓는 데 드는 비용은 얼마야?",
    "Manchester United에 소속된 선수를 알려줘",
]

STEP_MODE = False


def cell(name: str, title: str, watch: str, first: bool = False):
    """단계 제목과 '볼 것'을 출력한다. --step이면 앞 단계 결과를 읽을 시간을 준다."""
    if STEP_MODE and not first:
        input("\n(Enter를 누르면 다음 단계로 넘어갑니다) ")
    print(f"\n{'=' * 70}\n[{name}] {title}\n{'=' * 70}")
    print(f"  볼 것: {watch}\n")


def head(text: str, n: int = 45) -> str:
    """조각의 앞부분을 한 줄로 보여 준다. PDF에서 온 특수 공백(\\xa0)은 보통 공백으로 바꾼다."""
    return " ".join(text.split())[:n]


def show_token_lengths(chunks, embeddings):
    """조각마다 토큰 수를 세어, 임베딩 모델이 읽는 길이를 넘는 조각을 알려 준다."""
    model = embeddings.client  # 안에 든 SentenceTransformer
    limit = model.max_seq_length
    lengths = [len(model.tokenizer(c.page_content, verbose=False)["input_ids"]) for c in chunks]
    over = sum(n > limit for n in lengths)
    print(f"  이 임베딩 모델은 조각마다 앞의 {limit}토큰까지만 읽는다")
    print(f"  조각별 토큰 수: {lengths if len(lengths) <= 10 else f'{min(lengths)}~{max(lengths)}'}")
    print(f"  {limit}토큰을 넘어 뒷부분이 벡터에 반영되지 않는 조각: {over}개 / {len(chunks)}개")


def count_nodes(graph, label: str) -> int:
    return graph.query(f"MATCH (n:`{label}`) RETURN count(n) AS c")[0]["c"]


def drop_store(graph, label: str, index: str):
    """이 파일이 만든 라벨의 노드와 인덱스만 지운다. 다른 실습의 데이터는 건드리지 않는다."""
    graph.query(f"MATCH (n:`{label}`) DETACH DELETE n")
    graph.query(f"DROP INDEX `{index}` IF EXISTS")


def show_hits(store, question: str, k: int = 4):
    """질문과 비슷한 조각 k개를 찾아 점수, 쪽 번호, 앞부분을 보여 준다."""
    hits = store.similarity_search_with_score(question, k=k)
    print(f"  질문: {question}")
    print(f"  찾은 조각 {len(hits)}개 (k={k})")
    for doc, score in hits:
        page = doc.metadata.get("page", 0) + 1
        print(f"    점수 {score:.4f} | {page}쪽 | {len(doc.page_content):4d}자 | {head(doc.page_content)}…")
    return hits


def make_chain(llm, store):
    # 책: retriever = db.as_retriever()
    # as_retriever()는 벡터 저장소를 "질문을 주면 문서 목록을 돌려주는 검색기"로 감싼다. 기본으로 4개를 가져온다.
    retriever = store.as_retriever()
    # 책: chain = RetrievalQAWithSourcesChain.from_chain_type(ChatOpenAI(temperature=0), chain_type="stuff", retriever=retriever)
    # 이 체인이 하는 일은 세 가지다.
    #   ① retriever로 조각을 가져온다                      (LLM을 쓰지 않는다)
    #   ② 조각 전부와 질문을 프롬프트 하나에 채워 넣는다     (chain_type="stuff", 그대로 다 넣는다는 뜻)
    #   ③ LLM이 답과 출처(SOURCES)를 함께 쓴다             (LLM 호출 한 번)
    # 랭체인 1.x에서는 예전 체인들이 langchain_classic 패키지로 옮겨 갔다. 책은 from langchain.chains 로 가져온다.
    return RetrievalQAWithSourcesChain.from_chain_type(llm, chain_type="stuff", retriever=retriever)


def ask(chain, question: str):
    print(f"  질문: {question}")
    # 책: response = chain.invoke({"question": query})
    response = chain.invoke({"question": question}, return_only_outputs=True)
    print(f"  답변: {response['answer'].strip()}")
    print(f"  출처: {response['sources'] or '(없음)'}")
    # 체인은 LLM이 쓴 글에서 "SOURCES:"라는 글자를 찾아, 그 뒤 한 줄을 출처로 떼어 낸다.
    # 모델이 그 형식을 지키지 않으면 출처는 비고, 출처로 쓴 글은 답 안에 그대로 남는다.
    if not response["sources"].strip("* ") and "SOURCES" in response["answer"].upper():
        print("  (답 안에 SOURCES가 있지만 'SOURCES:' 꼴이 아니라서 체인이 출처를 떼어 내지 못했다)")
    return response


def run_experiments(graph, llm, embeddings, store, chain, pages):
    # --- [실험 1] 검색이 고른 조각 보기 ------------------------------------------
    cell("실험 1", "세 질문마다 검색이 고른 조각 보기",
         "질문이 달라질 때 가져오는 조각이 달라지는지. 체인의 검색기는 4개를 가져오고, 조각은 모두 4개다.")
    for question in BOOK_QUESTIONS:
        show_hits(store, question, k=4)
        print()
    print("  세 질문 모두 같은 4쪽을 가져온다. 순서만 다르다. 이 PDF에서는 검색이 아무것도 걸러 내지 않는다.")

    # --- [실험 2] 문서에 없는 내용 묻기 ------------------------------------------
    cell("실험 2", "문서에 없는 내용 묻기",
         "주제가 다른 질문의 점수가 얼마나 낮은지, 그리고 체인이 모른다고 답하는지.")
    for question in OFF_DOCUMENT_QUESTIONS:
        show_hits(store, question, k=4)
        ask(chain, question)
        print()
    print("  벡터 검색은 관련이 없어도 가장 가까운 조각 k개를 늘 돌려준다. '찾지 못함'이라는 결과가 없다.")

    # --- [실험 3] 조각을 작게 나눠 다시 넣기 ---------------------------------------
    cell("실험 3", "조각을 작게 나눠 다시 넣고 검색하기",
         "조각 수, 그리고 질문마다 고른 조각이 달라지는지. 줄바꿈(\\n)에서 자르고 한 조각을 300자 아래로 둔다.")
    # [셀 2-2]에서 조각이 쪽과 같았던 까닭은 구분자였다. separator를 줄바꿈 하나로 바꾸면 쪽 안에서도 자른다.
    small_splitter = CharacterTextSplitter(separator="\n", chunk_size=300, chunk_overlap=0)
    small_chunks = small_splitter.split_documents(pages)
    print(f"  조각 {len(small_chunks)}개, 길이 {min(len(c.page_content) for c in small_chunks)}~"
          f"{max(len(c.page_content) for c in small_chunks)}자")
    show_token_lengths(small_chunks, embeddings)
    drop_store(graph, TEST_LABEL, TEST_INDEX)  # 앞선 실행이 중간에 멈췄을 때 남은 것을 치운다
    small_store = Neo4jVector.from_documents(
        small_chunks, embeddings, graph=graph, node_label=TEST_LABEL, index_name=TEST_INDEX
    )
    print(f"  Neo4j에 넣은 {TEST_LABEL} 노드: {count_nodes(graph, TEST_LABEL)}개\n")
    small_chain = make_chain(llm, small_store)
    for question in BOOK_QUESTIONS:
        show_hits(small_store, question, k=4)
        ask(small_chain, question)
        print()

    # --- [실험 4] 같은 라벨에 다시 넣기 ------------------------------------------
    cell("실험 4", "같은 라벨에 다시 넣기 (책의 셀 2를 다시 실행한 상황)",
         "같은 조각을 또 넣으면 노드가 늘어나는지. 다르게 나눈 조각을 넣으면 어떻게 되는지.")
    # from_documents는 조각의 글을 md5로 바꾼 값을 id로 삼고, MERGE(있으면 그대로 두고 없으면 만든다)로 넣는다.
    before = count_nodes(graph, TEST_LABEL)
    Neo4jVector.from_documents(
        small_chunks, embeddings, graph=graph, node_label=TEST_LABEL, index_name=TEST_INDEX
    )
    after_same = count_nodes(graph, TEST_LABEL)
    print(f"  ① 같은 조각 {len(small_chunks)}개를 한 번 더 넣기: 노드 {before}개 → {after_same}개")
    # 이번에는 [셀 2-2]처럼 쪽 단위로 나눈 조각을 같은 라벨에 넣는다. 조각 크기를 바꿔 셀을 다시 실행한 상황이다.
    page_chunks = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0).split_documents(pages)
    Neo4jVector.from_documents(
        page_chunks, embeddings, graph=graph, node_label=TEST_LABEL, index_name=TEST_INDEX
    )
    after_other = count_nodes(graph, TEST_LABEL)
    print(f"  ② 다르게 나눈 조각 {len(page_chunks)}개를 같은 라벨에 넣기: 노드 {after_same}개 → {after_other}개\n")
    show_hits(small_store, SEARCH_QUERY, k=4)
    print("\n  글이 같으면 id가 같아서 노드가 늘지 않는다. 글이 다르면 옛 조각 옆에 새 조각이 쌓인다.")
    print("  조각 크기를 바꿔 다시 넣을 때는 옛 조각을 먼저 지워야 한다 (pre_delete_collection=True 또는 직접 삭제).")
    drop_store(graph, TEST_LABEL, TEST_INDEX)
    print(f"  실험용 {TEST_LABEL} 노드와 {TEST_INDEX} 인덱스를 지웠다 (남은 노드 {count_nodes(graph, TEST_LABEL)}개)")


def main():
    global STEP_MODE
    args = sys.argv[1:]
    STEP_MODE = "--step" in args
    rebuild = "--rebuild" in args
    questions = [a for a in args if not a.startswith("--")] or BOOK_QUESTIONS

    # --- [셀 2-1] PDF 읽기 -----------------------------------------------------
    cell("셀 2-1", "PDF 읽기",
         "쪽마다 Document가 하나씩 생긴다. 쪽수와 쪽별 글자 수를 본다.", first=True)
    # 책: loader = PyPDFLoader("d:/data/차세대 한국형 스마트팜 개발.pdf")
    loader = PyPDFLoader(str(PDF_PATH))
    # 책: documents = loader.load()
    pages = loader.load()
    # 로더는 넘겨받은 경로를 metadata의 source에 그대로 적는다. 체인이 이 값을 출처로 쓴다.
    # 긴 절대 경로 대신 저장소 기준 경로(data/book/…)가 남도록 바꿔 둔다.
    for page in pages:
        page.metadata["source"] = str(PDF_PATH.relative_to(DATA_DIR.parent))
    print(f"  {PDF_PATH.name}: {len(pages)}쪽")
    for page in pages:
        print(f"    {page.metadata['page'] + 1}쪽 {len(page.page_content):4d}자 | {head(page.page_content)}…")
    print(f"\n  metadata 예: source={pages[0].metadata['source']}, page={pages[0].metadata['page']} (쪽 번호는 0부터 센다)")

    # --- [셀 2-2] 조각으로 나누기 ------------------------------------------------
    cell("셀 2-2", "조각으로 나누기",
         "chunk_size=1000을 줬는데 조각 수가 쪽수와 같은지. 쪽이 모두 1000자보다 짧다.")
    # 책: text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    # CharacterTextSplitter는 구분자(기본값 "\n\n", 빈 줄)에서만 자른다. 자른 토막을 chunk_size가 찰 때까지 다시 붙인다.
    # 5장에서 쓴 RecursiveCharacterTextSplitter와 달리 구분자를 바꿔 가며 더 잘게 자르지는 않는다.
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    # 책: docs = text_splitter.split_documents(documents)
    chunks = text_splitter.split_documents(pages)
    print(f"  조각 {len(chunks)}개: {[len(c.page_content) for c in chunks]}자")
    print(f"  쪽마다 든 빈 줄(\\n\\n) 수: {[p.page_content.count(chr(10) * 2) for p in pages]}")
    print("  split_documents는 쪽을 넘어 합치지 않는다. 쪽 안에 빈 줄도 없어서 자를 곳이 없었다. 그래서 조각 = 쪽이다.")

    # --- [셀 2-3] 임베딩 모델 준비하기 --------------------------------------------
    cell("셀 2-3", "임베딩 모델 준비하기",
         "벡터의 차원 수, 그리고 조각이 모델이 읽는 길이를 넘는지.")
    # 책: embeddings = OpenAIEmbeddings()   (text-embedding-ada-002, 1536차원, 8191토큰까지 읽는다)
    embeddings = get_local_embeddings(EMBED_MODEL)
    dimension = len(embeddings.embed_query("스마트팜"))
    print(f"  모델: {EMBED_MODEL}")
    print(f"  벡터 차원: {dimension}")
    show_token_lengths(chunks, embeddings)

    # --- [셀 2-4] 조각을 Neo4j에 넣기 --------------------------------------------
    cell("셀 2-4", "조각을 Neo4j에 넣기 (Neo4jVector)",
         "조각 하나가 노드 하나가 된다. 노드 수가 조각 수와 같은지.")
    # 책: url, username, password를 코드에 적고 Neo4jVector.from_documents(..., url=url, username=username, password=password, database="neo4j")
    # 여기는 .env에서 읽어 만든 연결(graph)을 넘긴다. 비밀번호를 코드에 적지 않으려는 것이다.
    graph = get_neo4j_graph()
    existing = count_nodes(graph, NODE_LABEL)
    if existing and rebuild:
        drop_store(graph, NODE_LABEL, INDEX_NAME)
        print(f"  기존 {NODE_LABEL} 노드 {existing}개와 인덱스를 지웠다")
        existing = 0
    if existing:
        # 이미 넣어 둔 조각과 인덱스에 연결만 한다. 임베딩을 다시 계산하지 않는다.
        store = Neo4jVector.from_existing_index(
            embeddings, graph=graph, node_label=NODE_LABEL, index_name=INDEX_NAME
        )
        print(f"  넣어 둔 조각을 다시 쓴다 (--rebuild를 주면 새로 넣는다)")
    else:
        # 책: db = Neo4jVector.from_documents(docs, embeddings, url=url, username=username, password=password, database="neo4j")
        # from_documents가 하는 일: ① 조각마다 임베딩을 계산한다 ② 벡터 인덱스를 만든다 ③ 조각을 노드로 넣는다.
        # node_label과 index_name을 주지 않으면 책처럼 "Chunk"와 "vector"가 된다.
        store = Neo4jVector.from_documents(
            chunks, embeddings, graph=graph, node_label=NODE_LABEL, index_name=INDEX_NAME
        )
        print("  조각을 임베딩해 Neo4j에 넣었다")
    print(f"  {NODE_LABEL} 노드: {count_nodes(graph, NODE_LABEL)}개")

    # --- [확인] Neo4j 안에 무엇이 생겼는지 보기 (책에 없는 단계) -------------------
    cell("확인", "Neo4j 안에 무엇이 생겼는지 Cypher로 보기",
         "노드의 속성, 벡터 인덱스의 설정, 그리고 관계가 몇 개인지.")
    row = graph.query(
        f"MATCH (c:`{NODE_LABEL}`) WITH c ORDER BY c.page LIMIT 1 "
        "RETURN [k IN keys(c) WHERE k <> 'embedding'] AS properties, size(c.embedding) AS dimension, "
        "c.page AS page, size(c.text) AS length"
    )[0]
    print(f"  노드 하나의 속성: {sorted(row['properties'])} + embedding")
    print(f"    text는 조각의 글({row['length']}자), embedding은 숫자 {row['dimension']}개, 나머지는 PDF의 metadata다")
    for index in graph.query(
        "SHOW INDEXES YIELD name, type, labelsOrTypes, properties, options WHERE type = 'VECTOR' "
        "RETURN name, labelsOrTypes, properties, options.indexConfig AS config"
    ):
        print(f"  벡터 인덱스: {index['name']} | 라벨 {index['labelsOrTypes']} | 속성 {index['properties']}")
        print(f"    설정: {index['config']}")
    relationships = graph.query(f"MATCH (c:`{NODE_LABEL}`)-[r]-() RETURN count(r) AS c")[0]["c"]
    print(f"  {NODE_LABEL} 노드에 붙은 관계: {relationships}개")
    print("  관계가 없다. 그래프 데이터베이스에 넣었지만, 쓰는 방식은 벡터 저장소다.")

    # --- [셀 2-5] 질문과 비슷한 조각 찾기 -----------------------------------------
    cell("셀 2-5", "질문과 비슷한 조각 찾기 (점수와 함께)",
         "k=5를 줬는데 몇 개가 나오는지. 점수가 큰 것부터 나오는지.")
    # 책: docs_with_score = db.similarity_search_with_score(query, k=5)
    # 질문을 임베딩한 뒤, 벡터 인덱스에서 가장 가까운 노드 k개를 찾는다. LLM은 쓰지 않는다.
    hits = show_hits(store, SEARCH_QUERY, k=5)
    # 책의 주석은 점수가 낮을수록 비슷하다고 적었다. Neo4j 벡터 인덱스의 코사인 점수는 반대로 높을수록 비슷하다.
    # 점수 = (1 + 코사인 유사도) / 2. 아래에서 첫 결과를 직접 계산해 맞춰 본다.
    query_vector = np.array(embeddings.embed_query(SEARCH_QUERY))
    top_doc, top_score = hits[0]
    stored = graph.query(
        f"MATCH (c:`{NODE_LABEL}`) WHERE c.page = $page RETURN c.embedding AS e LIMIT 1",
        params={"page": top_doc.metadata["page"]},
    )[0]["e"]
    stored_vector = np.array(stored)
    cosine = float(query_vector @ stored_vector / (np.linalg.norm(query_vector) * np.linalg.norm(stored_vector)))
    print(f"\n  첫 결과를 직접 계산: 코사인 유사도 {cosine:.4f} → (1 + {cosine:.4f}) / 2 = {(1 + cosine) / 2:.4f}"
          f" (Neo4j가 준 점수 {top_score:.4f})")

    # --- [셀 3] 체인 만들고 첫 질문 하기 ------------------------------------------
    cell("셀 3", "RetrievalQAWithSourcesChain 만들고 첫 질문 하기",
         "답이 PDF의 내용으로 되어 있는지, 출처에 PDF 경로가 나오는지.")
    # 책: ChatOpenAI(temperature=0)
    llm = get_groq_llm()
    chain = make_chain(llm, store)
    template = chain.combine_documents_chain.llm_chain.prompt.template
    print(f"  체인의 프롬프트는 영어 예시가 든 {len(template):,}자짜리 글이다. 끝부분은 이렇게 생겼다.")
    for line in template.strip().splitlines()[-6:]:
        print(f"    | {line}")
    print("  {summaries} 자리에 검색한 조각 전부가, {question} 자리에 질문이 들어간다.\n")
    ask(chain, questions[0])

    # --- [셀 4~5] 질문 두 개 더 --------------------------------------------------
    for number, question in enumerate(questions[1:], start=4):
        cell(f"셀 {number}", "질문 하기",
             "책에서는 '기술'을 물은 [셀 4]에 \"I don't know.\"가, '기기'를 물은 [셀 5]에 답이 나왔다."
             if questions is BOOK_QUESTIONS else "답과 출처.")
        ask(chain, question)

    if questions is not BOOK_QUESTIONS:
        return  # 질문을 직접 줬을 때는 그 질문만 묻는다

    run_experiments(graph, llm, embeddings, store, chain, pages)


if __name__ == "__main__":
    main()
