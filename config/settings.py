"""
공통 설정 모듈
================
질문별 코드(`code/QNNNN.py`)에서 공통으로 쓰는 LLM·임베딩·Neo4j 연결을 한곳에서 만듭니다.
.env 에서 키를 읽으며, 각 코드 파일은 필요한 헬퍼만 import 하면 됩니다.

예)
    from config.settings import get_openai_llm, get_deepseek_llm, get_embeddings
"""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"


def _require(key: str) -> str:
    val = os.getenv(key)
    if not val or val.startswith("sk-..."):
        raise RuntimeError(
            f"환경변수 {key} 가 설정되지 않았습니다. "
            f"`cp env.sample .env` 후 .env 에 실제 값을 채워주세요."
        )
    return val


# --- OpenAI ---------------------------------------------------------------
def get_openai_llm(temperature: float = 0.0, model: str | None = None):
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model or os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
        temperature=temperature,
        api_key=_require("OPENAI_API_KEY"),
    )


def get_embeddings(model: str | None = None):
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=model or os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        api_key=_require("OPENAI_API_KEY"),
    )


def get_local_embeddings(model: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """API 키 없이 실습할 때 쓰는 무료 로컬 임베딩."""
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError:
        from langchain_community.embeddings import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name=model)


# --- Azure AI Foundry -----------------------------------------------------
def get_azure_llm(temperature: float | None = None, deployment: str | None = None):
    """Azure AI Foundry에 배포한 모델을 부른다.

    temperature는 명시적으로 넘길 때만 전달한다. 처음엔 추론 모델이라 거부될 줄 알았는데
    gpt-5.4-mini는 받아들이고 실제로 동작한다 (Q0018에서 확인: 0이면 6회 모두 같은 답).
    다만 초기 o-시리즈처럼 거부하는 모델도 있으니, 기본값은 안 넘기는 쪽으로 둔다.
    """
    from langchain_openai import AzureChatOpenAI

    kwargs = {}
    if temperature is not None:
        kwargs["temperature"] = temperature

    return AzureChatOpenAI(
        azure_endpoint=_require("AZURE_OPENAI_ENDPOINT"),
        api_key=_require("AZURE_OPENAI_API_KEY"),
        azure_deployment=deployment or os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5-4-mini"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2025-04-01-preview"),
        **kwargs,
    )


def get_azure_embeddings(deployment: str | None = None):
    """Azure AI Foundry에 배포한 임베딩 모델 (text-embedding-3-small, 1536차원).

    로컬 MiniLM(384차원)보다 한국어 품질이 좋다. 단, 인덱스를 만든 모델과
    검색할 때 모델이 같아야 하므로 모델을 바꾸면 인덱스를 새로 만들어야 한다.
    """
    from langchain_openai import AzureOpenAIEmbeddings

    return AzureOpenAIEmbeddings(
        azure_endpoint=_require("AZURE_OPENAI_ENDPOINT"),
        api_key=_require("AZURE_OPENAI_API_KEY"),
        azure_deployment=deployment or os.getenv("AZURE_EMBEDDING_DEPLOYMENT", "text-embedding-3-small"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2025-04-01-preview"),
        # Q0019에서 조각 316개를 한 번에 보내다 429(속도 제한)에 걸렸다.
        # 한 요청에 담는 조각 수를 줄이고, 429가 나면 물러섰다 다시 보낸다.
        chunk_size=64,
        max_retries=6,
    )


# --- DeepSeek -------------------------------------------------------------
def get_deepseek_llm(temperature: float = 0.0, model: str | None = None):
    """DeepSeek 채팅 모델. ChatDeepSeek 우선, 없으면 OpenAI 호환 엔드포인트로 폴백."""
    api_key = _require("DEEPSEEK_API_KEY")
    model = model or os.getenv("DEEPSEEK_CHAT_MODEL", "deepseek-chat")
    base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    try:
        from langchain_deepseek import ChatDeepSeek

        return ChatDeepSeek(model=model, temperature=temperature, api_key=api_key)
    except ImportError:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model, temperature=temperature, api_key=api_key, base_url=base_url
        )


# --- Groq (무료 요금제) -----------------------------------------------------
def get_groq_llm(temperature: float = 0.0, model: str | None = None):
    """Groq에서 오픈 가중치 모델을 무료로 부른다.

    OpenAI와 호환되는 API라서 langchain-openai를 그대로 쓰고 주소만 바꾼다.
    무료 요금제에는 분당, 하루 요청 수 제한이 있다. 넘으면 429 오류가 난다.
    """
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model or os.getenv("GROQ_CHAT_MODEL", "openai/gpt-oss-120b"),
        temperature=temperature,
        api_key=_require("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1",
        # 무료 요금제는 분당 10회라서, 대화형처럼 연달아 부르면 429가 난다.
        # Groq가 알려 주는 retry-after만큼 기다렸다가 다시 보낸다.
        max_retries=6,
    )


# --- Neo4j (GraphRAG) -----------------------------------------------------
def get_neo4j_graph():
    from langchain_neo4j import Neo4jGraph

    return Neo4jGraph(
        url=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        username=os.getenv("NEO4J_USERNAME", "neo4j"),
        password=_require("NEO4J_PASSWORD"),
    )
