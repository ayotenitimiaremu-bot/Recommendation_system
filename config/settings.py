import os

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    GROQ_API_KEY: str
    TAVILY_API_KEY: str
    MAIN_MODEL: str = "llama-3.1-8b-instant"
    FAST_MODEL: str = "llama-3.1-8b-instant"
    VISION_MODEL: str = "meta-llama/llama-4-scout-17b-16e-instruct"
    CHROMA_PERSIST_DIR: str = "./chroma_db"
    SESSIONS_DIR: str = "./data/sessions"

    # LangSmith tracing
    LANGCHAIN_API_KEY: str = ""
    LANGCHAIN_PROJECT: str = "task-b-recommendation"
    LANGCHAIN_TRACING_V2: str = "false"
    LANGCHAIN_ENDPOINT: str = "https://api.smith.langchain.com"

    model_config = SettingsConfigDict(env_file=".env")


settings = Settings()

# Push LangSmith vars into the process environment so LangChain
# picks them up automatically without any explicit SDK calls.
os.environ["LANGCHAIN_API_KEY"] = settings.LANGCHAIN_API_KEY
os.environ["LANGCHAIN_PROJECT"] = settings.LANGCHAIN_PROJECT
os.environ["LANGCHAIN_TRACING_V2"] = settings.LANGCHAIN_TRACING_V2
os.environ["LANGCHAIN_ENDPOINT"] = settings.LANGCHAIN_ENDPOINT
