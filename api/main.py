from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from rich.console import Console

from api.routes import router, session_store
from config.settings import settings  # noqa: F401 — activates LangSmith env vars on import

_console = Console()

app = FastAPI(
    title="Naija Fashion Reco — Task B",
    description="""
## AI-Powered Fashion Recommendation for Nigerian Shoppers

Finds and recommends clothes and shoes from Nigerian and
international online stores.

### How it works
1. Fill the quick form → POST /recommend/start
2. Get 5 ranked recommendations with reviews
3. Like or dislike items → POST /recommend/feedback
4. Give new instructions → POST /recommend/continue

### New here?
Hit GET /recommend/sample-form to see the exact request format.
""",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/recommend")


@app.on_event("startup")
def _log_tracing_status():
    tracing_on = settings.LANGCHAIN_TRACING_V2.lower() == "true"
    if tracing_on:
        _console.print(
            f"[bold green]LangSmith tracing ON[/bold green] — "
            f"project: [cyan]{settings.LANGCHAIN_PROJECT}[/cyan]"
        )
    else:
        _console.print("[yellow]LangSmith tracing OFF[/yellow] — set LANGCHAIN_TRACING_V2=true to enable")


@app.get("/")
def root():
    return {
        "message": (
            "Welcome to Naija Fashion Reco! "
            "We go help you find the best fashion at the best price."
        ),
        "docs": "/docs",
        "start": "POST /recommend/start",
        "sample": "GET /recommend/sample-form",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": settings.MAIN_MODEL,
        "active_sessions": len(session_store),
    }
