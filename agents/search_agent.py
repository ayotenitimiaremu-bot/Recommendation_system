from typing import Optional, TypedDict

from langchain_core.output_parsers import JsonOutputParser
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph

from config.prompts import SEARCH_QUERY_BUILDER_PROMPT
from config.settings import settings
from models.schemas import ProductResult, QuickForm, UserPersona
from retrieval.vector_store import FashionVectorStore
from retrieval.web_search import FashionWebSearcher


class SearchState(TypedDict):
    persona: dict
    form: dict
    image_description: dict
    search_queries: dict
    raw_results: list
    products: list
    error: Optional[str]


class SearchAgent:
    def __init__(self):
        self.llm = ChatGroq(
            model=settings.FAST_MODEL,
            temperature=0.3,
            groq_api_key=settings.GROQ_API_KEY,
        )
        self.searcher = FashionWebSearcher()
        self.vector_store = FashionVectorStore()
        self.json_parser = JsonOutputParser()
        self.graph = self._build_graph()

    # ------------------------------------------------------------------
    # Nodes
    # ------------------------------------------------------------------

    def _build_search_queries(self, state: SearchState) -> dict:
        persona = UserPersona(**state["persona"])
        form = state["form"]
        img = state.get("image_description", {})

        persona_summary = (
            f"{persona.age}-year-old {persona.occupation} in "
            f"{persona.location}. Style: {form.get('style')}. "
            f"Occasion: {form.get('occasion')}. "
            f"Budget: ₦{form.get('budget_min'):,} to "
            f"₦{form.get('budget_max'):,}."
        )

        chain = SEARCH_QUERY_BUILDER_PROMPT | self.llm | self.json_parser
        result = chain.invoke({
            "persona_summary": persona_summary,
            "category": form.get("category"),
            "occasion": form.get("occasion"),
            "style": form.get("style"),
            "budget_max_ngn": form.get("budget_max"),
            "size": form.get("size"),
            "free_text": form.get("free_text") or "",
            "image_description": img.get("description", ""),
            "location": form.get("location"),
        })

        return {"search_queries": result}

    def _run_web_search(self, state: SearchState) -> dict:
        queries = state["search_queries"]
        form = state["form"]

        query_list = [
            queries.get("query_specific", ""),
            queries.get("query_broad", ""),
            queries.get("query_nigerian", ""),
        ]
        query_list = [q for q in query_list if q]

        products = self.searcher.search_fashion_products(
            queries=query_list,
            budget_ngn=form.get("budget_max"),
            category=form.get("category"),
        )

        for p in products[:5]:
            try:
                self.vector_store.add_product(p)
            except Exception:
                pass

        return {"products": [p.model_dump() for p in products]}

    def _enrich_with_memory(self, state: SearchState) -> dict:
        persona = UserPersona(**state["persona"])
        products = state["products"]

        memory_results = self.vector_store.search_by_user_taste(
            user_id=persona.user_id,
            category=state["form"].get("category"),
            n=3,
        )

        if memory_results:
            for m in memory_results:
                meta = m.get("metadata", {})
                meta["from_memory"] = True
                # Avoid duplicates already in products list
                existing_ids = {p["product_id"] for p in products}
                if meta.get("product_id") not in existing_ids:
                    products.append({
                        "product_id": meta.get("product_id", "mem_unknown"),
                        "title": meta.get("product_id", "Past preference item"),
                        "category": meta.get("category", ""),
                        "price_ngn": float(meta.get("price_ngn", 0)),
                        "store": meta.get("store", ""),
                        "store_url": "",
                        "product_url": "",
                        "description": m.get("text", ""),
                        "in_budget": meta.get("in_budget", "True") == "True",
                        "raw_metadata": {"from_memory": True, **meta},
                    })

        return {"products": products}

    # ------------------------------------------------------------------
    # Graph
    # ------------------------------------------------------------------

    def _build_graph(self):
        g = StateGraph(SearchState)

        g.add_node("build_queries", self._build_search_queries)
        g.add_node("web_search", self._run_web_search)
        g.add_node("enrich_memory", self._enrich_with_memory)

        g.add_edge(START, "build_queries")
        g.add_edge("build_queries", "web_search")
        g.add_edge("web_search", "enrich_memory")
        g.add_edge("enrich_memory", END)

        return g.compile()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def find_products(
        self,
        persona: UserPersona,
        form: QuickForm,
        image_description: dict = None,
    ) -> list[ProductResult]:
        result = self.graph.invoke({
            "persona": persona.model_dump(),
            "form": form.model_dump(),
            "image_description": image_description or {},
            "search_queries": {},
            "raw_results": [],
            "products": [],
            "error": None,
        })
        return [ProductResult(**p) for p in result["products"]]
