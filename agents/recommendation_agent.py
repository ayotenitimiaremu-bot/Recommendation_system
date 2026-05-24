from typing import Optional, TypedDict

from langchain_core.output_parsers import JsonOutputParser
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph

from config.prompts import (
    MINDSET_UPDATE_PROMPT,
    REASONING_PROMPT,
    REVIEW_GENERATION_PROMPT,
)
from config.settings import settings
from models.schemas import (
    ProductResult,
    QuickForm,
    RecommendationItem,
    SessionState,
    UserPersona,
)
from rl.reward_engine import RewardEngine


class RecoState(TypedDict):
    persona: dict
    form: dict
    session: dict
    candidates: list
    recommendations: list
    reasoning: dict
    agent_message: str
    should_continue: bool
    error: Optional[str]


class RecommendationAgent:
    def __init__(self):
        self.main_llm = ChatGroq(
            model=settings.MAIN_MODEL,
            temperature=0.7,
            groq_api_key=settings.GROQ_API_KEY,
        )
        self.fast_llm = ChatGroq(
            model=settings.FAST_MODEL,
            temperature=0.4,
            groq_api_key=settings.GROQ_API_KEY,
        )
        self.json_parser = JsonOutputParser()
        self.reward_engine = RewardEngine()
        self.graph = self._build_graph()

    # ------------------------------------------------------------------
    # Nodes
    # ------------------------------------------------------------------

    def _perceive_state(self, state: RecoState) -> dict:
        session = SessionState(**state["session"])
        session.turn_count += 1
        return {"session": session.model_dump()}

    def _reason_and_rank(self, state: RecoState) -> dict:
        persona = UserPersona(**state["persona"])
        session_dict = state["session"]
        candidates = [ProductResult(**c) for c in state["candidates"]]
        form = state["form"]

        if not candidates:
            return {
                "reasoning": {},
                "agent_message": (
                    "Hmm, I no fit find products wey match your search "
                    "right now. Make we try again?"
                ),
            }

        persona_summary = (
            f"{persona.age}-year-old {persona.occupation} in "
            f"{persona.location}. "
            f"Personality: openness={persona.personality.openness}/3, "
            f"conscientiousness={persona.personality.conscientiousness}/3. "
            f"Shopping style: "
            f"{persona.nigerian_context.get('shopping_style', 'unknown')}."
        )

        candidates_text = ""
        for i, p in enumerate(candidates[:10], start=1):
            candidates_text += (
                f"{i}. [{p.product_id}] {p.title}\n"
                f"   Store: {p.store} | Price: {p.price_formatted} | "
                f"In budget: {p.in_budget}\n"
                f"   {p.description[:100]}\n\n"
            )

        liked_text = (
            ", ".join(session_dict.get("liked_ids", [])[:5]) or "None yet"
        )
        disliked_text = (
            ", ".join(session_dict.get("disliked_ids", [])[:5]) or "None yet"
        )

        chain = REASONING_PROMPT | self.main_llm | self.json_parser
        result = chain.invoke({
            "persona_summary": persona_summary,
            "preference_state": persona.preference_state,
            "query": (
                form.get("free_text")
                or f"{form['category']} for {form['occasion']}"
            ),
            "candidates_text": candidates_text,
            "liked_items": liked_text,
            "disliked_items": disliked_text,
            "turn_count": session_dict.get("turn_count", 1),
            "budget_min": form["budget_min"],
            "budget_max": form["budget_max"],
        })

        return {
            "reasoning": result,
            "agent_message": result.get("agent_message", "Here are my picks for you!"),
        }

    def _generate_recommendations(self, state: RecoState) -> dict:
        reasoning = state["reasoning"]
        candidates = {p["product_id"]: p for p in state["candidates"]}
        persona = UserPersona(**state["persona"])
        form = state["form"]

        ranked_ids: list[str] = reasoning.get("ranked_product_ids", [])
        per_product: dict = reasoning.get("per_product_reasoning", {})

        persona_summary = (
            f"{persona.age}-year-old {persona.occupation}, "
            f"{persona.nigerian_context.get('shopping_style', 'practical')} "
            f"shopper from {persona.location}."
        )

        review_chain = REVIEW_GENERATION_PROMPT | self.fast_llm | self.json_parser

        recommendations: list[RecommendationItem] = []
        for rank, pid in enumerate(ranked_ids[:5], start=1):
            product_dict = candidates.get(pid)
            if not product_dict:
                continue

            product = ProductResult(**product_dict)
            prod_reasoning = per_product.get(pid, {})

            review_result = review_chain.invoke({
                "persona_summary": persona_summary,
                "product_title": product.title,
                "product_store": product.store,
                "price_formatted": product.price_formatted,
                "product_description": product.description[:200],
                "will_impress": prod_reasoning.get("will_impress", ""),
                "might_disappoint": prod_reasoning.get("might_disappoint", ""),
                "match_score": prod_reasoning.get("match_score", 0.7),
            })

            budget_verdict = prod_reasoning.get("budget_verdict", "within")
            overage = product.price_ngn - form["budget_max"]
            value_assessment = {
                "within": (
                    f"Good buy — {product.price_formatted} dey within your budget"
                ),
                "great_value": (
                    f"Excellent deal! {product.price_formatted} — "
                    "strong value for money"
                ),
                "over": (
                    f"This one dey ₦{overage:,.0f} above budget"
                ),
            }.get(budget_verdict, "Price dey reasonable")

            rec = RecommendationItem(
                rank=rank,
                product=product,
                match_score=prod_reasoning.get("match_score", 0.7),
                review_text=review_result.get("review_text", ""),
                star_rating=review_result.get("star_rating", 3.5),
                tone=review_result.get("tone", "neutral"),
                why_this_for_you=prod_reasoning.get(
                    "will_impress", "Good match for your needs"
                ),
                nigerian_commentary=prod_reasoning.get("nigerian_commentary", ""),
                value_assessment=value_assessment,
                reasoning_trace=reasoning.get("reasoning_summary", ""),
            )
            recommendations.append(rec)

        return {"recommendations": [r.model_dump() for r in recommendations]}

    def _update_mindset(self, state: RecoState) -> dict:
        session_dict = state["session"]
        persona = UserPersona(**state["persona"])

        turn_count = session_dict.get("turn_count", 0)
        interactions = session_dict.get("interactions", [])
        has_feedback = any(
            i["action"] in ("like", "dislike") for i in interactions
        )

        if turn_count < 2 or not has_feedback:
            return {}

        liked_titles = [
            i["product_title"]
            for i in interactions
            if i["action"] == "like"
        ]
        disliked_titles = [
            i["product_title"]
            for i in interactions
            if i["action"] == "dislike"
        ]

        chain = MINDSET_UPDATE_PROMPT | self.fast_llm | self.json_parser
        result = chain.invoke({
            "current_preference_state": persona.preference_state,
            "liked_items": ", ".join(liked_titles) or "None",
            "disliked_items": ", ".join(disliked_titles) or "None",
            "turn_count": turn_count,
        })

        updated_persona = persona.model_copy(
            update={
                "preference_state": result.get(
                    "updated_preference_state", persona.preference_state
                )
            }
        )
        return {"persona": updated_persona.model_dump()}

    # ------------------------------------------------------------------
    # Graph
    # ------------------------------------------------------------------

    def _build_graph(self):
        g = StateGraph(RecoState)

        g.add_node("perceive", self._perceive_state)
        g.add_node("reason", self._reason_and_rank)
        g.add_node("recommend", self._generate_recommendations)
        g.add_node("update_mindset", self._update_mindset)

        g.add_edge(START, "perceive")
        g.add_edge("perceive", "reason")
        g.add_edge("reason", "recommend")
        g.add_edge("recommend", "update_mindset")
        g.add_edge("update_mindset", END)

        return g.compile()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_recommendations(
        self,
        persona: UserPersona,
        form: QuickForm,
        candidates: list[ProductResult],
        session: SessionState,
    ) -> tuple[list[RecommendationItem], str, UserPersona]:
        result = self.graph.invoke({
            "persona": persona.model_dump(),
            "form": form.model_dump(),
            "session": session.model_dump(),
            "candidates": [c.model_dump() for c in candidates],
            "recommendations": [],
            "reasoning": {},
            "agent_message": "",
            "should_continue": True,
            "error": None,
        })

        recs = [RecommendationItem(**r) for r in result["recommendations"]]
        msg = result["agent_message"]
        updated_persona = UserPersona(**result["persona"])

        return recs, msg, updated_persona
