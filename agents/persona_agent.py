import uuid
from typing import Optional, TypedDict

from langchain_core.output_parsers import JsonOutputParser
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph

from config.prompts import COLD_START_MESSAGE_PROMPT, PERSONA_INFERENCE_PROMPT
from config.settings import settings
from memory.user_memory import PersistentUserMemory
from models.schemas import PersonalityTraits, QuickForm, UserPersona
from retrieval.image_processor import ImageProcessor


class AgentState(TypedDict):
    form: dict
    user_id: str
    is_returning: bool
    raw_inference: dict
    persona: dict
    welcome_message: str
    image_description: dict
    cross_session_summary: str
    error: Optional[str]


class PersonaAgent:
    def __init__(self):
        self.main_llm = ChatGroq(
            model=settings.MAIN_MODEL,
            temperature=0.6,
            groq_api_key=settings.GROQ_API_KEY,
        )
        self.fast_llm = ChatGroq(
            model=settings.FAST_MODEL,
            temperature=0.3,
            groq_api_key=settings.GROQ_API_KEY,
        )
        self.user_memory = PersistentUserMemory()
        self.image_processor = ImageProcessor()
        self.json_parser = JsonOutputParser()
        self.graph = self._build_graph()

    # ------------------------------------------------------------------
    # Node functions
    # ------------------------------------------------------------------

    def _check_returning_user(self, state: AgentState) -> dict:
        user_id = state["user_id"]
        is_returning = self.user_memory.is_returning_user(user_id)
        cross_session = ""
        if is_returning:
            cross_session = self.user_memory.get_cross_session_preference_summary(
                user_id
            )
        return {
            "is_returning": is_returning,
            "cross_session_summary": cross_session,
        }

    def _process_image(self, state: AgentState) -> dict:
        image_b64 = state["form"].get("image_base64")
        if not image_b64:
            return {"image_description": {}}
        desc = self.image_processor.describe_image(image_b64)
        return {"image_description": desc}

    def _infer_persona(self, state: AgentState) -> dict:
        form = state["form"]

        chain = PERSONA_INFERENCE_PROMPT | self.main_llm | self.json_parser
        result = chain.invoke({
            "age": form["age"],
            "occupation": form["occupation"],
            "gender": form["gender"],
            "location": form["location"],
            "category": form["category"],
            "occasion": form["occasion"],
            "style": form["style"],
            "budget_min": form["budget_min"],
            "budget_max": form["budget_max"],
        })

        if state["is_returning"] and state["cross_session_summary"]:
            result["preference_state"] = (
                f"{result.get('preference_state', '')} "
                f"History: {state['cross_session_summary']}"
            )

        return {"raw_inference": result}

    def _build_persona_object(self, state: AgentState) -> dict:
        form = state["form"]
        inf = state["raw_inference"]
        img = state.get("image_description", {})

        user_id = state["user_id"] or str(uuid.uuid4())[:8]

        persona = UserPersona(
            user_id=user_id,
            age=form["age"],
            occupation=form["occupation"],
            gender=form["gender"],
            location=form["location"],
            personality=PersonalityTraits(**inf["personality"]),
            style_preferences={
                "category": form["category"],
                "occasion": form["occasion"],
                "style": form["style"],
                "size": form["size"],
                "reference_item": img.get("description", ""),
                "reference_search_query": img.get("search_query", ""),
            },
            budget_ngn={
                "min": form["budget_min"],
                "max": form["budget_max"],
                "preferred": (form["budget_min"] + form["budget_max"]) / 2,
            },
            nigerian_context=inf.get("nigerian_context", {}),
            interaction_history=[],
            preference_state=inf.get("preference_state", ""),
        )

        return {"persona": persona.model_dump(), "user_id": user_id}

    def _generate_welcome(self, state: AgentState) -> dict:
        form = state["form"]

        if state["is_returning"]:
            message = (
                f"Welcome back! Good to see you again. "
                f"Let me find the best {form['category']} "
                f"for you within ₦{form['budget_max']:,.0f}."
            )
            return {"welcome_message": message}

        chain = COLD_START_MESSAGE_PROMPT | self.fast_llm | self.json_parser
        result = chain.invoke({
            "age": form["age"],
            "occupation": form["occupation"],
            "location": form["location"],
            "category": form["category"],
            "budget_max": f"{form['budget_max']:,.0f}",
        })
        return {
            "welcome_message": result.get(
                "message", "Welcome! Let me find the perfect match for you."
            )
        }

    # ------------------------------------------------------------------
    # Graph
    # ------------------------------------------------------------------

    def _build_graph(self):
        g = StateGraph(AgentState)

        g.add_node("check_returning", self._check_returning_user)
        g.add_node("process_image", self._process_image)
        g.add_node("infer_persona", self._infer_persona)
        g.add_node("build_persona", self._build_persona_object)
        g.add_node("generate_welcome", self._generate_welcome)

        g.add_edge(START, "check_returning")
        g.add_edge("check_returning", "process_image")
        g.add_edge("process_image", "infer_persona")
        g.add_edge("infer_persona", "build_persona")
        g.add_edge("build_persona", "generate_welcome")
        g.add_edge("generate_welcome", END)

        return g.compile()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_persona(
        self, form: QuickForm, user_id: str = None
    ) -> tuple[UserPersona, str]:
        result = self.graph.invoke({
            "form": form.model_dump(),
            "user_id": user_id or "",
            "is_returning": False,
            "raw_inference": {},
            "persona": {},
            "welcome_message": "",
            "image_description": {},
            "cross_session_summary": "",
            "error": None,
        })
        persona = UserPersona(**result["persona"])
        return persona, result["welcome_message"]


if __name__ == "__main__":
    from rich import print as rprint

    form = QuickForm(
        gender="Male",
        category="Shoes",
        occasion="Work",
        budget_min=50000,
        budget_max=100000,
        size="UK9",
        location="Lagos",
        style="Classic",
        age=29,
        occupation="engineer",
        free_text="I want something like Clarks but within budget",
    )

    agent = PersonaAgent()
    persona, welcome = agent.build_persona(form, "test_user_001")

    rprint(f"\n[bold green]Welcome Message:[/bold green] {welcome}")
    rprint("\n[bold blue]Persona:[/bold blue]")
    rprint(persona.model_dump())
