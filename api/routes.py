import random
import uuid
from datetime import datetime

from fastapi import APIRouter, HTTPException

from agents.persona_agent import PersonaAgent
from agents.recommendation_agent import RecommendationAgent
from agents.search_agent import SearchAgent
from memory.session_memory import SessionMemory
from memory.user_memory import PersistentUserMemory
from models.schemas import (
    ContinueRequest,
    FeedbackRequest,
    QuickForm,
    RecommendationResponse,
    SessionState,
    StartSessionRequest,
    UserPersona,
)
from retrieval.vector_store import FashionVectorStore
from rl.reward_engine import RewardEngine

router = APIRouter()

# Singletons — initialised once on import
persona_agent = PersonaAgent()
search_agent = SearchAgent()
reco_agent = RecommendationAgent()
reward_engine = RewardEngine()
user_memory = PersistentUserMemory()
vector_store = FashionVectorStore()

# In-memory active sessions
# Each entry: {"session": SessionState, "session_memory": SessionMemory,
#              "persona": UserPersona, "form": QuickForm,
#              "candidates": list[ProductResult]}
session_store: dict = {}

_CONTINUATION_MESSAGES = [
    "Oya, let me check that for you...",
    "No problem, I dey on it!",
    "Sure thing — give me a moment...",
    "Alright, let me see what I can find...",
]


# ---------------------------------------------------------------------------
# POST /start
# ---------------------------------------------------------------------------

@router.post("/start", response_model=RecommendationResponse)
def start_session(request: StartSessionRequest):
    # 1. Build persona
    persona, welcome_msg = persona_agent.build_persona(
        request.form, request.user_id
    )

    # 2. Handle image if present
    image_desc = {}
    if request.form.image_base64:
        from retrieval.image_processor import ImageProcessor
        image_desc = ImageProcessor().describe_image(request.form.image_base64)

    # 3. Find products
    candidates = search_agent.find_products(persona, request.form, image_desc)

    # 4. Create session objects
    session_id = str(uuid.uuid4())
    session_memory = SessionMemory(
        session_id=session_id, user_id=persona.user_id
    )
    session = SessionState(
        session_id=session_id,
        user_id=persona.user_id,
        persona=persona,
        query=request.form.free_text or request.form.category,
        created_at=datetime.now().isoformat(),
    )

    # 5. Get recommendations
    recs, agent_msg, updated_persona = reco_agent.get_recommendations(
        persona, request.form, candidates, session
    )

    # 6. Store session
    session.recommendations = recs
    session_store[session_id] = {
        "session": session,
        "session_memory": session_memory,
        "persona": updated_persona,
        "form": request.form,
        "candidates": candidates,
    }

    # 7. Respond
    return RecommendationResponse(
        session_id=session_id,
        turn=session.turn_count,
        recommendations=recs,
        agent_message=f"{welcome_msg} {agent_msg}".strip(),
        session_active=True,
    )


# ---------------------------------------------------------------------------
# POST /feedback
# ---------------------------------------------------------------------------

@router.post("/feedback", response_model=RecommendationResponse)
def handle_feedback(request: FeedbackRequest):
    session_data = session_store.get(request.session_id)
    if not session_data:
        raise HTTPException(status_code=404, detail="Session not found")

    session: SessionState = session_data["session"]
    session_memory: SessionMemory = session_data["session_memory"]
    persona: UserPersona = session_data["persona"]
    form: QuickForm = session_data["form"]
    session_id = request.session_id
    user_id = persona.user_id

    # Find the product inside the current recommendations
    product = next(
        (
            rec.product
            for rec in session.recommendations
            if rec.product.product_id == request.product_id
        ),
        None,
    )
    if not product:
        raise HTTPException(
            status_code=404, detail="Product not found in session"
        )

    # Record interaction in session memory and vector store
    session_memory.record_interaction(product, request.feedback, request.comment)
    vector_store.add_interaction(user_id, product, request.feedback, session_id)

    # Decide whether to re-rank
    disliked_count = len(session_memory.disliked_ids)

    if disliked_count >= 2:
        disliked_patterns = session_memory.get_disliked_patterns()
        excluded_stores = ", ".join(
            disliked_patterns.get("disliked_stores", [])
        )
        exclusion_note = (
            f"Avoid stores: {excluded_stores}. " if excluded_stores else ""
        )
        updated_form = form.model_copy(
            update={"free_text": f"{exclusion_note}{form.free_text or ''}".strip()}
        )
        new_candidates = search_agent.find_products(persona, updated_form)
        recs, msg, updated_persona = reco_agent.get_recommendations(
            persona, updated_form, new_candidates, session
        )

        prefix = (
            "Okay, I hear you — let me switch am up. "
            if disliked_count == 2
            else "No wahala, we go find something wey click for you. "
        )

        session_data["persona"] = updated_persona
        session_data["form"] = updated_form
    else:
        recs = session.recommendations
        msg = "Noted! Anything specific you want me to change?"
        prefix = ""

    session.recommendations = recs

    # Compute and save reward (best-effort — don't block response)
    try:
        instructions = [
            i["instruction"] for i in session_memory.session_instructions
        ]
        reward = reward_engine.compute_total_reward(
            session_memory, recs, instructions, form.budget_max
        )
        reward_engine.save_trajectory(user_id, session_id, reward, recs)
    except Exception:
        pass

    return RecommendationResponse(
        session_id=session_id,
        turn=session.turn_count,
        recommendations=recs,
        agent_message=f"{prefix}{msg}".strip(),
        session_active=session.session_active,
    )


# ---------------------------------------------------------------------------
# POST /continue
# ---------------------------------------------------------------------------

@router.post("/continue", response_model=RecommendationResponse)
def continue_session(request: ContinueRequest):
    session_data = session_store.get(request.session_id)
    if not session_data:
        raise HTTPException(status_code=404, detail="Session not found")

    session: SessionState = session_data["session"]
    session_memory: SessionMemory = session_data["session_memory"]
    persona: UserPersona = session_data["persona"]
    form: QuickForm = session_data["form"]

    # Record the instruction
    session_memory.record_instruction(request.instruction)

    # Re-search with the new instruction as the query
    updated_form = form.model_copy(update={"free_text": request.instruction})
    new_candidates = search_agent.find_products(persona, updated_form)

    recs, msg, updated_persona = reco_agent.get_recommendations(
        persona, updated_form, new_candidates, session
    )

    session.recommendations = recs
    session_data["persona"] = updated_persona
    session_data["form"] = updated_form

    prefix = random.choice(_CONTINUATION_MESSAGES)

    return RecommendationResponse(
        session_id=request.session_id,
        turn=session.turn_count,
        recommendations=recs,
        agent_message=f"{prefix} {msg}".strip(),
        session_active=session.session_active,
    )


# ---------------------------------------------------------------------------
# GET /history/{user_id}
# ---------------------------------------------------------------------------

@router.get("/history/{user_id}")
def get_history(user_id: str):
    sessions = user_memory.load_user_sessions(user_id)

    all_liked: list[str] = []
    for s in sessions:
        sd = s.get("session_data", {})
        all_liked.extend(
            i["product_title"]
            for i in sd.get("interactions", [])
            if i["action"] == "like"
        )

    last_date = sessions[-1]["saved_at"] if sessions else None

    return {
        "user_id": user_id,
        "session_count": len(sessions),
        "last_session_date": last_date,
        "top_liked_products": all_liked[:5],
    }


# ---------------------------------------------------------------------------
# GET /sample-form
# ---------------------------------------------------------------------------

@router.get("/sample-form")
def sample_form():
    return StartSessionRequest(
        user_id=None,
        form=QuickForm(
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
        ),
    ).model_dump()
