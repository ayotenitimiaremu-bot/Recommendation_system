# Naija Fashion Reco
AI-powered fashion recommendation for Nigerian shoppers.
Built on LangGraph + Groq (Llama 3.3 70B) + Tavily + ChromaDB.

---

## What It Does

Searches Jumia, Konga, Jiji, ASOS and more to find clothes and shoes that
match your style, budget, and vibe. Inspired by the RecoWorld paper's
agentic recommendation framework.

> "I get 100k budget for shoe, I wan something like Clarks"
> → Upload a photo of the Clarks
> → Get 5 ranked alternatives with prices in Naira, Nigerian store links,
>   and honest reviews written in Nigerian-English

---

## Quick Start

```bash
git clone <repo> && cd task-b-recommendation
pip install -r requirements.txt
cp .env.example .env   # fill in GROQ_API_KEY and TAVILY_API_KEY
uvicorn api.main:app --reload
```

Open **http://localhost:8000/docs** to explore the API interactively.

---

## The Quick Form

Hit `GET /recommend/sample-form` to see the exact request shape, or use
the table below:

| Field | Type | Example | Notes |
|---|---|---|---|
| `gender` | string | `"Male"` | Male / Female / Unisex |
| `category` | string | `"Shoes"` | Shirts, Shoes, Dresses, Trousers, Bags, Accessories, Sportswear, Traditional |
| `occasion` | string | `"Work"` | Casual, Work, Party, Sports, Traditional Event |
| `budget_min` | float | `50000` | In Naira |
| `budget_max` | float | `100000` | In Naira — must be >= budget_min |
| `size` | string | `"UK9"` | Free text: M, XL, 42, UK8, etc. |
| `location` | string | `"Lagos"` | Lagos, Abuja, Port Harcourt, Kano, Ibadan, Other |
| `style` | string | `"Classic"` | Trendy, Classic, Traditional, Streetwear, Minimalist |
| `age` | int | `29` | 13–90 |
| `occupation` | string | `"engineer"` | Used for salary-band inference |
| `image_base64` | string | `null` | Optional — base64-encoded reference image |
| `free_text` | string | `"Like Clarks but cheaper"` | Optional free instruction |

### Start a session

```bash
curl -X POST http://localhost:8000/recommend/start \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": null,
    "form": {
      "gender": "Male",
      "category": "Shoes",
      "occasion": "Work",
      "budget_min": 50000,
      "budget_max": 100000,
      "size": "UK9",
      "location": "Lagos",
      "style": "Classic",
      "age": 29,
      "occupation": "engineer",
      "free_text": "I want something like Clarks but within budget"
    }
  }'
```

### Submit feedback

```bash
curl -X POST http://localhost:8000/recommend/feedback \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "<session_id from start response>",
    "product_id": "<product_id from a recommendation>",
    "feedback": "like",
    "comment": "Love the colour"
  }'
```

### Continue with a new instruction

```bash
curl -X POST http://localhost:8000/recommend/continue \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "<session_id>",
    "instruction": "Show me something more formal, no suede"
  }'
```

---

## Architecture

```
QuickForm ──► PersonaAgent ──► SearchAgent ──► RecommendationAgent
                  │                 │                   │
            UserPersona        Candidates        RecommendationItems
                  │                 │                   │
            ChromaDB          Tavily / Web          RewardEngine
            (interactions)    (Jumia, Konga,       (trajectory log)
                               Jiji, ASOS...)
```

**Flow per request:**
1. `PersonaAgent` infers Big Five personality + Nigerian shopping context from the form using Llama 3.1 8B.
2. `SearchAgent` builds 3 optimised search queries (specific, broad, Nigerian-store), runs them via Tavily, and enriches with ChromaDB memory from past sessions.
3. `RecommendationAgent` reasons over candidates with Llama 3.3 70B, ranks the top 5, and generates per-product Nigerian-English reviews with Llama 3.1 8B.
4. `RewardEngine` scores the session and logs a trajectory for offline analysis.

---

## RecoWorld Components

| Paper Concept | Implementation |
|---|---|
| User state `z_t` | `UserPersona.preference_state` |
| Importance weighting `w_i` | `SessionMemory.compute_importance_score()` |
| InFoRec instruction following | `RecommendationAgent._reason_and_rank()` |
| Trajectory reward `R` | `RewardEngine.compute_total_reward()` |
| Engagement signal | `RewardEngine.engagement_reward()` |
| Retention signal | `RewardEngine.retention_reward()` |
| Diversity signal | `RewardEngine.diversity_reward()` |
| Instruction-following signal | `RewardEngine.instruction_following_reward()` |
| Memory module | `SessionMemory` + `PersistentUserMemory` |
| Cold start | `PersonaAgent._generate_welcome()` (new user path) |

---

## Nigerian Context

This system is built specifically for the Nigerian market:

- **Currency**: All prices displayed in Naira (₦) with comma formatting
- **Stores**: Prioritises Jumia, Konga, Jiji for local availability; includes ASOS/SHEIN for international options
- **Salary mapping**: Occupation → salary band (low/mid/high) used to calibrate Big Five neuroticism (price sensitivity)
- **Occasions**: Includes "Traditional Event" and "Owambe" context for local dress culture
- **Commentary**: Reviews intentionally written in warm Nigerian-English, not formal marketing copy
- **Pidgin signals**: Agent messages use light Pidgin for warmth ("No wahala", "E worth every kobo")

---

## Models (Groq)

| Task | Model |
|---|---|
| Persona inference | `llama-3.1-8b-instant` |
| Search query building | `llama-3.1-8b-instant` |
| Reasoning and ranking | `llama-3.3-70b-versatile` |
| Review generation | `llama-3.1-8b-instant` |
| Mindset update | `llama-3.1-8b-instant` |
| Image description | `meta-llama/llama-4-scout-17b-16e-instruct` |

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | Yes | Groq API key |
| `TAVILY_API_KEY` | Yes | Tavily search API key |
| `LANGCHAIN_API_KEY` | No | LangSmith tracing key |
| `LANGCHAIN_TRACING_V2` | No | Set `true` to enable LangSmith |
| `LANGCHAIN_PROJECT` | No | LangSmith project name |
| `MAIN_MODEL` | No | Defaults to `llama-3.3-70b-versatile` |
| `FAST_MODEL` | No | Defaults to `llama-3.1-8b-instant` |
| `VISION_MODEL` | No | Defaults to `meta-llama/llama-4-scout-17b-16e-instruct` |

---

## Running Tests

```bash
# Unit tests only (no API calls)
pytest tests/ -v

# Include integration tests (costs Groq + Tavily tokens)
pytest tests/ -v -m integration

# Integration + slow end-to-end tests
pytest tests/ -v -m "integration or slow"
```
"# Recommendation_system" 
