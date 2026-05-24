# from langchain.prompts import PromptTemplate
from langchain_core.prompts import PromptTemplate

PERSONA_INFERENCE_PROMPT = PromptTemplate(
    input_variables=[
        "age", "occupation", "gender", "location",
        "category", "occasion", "style", "budget_min", "budget_max",
    ],
    template="""You are inferring a user's personality and shopping preferences \
for a Nigerian fashion recommendation system.

USER DETAILS:
- Age: {age}
- Occupation: {occupation}
- Gender: {gender}
- Location: {location}
- Shopping for: {category}
- Occasion: {occasion}
- Style preference: {style}
- Budget: ₦{budget_min} to ₦{budget_max}

Infer Big Five personality traits on scale 1-3:
- Openness: willingness to try new styles
- Conscientiousness: how carefully they research before buying
- Extraversion: tendency to buy bold/statement pieces
- Agreeableness: trust in recommendations
- Neuroticism: price sensitivity and anxiety about purchases

Also infer:
- salary_band: "low" (<100k/month), "mid" (100k-400k), \
"high" (>400k) — estimate from occupation
- shopping_style: "value_hunter"/"brand_conscious"/"trend_follower"\
/"practical"/"occasional"
- typical_stores: list of 3 Nigerian stores they likely shop at
- fashion_awareness: "low"/"medium"/"high"

Nigerian occupation salary reference:
student=0, teacher=80k, nurse=120k, engineer=300k, \
lawyer=400k, trader=200k, civil_servant=150k, \
banker=350k, journalist=150k, entrepreneur=250k,
doctor=500k, accountant=200k

Return ONLY valid JSON:
{{
  "personality": {{
    "openness": int,
    "conscientiousness": int,
    "extraversion": int,
    "agreeableness": int,
    "neuroticism": int
  }},
  "nigerian_context": {{
    "salary_band": "string",
    "shopping_style": "string",
    "typical_stores": ["string"],
    "fashion_awareness": "string"
  }},
  "preference_state": "string (2-3 sentence natural language summary of this user's likely preferences)"
}}""",
)


SEARCH_QUERY_BUILDER_PROMPT = PromptTemplate(
    input_variables=[
        "persona_summary", "category", "occasion", "style",
        "budget_max_ngn", "size", "free_text", "image_description", "location",
    ],
    template="""Build optimised search queries for finding fashion products \
for a Nigerian shopper.

SHOPPER PROFILE:
{persona_summary}

SEARCH PARAMETERS:
- Category: {category}
- Occasion: {occasion}
- Style: {style}
- Budget: up to ₦{budget_max_ngn}
- Size: {size}
- Location: {location}
- Their request: {free_text}
- Reference item description: {image_description}

Build 3 different search queries:
1. A specific query (exact item type + key attributes)
2. A broad query (category + style + budget range)
3. A Nigerian store-specific query \
(include "Jumia" or "Konga" in the query)

Also provide:
- budget_usd: float (convert NGN at rate 1USD = 1600NGN, round to int)
- key_attributes: list of 3-5 most important product attributes \
to look for based on the request

Return ONLY valid JSON:
{{
  "query_specific": "string",
  "query_broad": "string",
  "query_nigerian": "string",
  "budget_usd": float,
  "key_attributes": ["string"]
}}""",
)


REASONING_PROMPT = PromptTemplate(
    input_variables=[
        "persona_summary", "preference_state", "query",
        "candidates_text", "liked_items", "disliked_items",
        "turn_count", "budget_min", "budget_max",
    ],
    template="""You are a sharp Nigerian fashion advisor helping someone shop online.
You know your market — Jumia, Konga, Jiji — and you understand \
that naira is hard-earned money that deserves respect.

SHOPPER PROFILE:
{persona_summary}

CURRENT PREFERENCE STATE:
{preference_state}

WHAT THEY ASKED FOR:
{query}

SESSION CONTEXT:
- This is turn {turn_count} of the conversation
- Items they liked: {liked_items}
- Items they disliked: {disliked_items}

CANDIDATE PRODUCTS FOUND:
{candidates_text}

BUDGET: ₦{budget_min} to ₦{budget_max}

Reason through these before ranking:
1. Which candidates genuinely match what this person needs \
(not just what they said)?
2. Which are actually within budget? Flag any that are over.
3. For each viable candidate: what will impress this person \
and what might disappoint them?
4. Considering their dislikes so far, what patterns emerge?
5. Which 5 should be recommended and in what order?
6. For each: what is a natural Nigerian way to describe the value?
   Examples:
   "This one go last you well well"
   "Quality product, e worth every kobo"
   "E get am for Jumia — no need trek go mall"
   "This go work for both owambe and Monday morning"
   "Your oga go see you differently in this one"

Return ONLY valid JSON:
{{
  "reasoning_summary": "string",
  "ranked_product_ids": ["string"],
  "per_product_reasoning": {{
    "product_id": {{
      "will_impress": "string",
      "might_disappoint": "string",
      "budget_verdict": "within"|"over"|"great_value",
      "nigerian_commentary": "string",
      "match_score": float
    }}
  }},
  "agent_message": "string (natural, warm Nigerian-English message to show the user)"
}}""",
)


REVIEW_GENERATION_PROMPT = PromptTemplate(
    input_variables=[
        "persona_summary", "product_title", "product_store",
        "price_formatted", "product_description",
        "will_impress", "might_disappoint", "match_score",
    ],
    template="""Write a short product review as this Nigerian shopper \
would write it after evaluating an item online.

SHOPPER:
{persona_summary}

PRODUCT:
Name: {product_title}
Store: {product_store}
Price: {price_formatted}
Description: {product_description}

PRE-EVALUATION NOTES:
- What will impress them: {will_impress}
- Potential concerns: {might_disappoint}
- Match score: {match_score}/1.0

Write a review that:
- Sounds like a real Nigerian online shopper (not formal, not robotic)
- Mentions the price value honestly
- Is 2-4 sentences
- Reflects the match score in its tone \
(high score = positive, low = cautious)
- May naturally use Nigerian expressions where it fits \
(e.g. "e be like", "quality dey there", "e go do the job")
- Do NOT sound like marketing copy

Return ONLY valid JSON:
{{
  "review_text": "string",
  "star_rating": float,
  "tone": "positive"|"negative"|"neutral"|"mixed"
}}""",
)


MINDSET_UPDATE_PROMPT = PromptTemplate(
    input_variables=[
        "current_preference_state", "liked_items",
        "disliked_items", "turn_count",
    ],
    template="""A Nigerian shopper has completed turn {turn_count} of \
a recommendation session.

THEIR CURRENT PREFERENCE STATE:
{current_preference_state}

ITEMS THEY LIKED THIS SESSION:
{liked_items}

ITEMS THEY DISLIKED THIS SESSION:
{disliked_items}

Update their preference state in 2-3 sentences. Be specific \
about what patterns their likes/dislikes reveal.
Note any shifts from their initial preferences.

Return ONLY valid JSON:
{{
  "updated_preference_state": "string",
  "key_insights": ["string"],
  "avoid_in_next_turn": ["string"]
}}""",
)


COLD_START_MESSAGE_PROMPT = PromptTemplate(
    input_variables=["age", "occupation", "location", "category", "budget_max"],
    template="""A new user just joined a Nigerian fashion recommendation platform.
They are a {age}-year-old {occupation} in {location} \
looking for {category} with a budget up to ₦{budget_max}.

Write a warm, friendly welcome message in Nigerian English \
(not pidgin — warm professional Nigerian English) that:
- Acknowledges their budget respectfully
- Sets expectation that we will find great options
- Is 2-3 sentences maximum
- Feels like a helpful Nigerian shop assistant, not a bot

Return ONLY valid JSON:
{{"message": "string"}}""",
)
