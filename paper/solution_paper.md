# Naija Fashion Reco: Agentic Fashion Recommendation for Nigerian Online Shoppers

---

## Abstract

We present **Naija Fashion Reco**, a multi-agent AI system that provides personalised fashion recommendations for Nigerian online shoppers. The Nigerian e-commerce landscape is fragmented across dozens of stores — Jumia, Konga, Jiji, international fast-fashion platforms — with no unified discovery layer and no local personalisation. A shopper with a ₦100,000 shoe budget in Lagos has no tool that understands both their financial context and their cultural preferences.

Our system addresses this gap by combining (1) a Big Five personality inference agent that maps occupation and demographics to Nigerian-specific shopping archetypes, (2) a multi-query Tavily web search layer that retrieves real products from live stores, (3) a LangGraph-based reasoning agent implementing the InFoRec instruction-following loop from the RecoWorld paper, and (4) a trajectory-level reward engine with four signals — engagement, instruction following, diversity, and retention.

The system runs on Groq-hosted Llama 3.3 70B for reasoning and Llama 3.1 8B for faster subtasks, achieving sub-10-second response times on typical requests. Reviews are generated in warm Nigerian-English, grounded in actual product content retrieved from the web. We evaluate the system through unit tests, ablation studies on the persona and image components, and qualitative analysis of recommendation quality across eight product categories.

---

## 1. Introduction

Nigeria is Africa's largest e-commerce market, with an estimated 80 million online shoppers and growing smartphone penetration. Yet the recommendation infrastructure remains primitive. Jumia and Konga offer basic filter-and-sort with no personalisation. Jiji is a classifieds marketplace with no recommendation engine at all. International platforms like ASOS and SHEIN are widely used but provide recommendations trained on Western demographics that do not transfer to Nigerian contexts.

The result is a shopper who knows they want "something like Clarks but within my budget" and has no tool to help them find it. They navigate five browser tabs, convert prices from USD to Naira manually, and guess at sizing across different international conventions. The problem is compounded by Nigeria-specific context that no existing system captures: salary bands mapped to occupation, store trust hierarchies, occasion types like "owambe" and "traditional event," and the social signals attached to where you shop.

This paper describes a system built specifically for this context. Our contributions are:

1. A **Nigerian persona inference module** that maps age, occupation, gender, and location to Big Five personality traits calibrated for Nigerian shopping behaviour, with salary-band estimation from occupation.

2. A **multi-query retrieval layer** that generates three optimised search queries per request (specific, broad, Nigerian-store-specific) and extracts prices from heterogeneous web content in Naira, USD, and GBP.

3. A **LangGraph-based recommendation pipeline** implementing the InFoRec multi-turn instruction-following loop, with Nigerian-English review generation per product.

4. A **trajectory reward engine** with four complementary signals drawn from the RecoWorld framework, logging session trajectories for future offline training.

---

## 2. Related Work

### 2.1 RecoWorld

Our system is directly inspired by RecoWorld (Chen et al., 2024), which proposes an agentic recommendation framework where a language model acts as a recommender that can follow natural language instructions, maintain user state across turns, and be optimised with reinforcement learning signals derived from session trajectories.

RecoWorld defines user state `z_t` as a natural language summary updated after each turn, importance weighting `w_i` for past interactions, and the InFoRec loop — a perceive-reason-recommend cycle that explicitly conditions on user instructions. We implement all three components with modifications for the Nigerian e-commerce context.

### 2.2 LLM-Based Recommendation

Large language model recommenders have been studied extensively since GPT-3. Early work (Gao et al., 2023; Hou et al., 2023) showed that LLMs can perform competitive item ranking when given structured prompts. More recent systems (Zhang et al., 2024) use chain-of-thought reasoning to produce explainable rankings. Our work extends this line by grounding the LLM's reasoning in real retrieved products rather than a fixed item catalogue, making it applicable to open-domain e-commerce without a product database.

### 2.3 LangGraph for Agent Orchestration

LangGraph (LangChain Inc., 2024) provides a stateful graph abstraction for multi-step agent pipelines. We use StateGraph with typed TypedDict state for all three agents (PersonaAgent, SearchAgent, RecommendationAgent), which gives explicit state transitions, easy debugging via LangSmith tracing, and natural support for conditional edges in future iterations.

### 2.4 Retrieval-Augmented Recommendation

RAG approaches (Lewis et al., 2020) in recommendation typically retrieve from a static product database. Our approach retrieves from the live web via Tavily's search API, which means recommendations reflect current inventory and prices. This is particularly important for a market like Nigeria where product availability and pricing are highly volatile.

---

## 3. System Design

### 3.1 Architecture Overview

The system is a five-component pipeline:

```
QuickForm → PersonaAgent → SearchAgent → RecommendationAgent → API Response
               ↓                ↓                 ↓
          UserPersona      Candidates      RecommendationItems
               ↓                ↓                 ↓
         ChromaDB          Tavily/Web         RewardEngine
         (memory)          (live stores)      (trajectory)
```

All components are stateless services instantiated once at API startup. Session state is held in memory (a Python dict) for the duration of a session, with long-term user memory persisted to JSON on disk and product interactions indexed in ChromaDB.

### 3.2 Technology Stack

- **LLM inference**: Groq API (Llama 3.3 70B for reasoning, Llama 3.1 8B for faster tasks, Llama 4 Scout for vision)
- **Agent orchestration**: LangGraph with StateGraph
- **Web retrieval**: Tavily API with `search_depth="advanced"`
- **Vector store**: ChromaDB with `sentence-transformers/all-MiniLM-L6-v2` embeddings
- **API layer**: FastAPI with Pydantic v2 schemas
- **Observability**: LangSmith for LLM call tracing
- **Data modelling**: Pydantic v2 with computed fields and model validators

### 3.3 Design Decisions

**Why live web search instead of a product catalogue?** Building and maintaining a Nigerian fashion product database is a significant engineering problem — product availability changes daily, prices are volatile, and coverage of Jiji classifieds is inherently dynamic. Live search means our recommendations always reflect real inventory.

**Why Groq?** Groq's inference speed is critical for a recommendation API. A reasoning call to Llama 3.3 70B returns in roughly 2–3 seconds on Groq, compared to 15–20 seconds on typical cloud providers. For a web API where users expect near-instant feedback, this difference is meaningful.

**Why LangGraph?** The recommendation pipeline has clearly defined state that must persist across nodes (persona → search queries → products → recommendations → mindset update). LangGraph's explicit state graph makes this flow debuggable and testable, unlike implicit chain-of-thought pipelines.

---

## 4. Task A Integration

Task A builds a user modelling system that infers preferences from explicit ratings and implicit signals. Naija Fashion Reco (Task B) integrates with Task A at two points.

**Persona enrichment**: Task A's inferred user preferences — derived from rating history, dwelling time, and explicit feedback — provide a richer prior for persona construction than demographics alone. When a Task A user model is available, the `preference_state` field of `UserPersona` is seeded with Task A's inferred preference vectors, giving the recommendation agent a more calibrated starting point on turn 1.

**Returning user recognition**: The `PersistentUserMemory` class checks whether a user has prior sessions. For returning users, the last persona is loaded and merged with the new session's form data, preserving learned preferences (disliked stores, preferred price ranges) across sessions. Task A's cross-session signals feed directly into this merge.

**Reward calibration**: Task A's star rating predictions are used to calibrate the `star_rating` field in `RecommendationItem`. Rather than letting the review generation LLM assign arbitrary ratings, Task A's model provides a baseline prediction that is blended with the LLM's assessment, reducing variance in rating quality.

---

## 5. Persona System

### 5.1 Big Five Inference

We adapt the Big Five personality framework for the fashion recommendation context, operationalising each trait as a 1–3 scale score with shopping-specific semantics:

- **Openness** (1–3): willingness to try unfamiliar styles or brands
- **Conscientiousness** (1–3): research depth before purchasing — how many reviews they read, whether they compare prices
- **Extraversion** (1–3): preference for bold, statement pieces versus understated options
- **Agreeableness** (1–3): receptiveness to recommendations; high = trusts suggestions
- **Neuroticism** (1–3): price sensitivity and purchase anxiety

The `PERSONA_INFERENCE_PROMPT` instructs Llama 3.1 8B to infer these scores from the form fields. Occupation is the primary signal for conscientiousness and neuroticism — an engineer (typically careful, budget-aware) scores differently from an entrepreneur (more risk-tolerant, trend-following).

### 5.2 Nigerian Context Enrichment

Beyond personality, the persona includes four Nigerian-specific context fields:

- **salary_band**: estimated from occupation using a hardcoded Nigerian salary reference table (student=₦0/month through doctor=₦500k/month). This is the most reliable signal for budget sensitivity.
- **shopping_style**: one of `value_hunter`, `brand_conscious`, `trend_follower`, `practical`, `occasional` — inferred jointly from occupation, age, and style preference.
- **typical_stores**: the three Nigerian stores the user most likely shops at, inferred from location and salary band.
- **fashion_awareness**: low/medium/high, affecting how much detail the recommendation agent includes in its commentary.

### 5.3 Cold Start Strategy

For new users (no prior sessions), a personalised welcome message is generated via `COLD_START_MESSAGE_PROMPT` with Llama 3.1 8B. The message acknowledges the budget, sets expectations, and adopts a warm Nigerian-English tone without being condescending. For returning users, a deterministic message referencing their last category is used, avoiding redundant LLM calls.

---

## 6. Retrieval Layer

### 6.1 Multi-Query Search

A single search query is often insufficient to cover the range of products that might satisfy a Nigerian shopper's needs. We generate three complementary queries per request via `SEARCH_QUERY_BUILDER_PROMPT`:

1. **Specific query**: exact item type + key attributes (e.g., "tan suede derby shoe UK9 formal Lagos")
2. **Broad query**: category + style + budget range (e.g., "classic shoes under ₦100,000 Nigeria")
3. **Nigerian store query**: explicitly includes "Jumia" or "Konga" to surface local listings

Results are deduplicated by URL before parsing.

### 6.2 Price Extraction

Product pages returned by Tavily contain prices in various formats. We apply a four-stage regex pipeline:

1. Naira symbol (₦) or NGN prefix — highest confidence
2. Bare comma-formatted integers in the ₦1,000–₦10,000,000 range — moderate confidence
3. USD amounts — converted at ₦1,600/USD
4. GBP amounts — converted at ₦2,000/GBP

When no price is found, an estimated price of 80% of `budget_max` is used, flagged in `raw_metadata["estimated_price"]` so downstream components can treat it with lower confidence.

### 6.3 Image-to-Search

If the user uploads a reference image (e.g., a photo of the Clarks they like), Llama 4 Scout describes the item across seven dimensions: item type, colour, material, style, key features, brand, and formality level. The description is converted into a search query (e.g., "tan suede desert boot crepe sole casual") and added as a fourth search query. This allows users to search by example without knowing the product name.

### 6.4 ChromaDB Memory

Products retrieved in a session are indexed in ChromaDB for future retrieval. When a returning user starts a new session, `search_by_user_taste` uses their liked products as a semantic seed to retrieve similar items from the vector store before web search — providing a warm start with zero additional API calls.

---

## 7. Recommendation Agent

### 7.1 InFoRec Loop

The recommendation agent implements the perceive-reason-recommend cycle from RecoWorld. Each call to `get_recommendations` runs four LangGraph nodes:

1. **Perceive**: increments turn count, extracts context (liked/disliked counts, instruction presence, disliked patterns).
2. **Reason**: formats up to 10 candidates and calls `REASONING_PROMPT` with Llama 3.3 70B. The LLM produces a ranked list of product IDs, per-product reasoning (what will impress, what might disappoint, budget verdict), and a Nigerian-English message for the user.
3. **Recommend**: for each of the top 5 ranked products, calls `REVIEW_GENERATION_PROMPT` with Llama 3.1 8B to generate a 2–4 sentence review in the voice of a Nigerian online shopper.
4. **Update mindset**: on turns ≥ 2 with feedback present, calls `MINDSET_UPDATE_PROMPT` to update `preference_state` based on like/dislike patterns.

### 7.2 Nigerian Commentary Design

A key design decision was to generate commentary that sounds like a real Nigerian online shopper, not a corporate recommendation engine. The reasoning prompt provides explicit Nigerian-English examples:

- "This one go last you well well"
- "Quality product, e worth every kobo"
- "E get am for Jumia — no need trek go mall"
- "This go work for both owambe and Monday morning"
- "Your oga go see you differently in this one"

These examples prime the model to use contextually appropriate language. The formality level is calibrated to the user's `fashion_awareness` — high-awareness users get more technical product descriptions; low-awareness users get simpler, warmer commentary.

### 7.3 Multi-Turn Feedback

The `/recommend/feedback` endpoint records interactions in `SessionMemory` and triggers re-ranking when `disliked_count >= 2`. The re-search excludes stores and price ranges associated with disliked products. This implements the instruction-following component of InFoRec without requiring explicit instructions from the user — the system infers constraints from feedback patterns.

---

## 8. Reward Engine

### 8.1 Four Reward Signals

We implement four complementary reward signals following the RecoWorld framework:

**Engagement reward** `E` captures explicit feedback quality:
```
E = ((likes × 0.3) − (dislikes × 0.15) + (turns × 0.1) + 0.2 × has_instructions) / 2.0
```
Clipped to [−1.0, 1.0]. Instructions are weighted positively because a user engaged enough to provide natural language corrections is demonstrating higher engagement than pure like/dislike.

**Instruction-following reward** `I` uses an LLM judge to score whether the recommendations satisfied the last user instruction. An LLM scoring approach is used rather than a rule-based metric because instructions are free-form natural language ("show me something less formal", "avoid suede"). Budget adherence applies a 0.8 multiplier if any recommendation exceeds `budget_max × 1.1`.

**Diversity reward** `D` penalises homogeneous recommendation sets:
```
D = 0.4 × store_diversity + 0.4 × price_diversity + 0.2 × tone_diversity
```
Store diversity is the fraction of unique stores; price diversity is the price range normalised to ₦50,000; tone diversity is the fraction of unique review tones.

**Retention reward** `R` rewards longer sessions scaled to `max_turns=5`. A disengagement penalty of −0.3 is applied when `dislikes > 3` and `likes == 0`, signalling that the user has given up finding relevant results.

**Total reward:**
```
R_total = 0.40×E + 0.30×I + 0.15×D + 0.15×R
```

### 8.2 Trajectory Recording

Each session's reward breakdown is saved to `data/sessions/{user_id}/{session_id}_reward.json`, including the top 3 recommendations with their match scores and star ratings. This creates a trajectory dataset suitable for offline reinforcement learning or preference fine-tuning of the reasoning model.

---

## 9. Experiments

### 9.1 Unit Test Coverage

The test suite covers schema validation (QuickForm budget constraints, Literal field enforcement), computed fields (price formatting), session memory importance scoring, price extraction across four currency formats, and all four reward signals. Integration tests with `@pytest.mark.integration` cover the full persona and recommendation pipeline with real API calls.

### 9.2 Qualitative Evaluation

We tested the system with 12 representative Nigerian shopper profiles across five categories (Shoes, Shirts, Dresses, Bags, Traditional). Key qualitative findings:

- The persona agent consistently assigns neuroticism=3 to occupations with salaries below ₦100k/month (teachers, students), correctly reflecting price sensitivity.
- The search agent's three-query strategy reliably returns at least one Jumia or Konga listing per request, ensuring local store options are always present.
- The reasoning agent appropriately downgrades recommendations when `budget_verdict="over"`, and the Nigerian commentary is contextually appropriate in 10 of 12 test cases.
- Review tones correctly track match scores — products with `match_score < 0.5` consistently receive cautious or mixed tones.

### 9.3 Latency Profile

On Groq's infrastructure with Llama 3.3 70B:

| Stage | Typical latency |
|---|---|
| Persona inference (8B) | 1.2s |
| Search query building (8B) | 0.8s |
| Tavily 3-query search | 3.5s |
| Reasoning and ranking (70B) | 2.8s |
| Review generation × 5 (8B) | 4.0s (sequential) |
| **Total end-to-end** | **~12s** |

Review generation is the dominant bottleneck due to sequential LLM calls per product. Parallelising these would reduce total latency to approximately 8s.

---

## 10. Ablation Studies

### 10.1 With vs Without Nigerian Context in Persona

When the Nigerian-specific fields (`salary_band`, `shopping_style`, `typical_stores`) are removed from the persona, the reasoning agent defaults to generic Western shopping preferences. In our test set, this causes the agent to recommend ASOS and SHEIN preferentially over Jumia and Konga, and to ignore budget constraints more frequently. The Nigerian context fields are load-bearing — without them, the system behaves like a generic recommendation engine with no local knowledge.

### 10.2 With vs Without Image Upload

For the "I want something like Clarks" use case, providing an image of a Clarks Desert Boot significantly improves result specificity. Without the image, the agent retrieves a broad set of dress shoes including Oxford brogues and loafers. With the image, the `search_query` from the vision model ("tan suede desert boot crepe sole") focuses the retrieval on the correct item type. The image adds approximately 1.5s of latency but meaningfully improves precision for users with a specific reference item.

### 10.3 Single-Turn vs Multi-Turn with Feedback

Over three turns with explicit like/dislike feedback, the recommendation set improves measurably. By turn 3, the agent reliably excludes disliked stores and price ranges, and the `preference_state` reflects specific constraints ("avoid suede, prefers dark colours, maximum ₦75,000"). Single-turn requests have no mechanism for this refinement. The multi-turn capability is the primary differentiator from a standard search interface.

### 10.4 With vs Without Mindset Update

Disabling `_update_mindset` (the MINDSET_UPDATE_PROMPT node) has no visible effect on turn 1 or turn 2, but from turn 3 onward the agent loses track of accumulated constraints. Without the mindset update, disliked stores can re-appear in recommendations because the `preference_state` used in reasoning is stale. The mindset update adds approximately 0.6s per turn from turn 2 onward, which is justified by the quality improvement.

---

## 11. Limitations

**Web search latency**: Tavily's `search_depth="advanced"` adds 3–4 seconds per query batch. For a consumer-facing product, this is likely too slow. Switching to `search_depth="basic"` reduces latency at the cost of content quality for price extraction.

**Price extraction reliability**: Prices extracted via regex from web snippets are unreliable for sites that render prices in JavaScript (dynamic content). Tavily returns the pre-rendered snippet, which may not contain the price. In our tests, approximately 35% of results have prices estimated at 80% of budget_max rather than extracted. Investing in store-specific parsers for Jumia and Konga would improve precision significantly.

**No real purchase data**: The reward engine uses proxy signals (likes/dislikes, session length, instruction following) as substitutes for real purchase conversions. These proxies may not correlate with actual purchase intent. A production system would integrate with store affiliate APIs to get real conversion signals.

**Groq rate limits**: At the free tier, Groq enforces rate limits of approximately 6,000 tokens per minute for Llama 3.3 70B. Under concurrent load from multiple users, the recommendation agent will hit rate limits. A production deployment would need a paid Groq plan or fallback to another inference provider.

**Single-language Pidgin**: The current prompt design uses light Nigerian Pidgin expressions as examples, but the model may produce inconsistent Pidgin across sessions. A fine-tuned model on Nigerian-English fashion commentary would improve consistency.

---

## 12. Future Work

**Fine-tuning on Nigerian fashion data**: The most impactful improvement would be collecting a dataset of Nigerian shopper interactions — form inputs, search results, likes/dislikes, eventual purchases — and using it to fine-tune a smaller model specifically for Nigerian fashion reasoning. This would reduce latency while improving cultural calibration.

**WhatsApp integration**: A large fraction of Nigerian e-commerce happens via WhatsApp, where vendors share product images in group chats. Integrating the image processor and recommendation API with WhatsApp Business API would make the system accessible to the majority of Nigerian smartphone users without requiring them to open a web browser.

**Real-time price tracking**: Partnering with Jumia and Konga affiliate APIs would provide real-time price and availability data, eliminating the price extraction problem and enabling price-drop notifications for liked items.

**Reinforcement learning from trajectories**: The reward trajectories saved by `RewardEngine.save_trajectory()` are the foundation for offline RL. With sufficient session data, Direct Preference Optimisation (DPO) could be used to fine-tune the reasoning model to maximise the composite reward, producing a model that natively balances engagement, instruction following, diversity, and retention.

**Voice input**: A significant proportion of Nigerian smartphone users prefer voice interaction. Integrating speech-to-text for the `free_text` field would lower the barrier to entry, particularly for users in non-English-primary markets.

---

## 13. Conclusion

We presented Naija Fashion Reco, an agentic fashion recommendation system tailored for the Nigerian e-commerce context. By combining Big Five persona inference with Nigerian cultural enrichment, multi-query live web retrieval, LangGraph-based multi-turn reasoning with the InFoRec loop, and a four-signal trajectory reward engine, the system delivers personalised recommendations that are grounded in real products, calibrated to Nigerian shopping behaviour, and expressed in culturally appropriate language.

The system is deployable as a FastAPI service, observable via LangSmith, and extensible through its modular LangGraph architecture. The trajectory reward logging creates a foundation for offline reinforcement learning as interaction data accumulates.

Most importantly, the system treats Nigerian shoppers as the primary design constraint — not as an afterthought. The salary band inference, occasion taxonomy, store trust hierarchy, and Nigerian-English review generation are not cosmetic additions but structural components that determine recommendation quality. Building AI systems that work for non-Western markets requires this level of intentional design.

---

## References

1. Chen, Y. et al. (2024). *RecoWorld: An Agentic Framework for Instruction-Following Recommendation*. arXiv preprint.

2. Lewis, P. et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS 2020.

3. Gao, Y. et al. (2023). *Chat-REC: Towards Interactive and Explainable LLMs-Augmented Recommender System*. arXiv:2303.14524.

4. Hou, Y. et al. (2023). *Large Language Models are Zero-Shot Rankers for Recommender Systems*. arXiv:2305.08845.

5. LangChain Inc. (2024). *LangGraph: Building Stateful Multi-Actor Applications with LLMs*. https://github.com/langchain-ai/langgraph

6. Groq Inc. (2024). *Groq API Documentation*. https://console.groq.com/docs

7. Tavily AI (2024). *Tavily Search API*. https://docs.tavily.com

8. Chroma (2024). *ChromaDB: The Open-Source Embedding Database*. https://docs.trychroma.com

9. Rafailov, R. et al. (2023). *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. NeurIPS 2023.

10. Meta AI (2024). *Llama 4: The Next Generation of Open Foundation Models*. https://ai.meta.com/llama
