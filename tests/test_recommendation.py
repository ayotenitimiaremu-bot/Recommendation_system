from datetime import datetime

import pytest
from pydantic import ValidationError

from memory.session_memory import SessionMemory
from models.schemas import (
    PersonalityTraits,
    ProductResult,
    QuickForm,
    RecommendationItem,
    SessionState,
    UserPersona,
)
from retrieval.web_search import FashionWebSearcher
from rl.reward_engine import RewardEngine


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_rec(product: ProductResult, rank: int = 1) -> RecommendationItem:
    return RecommendationItem(
        rank=rank,
        product=product,
        match_score=0.75,
        review_text="Good quality product.",
        star_rating=4.0,
        tone="positive",
        why_this_for_you="Matches your classic work style.",
        nigerian_commentary="E worth every kobo.",
        value_assessment="Good buy — within your budget.",
        reasoning_trace="Ranked by style and price fit.",
    )


def _session_with_interactions(
    likes: int, dislikes: int, turns: int, products: list[ProductResult]
) -> SessionMemory:
    session = SessionMemory("s_test", "u_test")
    session.turn_count = turns

    for i in range(likes):
        p = products[i % len(products)]
        entry = {
            "action": "like",
            "product_id": p.product_id,
            "product_title": p.title,
            "price_ngn": p.price_ngn,
            "store": p.store,
            "category": p.category,
            "timestamp": datetime.now().isoformat(),
            "comment": None,
        }
        session.interactions.append(entry)
        session.liked_ids.append(p.product_id)

    for i in range(dislikes):
        p = products[i % len(products)]
        entry = {
            "action": "dislike",
            "product_id": p.product_id,
            "product_title": p.title,
            "price_ngn": p.price_ngn,
            "store": p.store,
            "category": p.category,
            "timestamp": datetime.now().isoformat(),
            "comment": None,
        }
        session.interactions.append(entry)
        session.disliked_ids.append(p.product_id)

    return session


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------

class TestQuickFormValidation:
    def test_valid_form_passes(self, sample_form: QuickForm):
        assert sample_form.age == 29
        assert sample_form.budget_max >= sample_form.budget_min

    def test_budget_max_less_than_min_raises(self):
        with pytest.raises(ValidationError, match="budget_max"):
            QuickForm(
                gender="Male",
                category="Shoes",
                occasion="Work",
                budget_min=100000,
                budget_max=50000,
                size="UK9",
                location="Lagos",
                style="Classic",
                age=29,
                occupation="engineer",
            )

    def test_invalid_gender_raises(self):
        with pytest.raises(ValidationError):
            QuickForm(
                gender="Other",
                category="Shoes",
                occasion="Work",
                budget_min=50000,
                budget_max=100000,
                size="UK9",
                location="Lagos",
                style="Classic",
                age=29,
                occupation="engineer",
            )

    def test_age_below_minimum_raises(self):
        with pytest.raises(ValidationError):
            QuickForm(
                gender="Female",
                category="Dresses",
                occasion="Casual",
                budget_min=10000,
                budget_max=30000,
                size="M",
                location="Abuja",
                style="Trendy",
                age=10,
                occupation="student",
            )


# ---------------------------------------------------------------------------
# Computed fields
# ---------------------------------------------------------------------------

class TestProductResultComputedField:
    def test_price_formatted_naira_symbol(self):
        product = ProductResult(
            product_id="p_test",
            title="Test Shoe",
            category="Shoes",
            price_ngn=45000,
            store="Jumia",
            store_url="https://jumia.com.ng",
            product_url="https://jumia.com.ng/test",
            description="A test shoe.",
            in_budget=True,
        )
        assert product.price_formatted == "₦45,000"

    def test_price_formatted_large_amount(self):
        product = ProductResult(
            product_id="p_test2",
            title="Expensive Shoe",
            category="Shoes",
            price_ngn=1250000,
            store="ASOS",
            store_url="https://asos.com",
            product_url="https://asos.com/test",
            description="Premium shoe.",
            in_budget=False,
        )
        assert product.price_formatted == "₦1,250,000"


# ---------------------------------------------------------------------------
# Session memory
# ---------------------------------------------------------------------------

class TestSessionMemory:
    def test_record_like_updates_liked_ids(self, sample_products: list[ProductResult]):
        session = SessionMemory("test_session", "test_user")
        product = sample_products[0]
        session.record_interaction(product, "like")
        assert product.product_id in session.liked_ids
        assert len(session.interactions) == 1
        assert session.interactions[0]["action"] == "like"

    def test_record_dislike_updates_disliked_ids(self, sample_products: list[ProductResult]):
        session = SessionMemory("test_session", "test_user")
        product = sample_products[1]
        session.record_interaction(product, "dislike")
        assert product.product_id in session.disliked_ids
        assert product.product_id not in session.liked_ids

    def test_increment_turn(self):
        session = SessionMemory("s1", "u1")
        session.increment_turn()
        session.increment_turn()
        assert session.turn_count == 2

    def test_to_dict_serialisable(self, sample_products: list[ProductResult]):
        session = SessionMemory("s1", "u1")
        session.record_interaction(sample_products[0], "like")
        d = session.to_dict()
        assert d["session_id"] == "s1"
        assert len(d["interactions"]) == 1
        assert isinstance(d["liked_ids"], list)

    def test_get_disliked_patterns(self, sample_products: list[ProductResult]):
        session = SessionMemory("s1", "u1")
        session.record_interaction(sample_products[2], "dislike")  # ASOS
        session.record_interaction(sample_products[3], "dislike")  # SHEIN
        patterns = session.get_disliked_patterns()
        assert patterns["count"] == 2
        assert "ASOS" in patterns["disliked_stores"]
        assert "SHEIN" in patterns["disliked_stores"]
        assert patterns["disliked_price_range"] is not None


# ---------------------------------------------------------------------------
# Importance scoring
# ---------------------------------------------------------------------------

class TestImportanceScoring:
    def test_matching_category_and_like_scores_high(self):
        session = SessionMemory("s1", "u1")
        interaction = {
            "action": "like",
            "product_id": "p1",
            "product_title": "Test Shoe",
            "price_ngn": 50000,
            "store": "Jumia",
            "category": "Shoes",
            "timestamp": "2024-01-01",
            "comment": None,
        }
        session.interactions.append(interaction)
        score = session.compute_importance_score(interaction, "Shoes")
        assert score >= 0.4

    def test_dislike_is_still_informative(self):
        session = SessionMemory("s1", "u1")
        interaction = {
            "action": "dislike",
            "product_id": "p2",
            "product_title": "Bad Shoe",
            "price_ngn": 30000,
            "store": "Jiji",
            "category": "Shoes",
            "timestamp": "2024-01-01",
            "comment": None,
        }
        session.interactions.append(interaction)
        score = session.compute_importance_score(interaction, "Shoes")
        assert score > 0.0

    def test_recency_bonus_applied_to_last_three(self):
        session = SessionMemory("s1", "u1")
        old = {
            "action": "like",
            "product_id": "p_old",
            "product_title": "Old Shoe",
            "price_ngn": 40000,
            "store": "Jumia",
            "category": "Bags",
            "timestamp": "2024-01-01",
            "comment": None,
        }
        recent = {
            "action": "like",
            "product_id": "p_new",
            "product_title": "New Shoe",
            "price_ngn": 60000,
            "store": "Konga",
            "category": "Shoes",
            "timestamp": "2024-01-02",
            "comment": None,
        }
        session.interactions.extend([old, recent])
        score_recent = session.compute_importance_score(recent, "Shoes")
        score_old = session.compute_importance_score(old, "Shoes")
        # recent gets recency bonus + category match + like; old gets none
        assert score_recent > score_old


# ---------------------------------------------------------------------------
# Price extraction
# ---------------------------------------------------------------------------

class TestExtractPrice:
    def setup_method(self):
        self.searcher = FashionWebSearcher()

    def test_naira_symbol(self):
        assert self.searcher.extract_price("Price: ₦45,000", "") == 45000.0

    def test_ngn_prefix(self):
        assert self.searcher.extract_price("NGN 78000", "") == 78000.0

    def test_usd_conversion(self):
        result = self.searcher.extract_price("$28", "")
        assert result == 44800.0  # 28 * 1600

    def test_gbp_conversion(self):
        result = self.searcher.extract_price("£50", "")
        assert result == 100000.0  # 50 * 2000

    def test_no_price_returns_none(self):
        assert self.searcher.extract_price("no price here", "") is None

    def test_comma_formatted_number_in_range(self):
        result = self.searcher.extract_price("Get it for 25,000 today", "")
        assert result == 25000.0

    def test_number_out_of_range_ignored(self):
        # 12 is below the 1,000 floor so should not match as a price
        result = self.searcher.extract_price("only 12 left in stock", "")
        assert result is None


# ---------------------------------------------------------------------------
# Reward engine
# ---------------------------------------------------------------------------

class TestRewardEngine:
    def test_positive_session_reward(self, sample_products: list[ProductResult]):
        engine = RewardEngine()
        session = _session_with_interactions(
            likes=3, dislikes=1, turns=3, products=sample_products
        )
        recs = [_make_rec(p, i + 1) for i, p in enumerate(sample_products[:3])]
        reward = engine.compute_total_reward(session, recs, [], 100000)
        assert reward["total_reward"] > 0
        assert reward["session_quality"] in ("good", "excellent")
        assert reward["likes"] == 3
        assert reward["dislikes"] == 1

    def test_negative_session_reward(self, sample_products: list[ProductResult]):
        engine = RewardEngine()
        session = _session_with_interactions(
            likes=0, dislikes=4, turns=1, products=sample_products
        )
        recs = [_make_rec(p, i + 1) for i, p in enumerate(sample_products[:3])]
        reward = engine.compute_total_reward(session, recs, [], 100000)
        assert reward["total_reward"] < 0.3

    def test_reward_dict_has_all_keys(self, sample_products: list[ProductResult]):
        engine = RewardEngine()
        session = SessionMemory("s1", "u1")
        recs = [_make_rec(sample_products[0])]
        reward = engine.compute_total_reward(session, recs, [], 100000)
        expected_keys = {
            "total_reward", "engagement_reward", "instruction_following_reward",
            "diversity_reward", "retention_reward", "session_quality",
            "turn_count", "likes", "dislikes",
        }
        assert expected_keys.issubset(reward.keys())

    def test_diversity_reward_same_store_is_low(self, sample_products: list[ProductResult]):
        engine = RewardEngine()
        same_store_products = [
            sample_products[0].model_copy(update={"product_id": f"p_{i}", "store": "Jumia"})
            for i in range(5)
        ]
        recs = [_make_rec(p, i + 1) for i, p in enumerate(same_store_products)]
        score = engine.diversity_reward(recs)
        assert score < 0.5

    def test_diversity_reward_different_stores_is_high(self, sample_products: list[ProductResult]):
        engine = RewardEngine()
        stores = ["Jumia", "Konga", "ASOS", "SHEIN", "Jiji"]
        varied_products = [
            sample_products[i % len(sample_products)].model_copy(
                update={"product_id": f"p_{i}", "store": stores[i], "price_ngn": 40000 + i * 15000}
            )
            for i in range(5)
        ]
        recs = [_make_rec(p, i + 1) for i, p in enumerate(varied_products)]
        score = engine.diversity_reward(recs)
        assert score > 0.4

    def test_diverse_reward_exceeds_same_store_reward(self, sample_products: list[ProductResult]):
        engine = RewardEngine()

        same = [
            _make_rec(
                sample_products[0].model_copy(
                    update={"product_id": f"same_{i}", "store": "Jumia"}
                ), i + 1
            )
            for i in range(5)
        ]
        stores = ["Jumia", "Konga", "ASOS", "SHEIN", "Jiji"]
        diverse = [
            _make_rec(
                sample_products[i % len(sample_products)].model_copy(
                    update={"product_id": f"div_{i}", "store": stores[i], "price_ngn": 40000 + i * 12000}
                ), i + 1
            )
            for i in range(5)
        ]
        assert engine.diversity_reward(diverse) > engine.diversity_reward(same)

    def test_retention_reward_disengaged_session_is_negative(self):
        engine = RewardEngine()
        session = SessionMemory("s1", "u1")
        session.turn_count = 2
        for i in range(4):
            session.disliked_ids.append(f"p_{i}")
        assert engine.retention_reward(session) == -0.3

    def test_engagement_reward_instruction_bonus(self):
        engine = RewardEngine()
        session_without = SessionMemory("s1", "u1")
        session_without.turn_count = 2
        session_without.liked_ids = ["p1"]

        session_with = SessionMemory("s2", "u1")
        session_with.turn_count = 2
        session_with.liked_ids = ["p1"]
        session_with.session_instructions = [
            {"instruction": "Show me something more formal", "turn": 1, "timestamp": "now"}
        ]

        assert engine.engagement_reward(session_with) > engine.engagement_reward(session_without)


# ---------------------------------------------------------------------------
# Integration tests (require real API keys — skipped in CI by default)
# ---------------------------------------------------------------------------

@pytest.mark.integration
class TestPersonaAgentIntegration:
    def test_cold_start_persona(self, sample_form: QuickForm):
        from agents.persona_agent import PersonaAgent
        agent = PersonaAgent()
        persona, welcome = agent.build_persona(sample_form)

        assert isinstance(persona, UserPersona)
        assert 1 <= persona.personality.openness <= 3
        assert 1 <= persona.personality.conscientiousness <= 3
        assert persona.nigerian_context.get("salary_band") in ("low", "mid", "high")
        assert persona.nigerian_context.get("shopping_style") in (
            "value_hunter", "brand_conscious", "trend_follower", "practical", "occasional"
        )
        assert len(welcome) > 10


@pytest.mark.integration
@pytest.mark.slow
class TestFullRecommendationFlow:
    def test_end_to_end(self, sample_form: QuickForm):
        from agents.persona_agent import PersonaAgent
        from agents.recommendation_agent import RecommendationAgent
        from agents.search_agent import SearchAgent

        persona_agent = PersonaAgent()
        persona, welcome = persona_agent.build_persona(sample_form)

        search_agent = SearchAgent()
        candidates = search_agent.find_products(persona, sample_form)
        assert len(candidates) > 0

        session = SessionState(
            session_id="integration_test_session",
            user_id=persona.user_id,
            persona=persona,
            query=sample_form.free_text or sample_form.category,
            created_at=datetime.now().isoformat(),
        )

        reco_agent = RecommendationAgent()
        recs, msg, updated_persona = reco_agent.get_recommendations(
            persona, sample_form, candidates, session
        )

        assert len(recs) >= 1
        assert all(1.0 <= r.star_rating <= 5.0 for r in recs)
        assert all(len(r.nigerian_commentary) > 0 for r in recs)
        assert isinstance(updated_persona, UserPersona)
