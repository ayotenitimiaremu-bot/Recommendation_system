from datetime import datetime

import pytest

from memory.session_memory import SessionMemory
from models.schemas import (
    PersonalityTraits,
    ProductResult,
    QuickForm,
    SessionState,
    UserPersona,
)


@pytest.fixture
def sample_form() -> QuickForm:
    return QuickForm(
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
        free_text="I want something like Clarks",
    )


@pytest.fixture
def sample_persona() -> UserPersona:
    return UserPersona(
        user_id="test_user_001",
        age=29,
        occupation="engineer",
        gender="Male",
        location="Lagos",
        personality=PersonalityTraits(
            openness=2,
            conscientiousness=3,
            extraversion=1,
            agreeableness=2,
            neuroticism=2,
        ),
        style_preferences={
            "category": "Shoes",
            "occasion": "Work",
            "style": "Classic",
            "size": "UK9",
            "reference_item": "",
            "reference_search_query": "",
        },
        budget_ngn={
            "min": 50000,
            "max": 100000,
            "preferred": 75000,
        },
        nigerian_context={
            "salary_band": "mid",
            "shopping_style": "value_hunter",
            "typical_stores": ["Jumia", "Konga", "Jiji"],
            "fashion_awareness": "medium",
        },
        interaction_history=[],
        preference_state=(
            "A practical Lagos engineer who wants quality classic shoes "
            "at fair naira value. Prefers understated styles over bold ones."
        ),
    )


@pytest.fixture
def sample_products() -> list[ProductResult]:
    return [
        ProductResult(
            product_id="prod_001",
            title="Classic Leather Oxford — Black",
            category="Shoes",
            price_ngn=55000,
            store="Jumia",
            store_url="https://jumia.com.ng",
            product_url="https://jumia.com.ng/p/leather-oxford-black",
            description="Full-grain leather oxford in black. Goodyear-welted sole.",
            in_budget=True,
            raw_metadata={"style": "Classic"},
        ),
        ProductResult(
            product_id="prod_002",
            title="Suede Derby Shoe — Tan",
            category="Shoes",
            price_ngn=68000,
            store="Konga",
            store_url="https://konga.com",
            product_url="https://konga.com/product/suede-derby-tan",
            description="Soft tan suede derby with rubber sole. Smart-casual versatility.",
            in_budget=True,
            raw_metadata={"style": "Classic"},
        ),
        ProductResult(
            product_id="prod_003",
            title="ASOS Design Brogue — Brown",
            category="Shoes",
            price_ngn=115000,
            store="ASOS",
            store_url="https://asos.com",
            product_url="https://asos.com/asos-design/brogue-brown/prd/123",
            description="Full brogue with wing-tip detailing in burnished brown leather.",
            in_budget=False,
            raw_metadata={"style": "Classic"},
        ),
        ProductResult(
            product_id="prod_004",
            title="SHEIN Men's Slip-On Loafer",
            category="Shoes",
            price_ngn=35000,
            store="SHEIN",
            store_url="https://shein.com",
            product_url="https://shein.com/loafer-mens-p123",
            description="Penny loafer in faux leather. Lightweight and easy to wear.",
            in_budget=True,
            raw_metadata={"style": "Classic"},
        ),
        ProductResult(
            product_id="prod_005",
            title="Jiji Seller: Clarks Wallabee UK9",
            category="Shoes",
            price_ngn=42000,
            store="Jiji",
            store_url="https://jiji.ng",
            product_url="https://jiji.ng/listing/clarks-wallabee-uk9",
            description="Authentic Clarks Wallabee in sand suede, UK size 9. Good condition.",
            in_budget=True,
            raw_metadata={"style": "Classic"},
        ),
    ]


@pytest.fixture
def sample_session(sample_persona: UserPersona, sample_form: QuickForm) -> SessionState:
    return SessionState(
        session_id="test_session_001",
        user_id=sample_persona.user_id,
        persona=sample_persona,
        query=sample_form.free_text or sample_form.category,
        created_at=datetime.now().isoformat(),
    )
