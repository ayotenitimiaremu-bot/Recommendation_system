from typing import Literal, Optional
from pydantic import BaseModel, Field, computed_field, model_validator


class PersonalityTraits(BaseModel):
    openness: int = Field(ge=1, le=3)
    conscientiousness: int = Field(ge=1, le=3)
    extraversion: int = Field(ge=1, le=3)
    agreeableness: int = Field(ge=1, le=3)
    neuroticism: int = Field(ge=1, le=3)


class QuickForm(BaseModel):
    gender: Literal["Male", "Female", "Unisex"]
    category: Literal[
        "Shirts", "Shoes", "Dresses",
        "Trousers", "Bags", "Accessories",
        "Sportswear", "Traditional",
    ]
    occasion: Literal["Casual", "Work", "Party", "Sports", "Traditional Event"]
    budget_min: float = Field(ge=0)
    budget_max: float = Field(ge=0)
    size: str
    location: Literal["Lagos", "Abuja", "Port Harcourt", "Kano", "Ibadan", "Other"]
    style: Literal["Trendy", "Classic", "Traditional", "Streetwear", "Minimalist"]
    age: int = Field(ge=13, le=90)
    occupation: str
    image_base64: Optional[str] = None
    free_text: Optional[str] = None

    @model_validator(mode="after")
    def budget_max_gte_min(self) -> "QuickForm":
        if self.budget_max < self.budget_min:
            raise ValueError("budget_max must be >= budget_min")
        return self

    model_config = {
        "json_schema_extra": {
            "example": {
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
                "free_text": "I wan something like Clarks but within budget",
            }
        }
    }


class UserPersona(BaseModel):
    user_id: str
    age: int
    occupation: str
    gender: str
    location: str
    personality: PersonalityTraits
    style_preferences: dict   # category, occasion, style, size
    budget_ngn: dict          # min, max, preferred
    nigerian_context: dict    # salary_band, shopping_style, etc.
    interaction_history: list[dict]   # past likes/dislikes
    preference_state: str     # current z_t — natural language summary


class ProductResult(BaseModel):
    product_id: str
    title: str
    category: str
    price_ngn: float
    store: str
    store_url: str
    product_url: str
    description: str
    image_url: Optional[str] = None
    size_available: Optional[str] = None
    in_budget: bool
    raw_metadata: dict = {}

    @computed_field
    @property
    def price_formatted(self) -> str:
        return f"₦{self.price_ngn:,.0f}"


class RecommendationItem(BaseModel):
    rank: int
    product: ProductResult
    match_score: float = Field(ge=0.0, le=1.0)
    review_text: str
    star_rating: float = Field(ge=1.0, le=5.0)
    tone: str
    why_this_for_you: str
    nigerian_commentary: str
    value_assessment: str
    reasoning_trace: str


class SessionState(BaseModel):
    session_id: str
    user_id: str
    persona: UserPersona
    query: str
    turn_count: int = 0
    recommendations: list[RecommendationItem] = []
    feedback_history: list[dict] = []   # {item_id, feedback, timestamp, comment}
    liked_products: list[str] = []
    disliked_products: list[str] = []
    session_active: bool = True
    created_at: str


class FeedbackRequest(BaseModel):
    session_id: str
    product_id: str
    feedback: Literal["like", "dislike"]
    comment: Optional[str] = None


class ContinueRequest(BaseModel):
    session_id: str
    instruction: str


class StartSessionRequest(BaseModel):
    user_id: Optional[str] = None
    form: QuickForm


class RecommendationResponse(BaseModel):
    session_id: str
    turn: int
    recommendations: list[RecommendationItem]
    agent_message: str
    session_active: bool
