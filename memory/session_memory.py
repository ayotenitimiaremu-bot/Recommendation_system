from datetime import datetime

from models.schemas import ProductResult


class SessionMemory:
    def __init__(self, session_id: str, user_id: str):
        self.session_id = session_id
        self.user_id = user_id
        self.turn_count = 0
        self.interactions: list[dict] = []
        self.liked_ids: list[str] = []
        self.disliked_ids: list[str] = []
        self.preference_state: str = ""
        self.session_instructions: list[dict] = []
        self.reward_signals: list[dict] = []

    def record_interaction(
        self,
        product: ProductResult,
        feedback: str,
        comment: str = None,
    ) -> None:
        entry = {
            "action": feedback,
            "product_id": product.product_id,
            "product_title": product.title,
            "price_ngn": product.price_ngn,
            "store": product.store,
            "category": product.category,
            "timestamp": datetime.now().isoformat(),
            "comment": comment,
        }
        self.interactions.append(entry)

        if feedback == "like":
            self.liked_ids.append(product.product_id)
        elif feedback == "dislike":
            self.disliked_ids.append(product.product_id)

    def record_instruction(self, instruction: str) -> None:
        self.session_instructions.append({
            "instruction": instruction,
            "turn": self.turn_count,
            "timestamp": datetime.now().isoformat(),
        })

    def increment_turn(self) -> None:
        self.turn_count += 1

    def compute_importance_score(
        self, interaction: dict, target_category: str
    ) -> float:
        score = 0.0

        if interaction.get("category") == target_category:
            score += 0.4

        if interaction.get("action") == "like":
            score += 0.35
        elif interaction.get("action") == "dislike":
            score += 0.25

        recency_bonus = 0.0
        try:
            idx = self.interactions.index(interaction)
            if idx >= len(self.interactions) - 3:
                recency_bonus = 0.2
        except ValueError:
            pass

        return min(score + recency_bonus, 1.0)

    def get_relevant_memory(
        self, target_category: str, threshold: float = 0.4
    ) -> list[dict]:
        scored = [
            (i, self.compute_importance_score(i, target_category))
            for i in self.interactions
        ]
        filtered = [(i, s) for i, s in scored if s >= threshold]
        return [i for i, _ in sorted(filtered, key=lambda x: x[1], reverse=True)]

    def get_disliked_patterns(self) -> dict:
        disliked = [i for i in self.interactions if i["action"] == "dislike"]

        stores = list({i["store"] for i in disliked if i.get("store")})
        categories = list({i["category"] for i in disliked if i.get("category")})

        prices = [i["price_ngn"] for i in disliked if i.get("price_ngn") is not None]
        price_range = (min(prices), max(prices)) if prices else None

        return {
            "disliked_stores": stores,
            "disliked_price_range": price_range,
            "disliked_categories": categories,
            "count": len(disliked),
        }

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "user_id": self.user_id,
            "turn_count": self.turn_count,
            "interactions": self.interactions,
            "liked_ids": self.liked_ids,
            "disliked_ids": self.disliked_ids,
            "preference_state": self.preference_state,
            "session_instructions": self.session_instructions,
            "reward_signals": self.reward_signals,
        }
