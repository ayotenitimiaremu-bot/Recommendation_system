import json
import os
from datetime import datetime

from langchain_core.output_parsers import JsonOutputParser
from langchain_groq import ChatGroq
from rich.console import Console
from rich.table import Table

from config.settings import settings
from models.schemas import RecommendationItem

console = Console()


class RewardEngine:
    def __init__(self):
        self.llm = ChatGroq(
            model=settings.FAST_MODEL,
            temperature=0.1,
            groq_api_key=settings.GROQ_API_KEY,
        )
        self.json_parser = JsonOutputParser()

    # ------------------------------------------------------------------
    # Individual reward signals
    # ------------------------------------------------------------------

    def engagement_reward(self, session) -> float:
        likes = len(session.liked_ids)
        dislikes = len(session.disliked_ids)
        turns = session.turn_count

        raw = (likes * 0.3) - (dislikes * 0.15) + (turns * 0.1)

        if session.session_instructions:
            raw += 0.2

        return max(min(raw / 2.0, 1.0), -1.0)

    def instruction_following_reward(
        self,
        instruction: str,
        recommendations: list[RecommendationItem],
        budget_max: float,
    ) -> float:
        if not instruction:
            return 0.5

        budget_ok = all(
            r.product.price_ngn <= budget_max * 1.1
            for r in recommendations
        )

        recs_text = [
            f"{r.product.title} - {r.product.price_formatted}"
            for r in recommendations
        ]

        prompt = (
            f"Score 0.0 to 1.0: Did these recommendations "
            f"follow the instruction '{instruction}'?\n\n"
            f"Recommendations:\n{recs_text}\n\n"
            f"Consider: relevance to instruction, budget adherence, "
            f"style match.\n\n"
            f'Return ONLY JSON: {{"score": float, "reason": "string"}}'
        )

        try:
            response = self.llm.invoke(prompt)
            result = self.json_parser.invoke(response)
            base_score = float(result.get("score", 0.5))
            if not budget_ok:
                base_score *= 0.8
            return base_score
        except Exception:
            return 0.5

    def diversity_reward(self, recommendations: list[RecommendationItem]) -> float:
        if len(recommendations) < 2:
            return 0.5

        stores = [r.product.store for r in recommendations]
        prices = [r.product.price_ngn for r in recommendations]
        tones = [r.tone for r in recommendations]

        store_diversity = len(set(stores)) / len(stores)

        price_range = max(prices) - min(prices)
        price_diversity = min(price_range / 50_000, 1.0)

        tone_diversity = len(set(tones)) / max(len(tones), 1)

        return (
            0.4 * store_diversity
            + 0.4 * price_diversity
            + 0.2 * tone_diversity
        )

    def retention_reward(
        self, session, max_turns: int = 5
    ) -> float:
        if session.turn_count == 0:
            return 0.0

        turn_score = session.turn_count / max_turns

        disengaged = (
            len(session.disliked_ids) > 3
            and len(session.liked_ids) == 0
        )

        if disengaged:
            return -0.3

        return min(turn_score, 1.0)

    # ------------------------------------------------------------------
    # Composite
    # ------------------------------------------------------------------

    def compute_total_reward(
        self,
        session,
        recommendations: list[RecommendationItem],
        instructions: list[str],
        budget_max: float,
    ) -> dict:
        e = self.engagement_reward(session)

        last_instruction = instructions[-1] if instructions else ""
        i = self.instruction_following_reward(
            last_instruction, recommendations, budget_max
        )
        d = self.diversity_reward(recommendations)
        r = self.retention_reward(session)

        total = (0.40 * e) + (0.30 * i) + (0.15 * d) + (0.15 * r)

        quality = (
            "excellent" if total > 0.7
            else "good" if total > 0.4
            else "poor"
        )

        return {
            "total_reward": round(total, 4),
            "engagement_reward": round(e, 4),
            "instruction_following_reward": round(i, 4),
            "diversity_reward": round(d, 4),
            "retention_reward": round(r, 4),
            "session_quality": quality,
            "turn_count": session.turn_count,
            "likes": len(session.liked_ids),
            "dislikes": len(session.disliked_ids),
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_trajectory(
        self,
        user_id: str,
        session_id: str,
        reward_result: dict,
        recommendations: list[RecommendationItem],
    ) -> None:
        os.makedirs(f"data/sessions/{user_id}", exist_ok=True)

        trajectory = {
            "session_id": session_id,
            "timestamp": datetime.now().isoformat(),
            "reward": reward_result,
            "top_recommendations": [
                {
                    "title": r.product.title,
                    "store": r.product.store,
                    "price": r.product.price_ngn,
                    "rating": r.star_rating,
                    "match_score": r.match_score,
                }
                for r in recommendations[:3]
            ],
        }

        path = f"data/sessions/{user_id}/{session_id}_reward.json"
        with open(path, "w") as f:
            json.dump(trajectory, f, indent=2)

        self._print_reward_summary(reward_result)

    def _print_reward_summary(self, reward_result: dict) -> None:
        quality = reward_result["session_quality"]
        colour = {"excellent": "green", "good": "yellow", "poor": "red"}.get(
            quality, "white"
        )

        table = Table(
            title=f"Session Reward Summary — [{colour}]{quality.upper()}[/{colour}]",
            show_header=True,
            header_style="bold cyan",
        )
        table.add_column("Signal", style="bold")
        table.add_column("Score", justify="right")

        table.add_row("Engagement", str(reward_result["engagement_reward"]))
        table.add_row(
            "Instruction Following",
            str(reward_result["instruction_following_reward"]),
        )
        table.add_row("Diversity", str(reward_result["diversity_reward"]))
        table.add_row("Retention", str(reward_result["retention_reward"]))
        table.add_section()
        table.add_row(
            "[bold]Total Reward[/bold]",
            f"[bold {colour}]{reward_result['total_reward']}[/bold {colour}]",
        )
        table.add_section()
        table.add_row("Turns", str(reward_result["turn_count"]))
        table.add_row("Likes", str(reward_result["likes"]))
        table.add_row("Dislikes", str(reward_result["dislikes"]))

        console.print(table)
