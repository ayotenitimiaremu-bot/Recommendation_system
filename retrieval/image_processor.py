import base64

from config.settings import settings


class ImageProcessor:
    def __init__(self):
        from langchain_groq import ChatGroq
        self.llm = ChatGroq(
            model=settings.VISION_MODEL,
            temperature=0.2,
            groq_api_key=settings.GROQ_API_KEY,
        )

    def describe_image(self, image_base64: str) -> dict:
        from langchain_core.messages import HumanMessage
        from langchain_core.output_parsers import JsonOutputParser

        message = HumanMessage(
            content=[
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{image_base64}"
                    },
                },
                {
                    "type": "text",
                    "text": (
                        "Describe this fashion item for a shopping search.\n\n"
                        "Include ALL of the following you can see:\n"
                        "1. Item type (shoe, shirt, dress, bag, etc.)\n"
                        "2. Color(s) — be specific (e.g. \"tan suede\" not just \"brown\")\n"
                        "3. Material appearance (leather, suede, canvas, cotton, etc.)\n"
                        "4. Style (casual, formal, sporty, traditional, etc.)\n"
                        "5. Key design features (sole type, collar type, patterns, etc.)\n"
                        "6. Brand if visible\n"
                        "7. Formality level (very casual / smart casual / formal / very formal)\n\n"
                        "Write as a single clear paragraph optimised for "
                        "product search queries.\n\n"
                        "Return ONLY valid JSON:\n"
                        "{\n"
                        '  "description": "string",\n'
                        '  "item_type": "string",\n'
                        '  "primary_color": "string",\n'
                        '  "style_level": "casual|smart_casual|formal|very_formal",\n'
                        '  "key_features": ["string"],\n'
                        '  "brand_detected": "string or null",\n'
                        '  "search_query": "string (best 5-8 word search query)"\n'
                        "}"
                    ),
                },
            ]
        )

        try:
            response = self.llm.invoke([message])
            parser = JsonOutputParser()
            return parser.invoke(response.content)
        except Exception as e:
            print(f"[IMAGE ERROR] {e}")
            return {
                "description": "Fashion item (image processing failed)",
                "item_type": "unknown",
                "search_query": "fashion item",
            }

    def describe_image_from_path(self, image_path: str) -> dict:
        with open(image_path, "rb") as f:
            image_base64 = base64.b64encode(f.read()).decode("utf-8")
        return self.describe_image(image_base64)
