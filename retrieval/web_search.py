import re
import uuid
from urllib.parse import urlparse

from config.settings import settings
from models.schemas import ProductResult

TRUSTED_STORES = [
    "jumia.com.ng", "konga.com", "jiji.ng",
    "fashpa.com", "payporte.com", "ajebomarket.com",
    "zara.com", "asos.com", "shein.com", "myntra.com",
]

NGN_TO_USD_RATE = 1600
GBP_TO_NGN_RATE = 2000

_STORE_NAME_MAP = {
    "jumia.com.ng": "Jumia",
    "konga.com": "Konga",
    "jiji.ng": "Jiji",
    "fashpa.com": "Fashpa",
    "payporte.com": "Payporte",
    "zara.com": "Zara",
    "asos.com": "ASOS",
    "shein.com": "SHEIN",
    "myntra.com": "Myntra",
}

_TITLE_NOISE = re.compile(
    r"\s*[-|]\s*(Jumia Nigeria|Konga|Jiji|ASOS|SHEIN|Zara|Myntra"
    r"|Online Shopping|Buy Online|Nigeria).*$",
    re.IGNORECASE,
)


class FashionWebSearcher:
    def __init__(self):
        from tavily import TavilyClient
        self.client = TavilyClient(api_key=settings.TAVILY_API_KEY)

    def search(self, query: str, max_results: int = 8) -> list[dict]:
        try:
            response = self.client.search(
                query=query,
                search_depth="advanced",
                max_results=max_results,
                include_raw_content=False,
                include_answer=False,
            )
            return response.get("results", [])
        except Exception as e:
            print(f"[SEARCH ERROR] {e}")
            return []

    def search_fashion_products(
        self,
        queries: list[str],
        budget_ngn: float,
        category: str,
    ) -> list[ProductResult]:
        all_raw: list[dict] = []
        for query in queries:
            all_raw.extend(self.search(query))

        products: list[ProductResult] = []
        seen_urls: set[str] = set()

        for result in all_raw:
            url = result.get("url", "")
            if url in seen_urls:
                continue
            seen_urls.add(url)

            product = self.parse_search_result(result, budget_ngn, category)
            if product:
                products.append(product)

        return products

    def parse_search_result(
        self,
        result: dict,
        budget_ngn: float,
        category: str,
    ) -> ProductResult | None:
        url = result.get("url", "")
        title = result.get("title", "Unknown Product")
        content = result.get("content", "")

        store = self.extract_store_name(url)
        price_ngn = self.extract_price(content, url)

        if price_ngn is None:
            price_ngn = budget_ngn * 0.8
            estimated = True
        else:
            estimated = False

        return ProductResult(
            product_id=str(uuid.uuid4())[:8],
            title=self.clean_title(title),
            category=category,
            price_ngn=price_ngn,
            store=store,
            store_url=f"https://{self.extract_domain(url)}",
            product_url=url,
            description=content[:300],
            in_budget=price_ngn <= budget_ngn,
            raw_metadata={
                "estimated_price": estimated,
                "search_snippet": content[:150],
            },
        )

    def extract_store_name(self, url: str) -> str:
        domain = self.extract_domain(url)
        if domain in _STORE_NAME_MAP:
            return _STORE_NAME_MAP[domain]
        # Strip leading www. and trailing TLD(s), capitalise
        name = re.sub(r"^www\.", "", domain)
        name = re.sub(r"\.(com|ng|net|org|co\.uk).*$", "", name, flags=re.IGNORECASE)
        return name.capitalize() if name else domain

    def extract_price(self, content: str, url: str) -> float | None:
        # 1. Naira symbol or NGN prefix
        m = re.search(r"₦([\d,]+)", content)
        if m:
            return float(m.group(1).replace(",", ""))

        m = re.search(r"NGN\s*([\d,]+)", content, re.IGNORECASE)
        if m:
            return float(m.group(1).replace(",", ""))

        # 2. Bare comma-formatted number in plausible NGN range
        for m in re.finditer(r"\b(\d{1,3}(?:,\d{3})+)\b", content):
            value = float(m.group(1).replace(",", ""))
            if 1_000 <= value <= 10_000_000:
                return value

        # 3. USD
        m = re.search(r"\$([\d,]+\.?\d*)", content)
        if m:
            usd = float(m.group(1).replace(",", ""))
            return round(usd * NGN_TO_USD_RATE)

        # 4. GBP
        m = re.search(r"£([\d,]+\.?\d*)", content)
        if m:
            gbp = float(m.group(1).replace(",", ""))
            return round(gbp * GBP_TO_NGN_RATE)

        return None

    def clean_title(self, title: str) -> str:
        title = _TITLE_NOISE.sub("", title)
        title = re.sub(r"^Buy\s+", "", title, flags=re.IGNORECASE)
        title = title.strip()
        return title[:80]

    def extract_domain(self, url: str) -> str:
        return urlparse(url).netloc

