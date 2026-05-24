from rich import print as rprint

from config.settings import settings
from models.schemas import ProductResult


class FashionVectorStore:
    def __init__(self, persist_dir: str = settings.CHROMA_PERSIST_DIR):
        from langchain_chroma import Chroma
        from langchain_huggingface import HuggingFaceEmbeddings
        import chromadb

        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        self.client = chromadb.PersistentClient(path=persist_dir)

        self.products_store = Chroma(
            client=self.client,
            collection_name="fashion_products",
            embedding_function=self.embeddings,
        )

        self.interactions_store = Chroma(
            client=self.client,
            collection_name="user_interactions",
            embedding_function=self.embeddings,
        )

    def add_product(self, product: ProductResult) -> None:
        doc_text = (
            f"{product.title}. {product.description}. "
            f"Category: {product.category}. "
            f"Store: {product.store}. "
            f"Price: {product.price_formatted}. "
            f"Style context: {product.raw_metadata.get('style', '')}"
        )
        self.products_store.add_texts(
            texts=[doc_text],
            metadatas=[{
                "product_id": product.product_id,
                "store": product.store,
                "price_ngn": product.price_ngn,
                "category": product.category,
                "in_budget": str(product.in_budget),
            }],
            ids=[product.product_id],
        )

    def add_products_batch(self, products: list[ProductResult]) -> None:
        for i, product in enumerate(products, 1):
            self.add_product(product)
            rprint(f"[green]Indexed[/green] {i}/{len(products)}: {product.title}")

    def add_interaction(
        self,
        user_id: str,
        product: ProductResult,
        feedback: str,
        session_id: str,
    ) -> None:
        doc_text = (
            f"User {user_id} {feedback}d: {product.title} "
            f"from {product.store} at {product.price_formatted}. "
            f"Category: {product.category}."
        )
        self.interactions_store.add_texts(
            texts=[doc_text],
            metadatas=[{
                "user_id": user_id,
                "product_id": product.product_id,
                "feedback": feedback,
                "session_id": session_id,
                "category": product.category,
                "price_ngn": product.price_ngn,
            }],
        )

    def search_similar_products(
        self,
        query: str,
        n_results: int = 10,
        budget_max: float = None,
    ) -> list[dict]:
        results = self.products_store.similarity_search_with_score(
            query, k=n_results * 2
        )

        output = []
        for doc, score in results:
            meta = doc.metadata
            if budget_max and float(meta.get("price_ngn", 0)) > budget_max:
                continue
            output.append({
                "text": doc.page_content,
                "metadata": meta,
                "similarity_score": float(score),
            })
            if len(output) >= n_results:
                break

        return output

    # def get_user_liked_products(self, user_id: str) -> list[dict]:
    #     results = self.interactions_store.similarity_search(
    #         f"user {user_id}",
    #         k=20,
    #         filter={"user_id": user_id, "feedback": "like"},
    #     )
    #     return [doc.metadata for doc in results]

    # def get_user_disliked_products(self, user_id: str) -> list[dict]:
    #     results = self.interactions_store.similarity_search(
    #         f"user {user_id}",
    #         k=20,
    #         filter={"user_id": user_id, "feedback": "dislike"},
    #     )
    #     return [doc.metadata for doc in results]



    def get_user_liked_products(self, user_id: str) -> list[dict]:
        results = self.interactions_store.similarity_search(
            f"user {user_id}",
            k=20,
            filter={
                "$and": [
                    {"user_id": user_id},
                    {"feedback": "like"},
                ]
            },
        )
        return [doc.metadata for doc in results]


    def get_user_disliked_products(self, user_id: str) -> list[dict]:
        results = self.interactions_store.similarity_search(
            f"user {user_id}",
            k=20,
            filter={
                "$and": [
                    {"user_id": user_id},
                    {"feedback": "dislike"},
                ]
            },
        )
        return [doc.metadata for doc in results]

    def search_by_user_taste(
        self, user_id: str, category: str, n: int = 5
    ) -> list[dict]:
        liked = self.get_user_liked_products(user_id)
        if not liked:
            return []
        seed_ids = ", ".join(item["product_id"] for item in liked[:3])
        query = f"fashion items similar to: {seed_ids}"
        return self.search_similar_products(query, n)
