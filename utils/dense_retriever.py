import hashlib
import os
import pickle
from typing import Dict, List

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, models
from tqdm import tqdm
from openai import OpenAI


class _BaseExampleEncoder:
    """Shared semantic retrieval logic for local and API-based encoders."""

    def __init__(self, version, dataset, docs, Refresh_ExpSimilarity):
        self.docs = []
        count = 0
        for doc in docs:
            doc.doc["doc_id"] = count
            count += 1
            self.docs.append(doc)

        os.makedirs("./output", exist_ok=True)
        self.semantic_similarity_path = f"./output/{version}_exp_semantic_similarity.csv"

        if not os.path.exists(self.semantic_similarity_path) or Refresh_ExpSimilarity:
            self.save_semantic_similarity(dataset)
            print("Semantic similarities were recomputed.")
        else:
            print("Using cached semantic similarities.")

        self.semantic_similarity = pd.read_csv(
            self.semantic_similarity_path,
            header=0,
            encoding="utf-8",
        )
        unnamed_columns = [
            column for column in self.semantic_similarity.columns if str(column).startswith("Unnamed:")
        ]
        if unnamed_columns:
            self.semantic_similarity = self.semantic_similarity.drop(columns=unnamed_columns)

    def get_semantic_similarity(self, ins_id, doc_id):
        dataset_id = int(ins_id.split("/")[1])
        doc_id = int(doc_id)
        cos_scores = self.semantic_similarity.iloc[dataset_id, doc_id]
        return cos_scores

    @staticmethod
    def _normalize_text(text: str) -> str:
        return text.replace("\n", " ")

    @staticmethod
    def _cosine_similarity(query_embedding: np.ndarray, target_embedding: np.ndarray) -> float:
        query_norm = np.linalg.norm(query_embedding)
        target_norm = np.linalg.norm(target_embedding)
        if query_norm == 0.0 or target_norm == 0.0:
            return 0.0
        return float(np.dot(query_embedding, target_embedding) / (query_norm * target_norm))

    def encode_text(self, text: str) -> np.ndarray:
        raise NotImplementedError

    def encode_texts(self, texts: List[str]) -> List[np.ndarray]:
        return [self.encode_text(text) for text in texts]

    def after_similarity_save(self):
        """Hook for subclasses that need to persist extra cache state."""

    def save_semantic_similarity(self, dataset):
        dataset = list(dataset)
        doc_texts = [doc.api_description() for doc in self.docs]
        doc_embeddings = self.encode_texts(doc_texts)
        for doc, doc_embedding in zip(self.docs, doc_embeddings):
            doc.doc["comment_embedding"] = doc_embedding

        query_texts = [ins.nl_user_query() for ins in dataset]
        query_embeddings = self.encode_texts(query_texts)

        len_dataset = len(dataset)
        len_docs = len(self.docs)
        df = pd.DataFrame(np.zeros((len_dataset, len_docs), dtype=np.float32))

        for ins, query_embedding in tqdm(
            list(zip(dataset, query_embeddings)),
            total=len(dataset),
        ):
            for doc in self.docs:
                target_embedding = doc.doc["comment_embedding"]
                cos_scores = self._cosine_similarity(query_embedding, target_embedding)
                dataset_id = int(ins.task_id().split("/")[1])
                doc_id = doc.doc["doc_id"]
                df.iloc[dataset_id, doc_id] = cos_scores

        df.to_csv(self.semantic_similarity_path, encoding="utf-8", index=False)
        self.after_similarity_save()


class Example_Encoder(_BaseExampleEncoder):
    """Local Transformer encoder for semantic retrieval."""

    device = "cpu"

    def __init__(
        self,
        version,
        dataset,
        docs,
        Refresh_ExpSimilarity,
        retriever_model_path="retriever_model_path",
        transformer_model_name="",
    ):
        assert os.path.exists(retriever_model_path)
        word_embedding_model = models.Transformer(transformer_model_name or retriever_model_path)
        pooling_model = models.Pooling(word_embedding_model.get_word_embedding_dimension())
        sentence_encoder = SentenceTransformer(modules=[word_embedding_model, pooling_model])
        self.encoder = sentence_encoder.to(self.device)
        super().__init__(version, dataset, docs, Refresh_ExpSimilarity)

    def encode_text(self, text: str) -> np.ndarray:
        embedding = self.encoder.encode(
            self._normalize_text(text),
            convert_to_numpy=True,
            device=self.device,
            show_progress_bar=False,
        )
        return np.asarray(embedding, dtype=np.float32)

    def encode_texts(self, texts: List[str]) -> List[np.ndarray]:
        if not texts:
            return []
        embeddings = self.encoder.encode(
            [self._normalize_text(text) for text in texts],
            convert_to_numpy=True,
            device=self.device,
            show_progress_bar=False,
        )
        return [np.asarray(embedding, dtype=np.float32) for embedding in embeddings]


class OpenAI_Example_Encoder(_BaseExampleEncoder):
    """OpenAI embedding encoder with a persistent on-disk cache."""

    def __init__(
        self,
        version,
        dataset,
        docs,
        Refresh_ExpSimilarity,
        api_key="YOUR_OPENAI_API_KEY",
        base_url="YOUR_OPENAI_BASE_URL",
        embedding_model="text-embedding-3-small",
        cache_path=None,
    ):
        if OpenAI is None:
            raise ImportError("openai is required to use OpenAI_Example_Encoder.")

        self.embedding_model = embedding_model
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
        )
        default_cache_name = embedding_model.replace("/", "_")
        self.embedding_cache_path = (
            cache_path or f"./output/{version}_{default_cache_name}_embedding_cache.pkl"
        )
        self.embedding_cache = self._load_embedding_cache()
        self.cache_dirty = False
        super().__init__(version, dataset, docs, Refresh_ExpSimilarity)

    def _load_embedding_cache(self) -> Dict[str, List[float]]:
        if not os.path.exists(self.embedding_cache_path):
            return {}
        with open(self.embedding_cache_path, "rb") as file:
            return pickle.load(file)

    def _save_embedding_cache(self):
        if not self.cache_dirty:
            return
        with open(self.embedding_cache_path, "wb") as file:
            pickle.dump(self.embedding_cache, file)
        self.cache_dirty = False

    def _build_cache_key(self, text: str) -> str:
        normalized_text = self._normalize_text(text)
        key_source = f"{self.embedding_model}::{normalized_text}"
        return hashlib.sha256(key_source.encode("utf-8")).hexdigest()

    def encode_text(self, text: str) -> np.ndarray:
        return self.encode_texts([text])[0]

    def encode_texts(self, texts: List[str]) -> List[np.ndarray]:
        if not texts:
            return []

        normalized_texts = [self._normalize_text(text) for text in texts]
        embeddings: List[np.ndarray] = [None] * len(normalized_texts)  # type: ignore
        missing_indices = []
        missing_texts = []
        missing_keys = []

        for index, normalized_text in enumerate(normalized_texts):
            cache_key = self._build_cache_key(normalized_text)
            cached_embedding = self.embedding_cache.get(cache_key)
            if cached_embedding is not None:
                embeddings[index] = np.asarray(cached_embedding, dtype=np.float32)
            else:
                missing_indices.append(index)
                missing_texts.append(normalized_text)
                missing_keys.append(cache_key)

        if missing_texts:
            response = self.client.embeddings.create(
                input=missing_texts,
                model=self.embedding_model,
            )
            for index, cache_key, item in zip(missing_indices, missing_keys, response.data):
                embedding = np.asarray(item.embedding, dtype=np.float32)
                self.embedding_cache[cache_key] = embedding.tolist()
                embeddings[index] = embedding
            self.cache_dirty = True

        return embeddings

    def after_similarity_save(self):
        self._save_embedding_cache()