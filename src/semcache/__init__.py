"""semcache: a semantic cache for LLM calls."""

from .borderline import BorderlineLog, BorderlineMatch
from .cache import CacheHit, LLMResult, SemanticCache
from .embedders import (
    CallableEmbedder,
    Embedder,
    HashingEmbedder,
    OpenAIEmbedder,
    SentenceTransformerEmbedder,
)
from .index import ExactIndex, HNSWIndex, VectorIndex
from .postgres_store import PostgresStore
from .pricing import DEFAULT_PRICES, ModelPrice, PriceBook
from .redis_store import RedisStore
from .sqlite_store import EmbedderMismatchError, SQLiteStore
from .stats import CacheStats, ModelStats
from .store import BaseStore, CacheEntry, InMemoryStore
from .tuning import CalibrationResult, LabeledPair, calibrate, load_pairs

__version__ = "0.5.0"

__all__ = [
    "SemanticCache",
    "CacheHit",
    "LLMResult",
    "CacheEntry",
    "CacheStats",
    "ModelStats",
    "PriceBook",
    "ModelPrice",
    "DEFAULT_PRICES",
    "BaseStore",
    "InMemoryStore",
    "VectorIndex",
    "ExactIndex",
    "HNSWIndex",
    "SQLiteStore",
    "RedisStore",
    "PostgresStore",
    "EmbedderMismatchError",
    "Embedder",
    "HashingEmbedder",
    "SentenceTransformerEmbedder",
    "OpenAIEmbedder",
    "CallableEmbedder",
    "BorderlineLog",
    "BorderlineMatch",
    "calibrate",
    "load_pairs",
    "LabeledPair",
    "CalibrationResult",
    "__version__",
]
