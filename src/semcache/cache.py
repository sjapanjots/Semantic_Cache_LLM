"""The :class:`SemanticCache`: look up answers by meaning instead of exact text."""

from __future__ import annotations

import asyncio
import functools
import inspect
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from .borderline import BorderlineLog, BorderlineMatch
from .embedders import Embedder, HashingEmbedder, exact_key
from .index import IndexSpec
from .pricing import PriceBook
from .sqlite_store import SQLiteStore
from .stats import CacheStats, StatsTracker
from .store import BaseStore, CacheEntry, InMemoryStore

__all__ = ["SemanticCache", "CacheHit", "LLMResult", "in_namespace"]


def in_namespace(scope: str, namespace: str) -> bool:
    """Whether an entry's scope belongs to ``namespace``.

    Scopes look like ``"<namespace>::<model>"``. The client wrappers add a hash of the
    request (``"anthropic/1a2b3c::<model>"``), which still belongs to ``"anthropic"``.
    """
    return scope.startswith(f"{namespace}::") or scope.startswith(f"{namespace}/")


F = TypeVar("F", bound=Callable[..., Any])


@dataclass(frozen=True)
class CacheHit:
    """Result of a successful lookup."""

    response: Any
    similarity: float
    entry: CacheEntry
    exact: bool = False
    cost_saved: float = 0.0


@dataclass
class LLMResult:
    """What an LLM call function can return to :meth:`SemanticCache.get_or_call`.

    Returning a bare value also works; then the call is recorded as costing nothing.
    """

    response: Any
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float | None = None


class SemanticCache:
    """Return a saved LLM answer when a new prompt means the same as an old one.

    Args:
        embedder: turns prompts into vectors. Defaults to :class:`HashingEmbedder`.
        store: where entries live. Defaults to :class:`InMemoryStore`.
        path: shorthand for ``store=SQLiteStore(path)``, to persist the cache to a file.
        index: vector index for the store this cache creates: ``"exact"`` (default),
            ``"hnsw"`` for large caches, or a ``factory(dim)``. See :mod:`semcache.index`.
        threshold: minimum cosine similarity (0..1) for a semantic hit. Higher is stricter.
            Defaults to the embedder's ``recommended_threshold`` (0.85 if it has none).
        thresholds: thresholds for particular namespaces, such as one per tenant:
            ``{"acme": 0.93}``. Namespaces not listed use ``threshold``. Also applies to
            requests made through a client wrapper with that namespace. The mapping is
            copied to :attr:`thresholds`, which can be changed while the cache is in use.
        namespace: default namespace; entries in different namespaces never match.
        pricing: a :class:`PriceBook`, or a ``{"model": (input, output)}`` mapping of
            USD per million tokens merged over the bundled defaults.
        ttl: seconds an entry stays valid. ``None`` keeps entries forever.
        max_entries: cap on stored entries. When it is exceeded, the least recently
            used tenth are evicted at once, so the store is not scanned on every write.
        stats_flush_every: with a persistent store, save stats every N operations
            (they are always saved on :meth:`close`).
        verifier: optional ``verifier(prompt, entry, similarity) -> bool`` called on
            semantic (not exact) hits; returning False turns the hit into a miss. See
            :class:`semcache.verifier.LLMVerifier`.
        borderline_log: optional :class:`BorderlineLog` that records semantic matches
            close to the threshold, so you can tune it from real traffic. Off by
            default, because it stores users' questions in a file.
    """

    @staticmethod
    def _validate_threshold(value: float, *, label: str = "threshold") -> float:
        """Return a validated finite similarity threshold in the open/closed unit interval."""
        if isinstance(value, bool):
            raise ValueError(f"{label} must be in (0, 1]")
        try:
            numeric = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{label} must be in (0, 1]") from exc
        if not math.isfinite(numeric) or not 0.0 < numeric <= 1.0:
            raise ValueError(f"{label} must be in (0, 1]")
        return numeric

    def __init__(
        self,
        embedder: Embedder | None = None,
        store: BaseStore | None = None,
        *,
        path: str | Path | None = None,
        index: IndexSpec = None,
        threshold: float | None = None,
        thresholds: Mapping[str, float] | None = None,
        namespace: str = "default",
        pricing: PriceBook | Mapping[str, Any] | None = None,
        ttl: float | None = None,
        max_entries: int | None = None,
        stats_flush_every: int = 20,
        verifier: Callable[[str, CacheEntry, float], bool] | None = None,
        borderline_log: BorderlineLog | None = None,
    ) -> None:
        if store is not None and path is not None:
            raise ValueError("pass either store or path, not both")
        if store is not None and index is not None:
            raise ValueError("pass index to the store you create, not to SemanticCache")
        if ttl is not None and ttl <= 0:
            raise ValueError("ttl must be positive")
        if max_entries is not None and max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        self.embedder: Embedder = embedder or HashingEmbedder()
        if threshold is None:
            threshold = float(getattr(self.embedder, "recommended_threshold", 0.85))
        threshold = self._validate_threshold(threshold)
        thresholds = {
            name: self._validate_threshold(value, label=f"threshold for namespace {name!r}")
            for name, value in dict(thresholds or {}).items()
        }
        if store is None:
            store = (
                SQLiteStore(path, index=index) if path is not None else InMemoryStore(index=index)
            )
        self.store: BaseStore = store
        self.store.bind_embedder(self.embedder.name)
        self.threshold = threshold
        self.thresholds: dict[str, float] = thresholds
        self.namespace = namespace
        self.pricing = pricing if isinstance(pricing, PriceBook) else PriceBook(pricing)
        self.ttl = ttl
        self.max_entries = max_entries
        self.stats_flush_every = max(1, stats_flush_every)
        self.verifier = verifier
        self.borderline_log = borderline_log
        saved = self.store.load_stats()
        self._stats = StatsTracker(CacheStats.from_dict(saved) if saved else None)
        self._ops_since_flush = 0
        self._lock = threading.RLock()
        # A miss is usually followed by set() for the same prompt; remember recent vectors
        # so a paid embedding API is not called twice.
        self._vectors: OrderedDict[str, Any] = OrderedDict()

    # -- helpers -----------------------------------------------------------------------

    def _scope(self, namespace: str | None, model: str | None) -> str:
        """Entries only match within the same namespace *and* model."""
        return f"{namespace or self.namespace}::{model or '*'}"

    def _embed_one(self, text: str):
        with self._lock:
            vector = self._vectors.get(text)
            if vector is not None:
                self._vectors.move_to_end(text)
                return vector
        vector = self.embedder.embed([text])[0]
        with self._lock:
            self._vectors[text] = vector
            if len(self._vectors) > 128:
                self._vectors.popitem(last=False)
        return vector

    def _expired(self, entry: CacheEntry, now: float) -> bool:
        return self.ttl is not None and now - entry.created_at > self.ttl

    def _after_op(self) -> None:
        self._ops_since_flush += 1
        if self._ops_since_flush >= self.stats_flush_every:
            self.flush_stats()

    def _evict(self) -> None:
        if self.max_entries is None or len(self.store) <= self.max_entries:
            return
        # Make room for a tenth more writes, so a full cache isn't scanned on every set().
        target = self.max_entries - self.max_entries // 10
        excess = len(self.store) - target
        oldest = sorted(self.store.entries(), key=lambda e: e.last_used_at)[:excess]
        for entry in oldest:
            self.store.delete(entry.id)

    def entry_cost(self, entry: CacheEntry) -> float:
        """What the call that produced ``entry`` cost, i.e. what one hit on it saves."""
        if entry.cost is not None:
            return entry.cost
        return self.pricing.cost(entry.model, entry.input_tokens, entry.output_tokens)

    # -- public API --------------------------------------------------------------------

    def threshold_for(self, namespace: str | None = None) -> float:
        """The threshold a lookup in ``namespace`` uses when it does not pass its own.

        The closest match in :attr:`thresholds` wins: ``"acme/1a2b"`` (the client
        wrappers add such a hash) tries ``"acme/1a2b"``, then ``"acme"``, then falls
        back to :attr:`threshold`.
        """
        name = namespace or self.namespace
        while name:
            if name in self.thresholds:
                return self._validate_threshold(
                    self.thresholds[name], label=f"threshold for namespace {name!r}"
                )
            name = name.rpartition("/")[0]
        return self._validate_threshold(self.threshold)

    def lookup(
        self,
        prompt: str,
        *,
        model: str | None = None,
        namespace: str | None = None,
        threshold: float | None = None,
    ) -> CacheHit | None:
        """Find a cached answer for ``prompt``. Returns ``None`` on a miss.

        ``threshold`` overrides the namespace's threshold for this call only.
        """
        scope = self._scope(namespace, model)
        normalized = exact_key(prompt)
        threshold = self._validate_threshold(
            self.threshold_for(namespace) if threshold is None else threshold
        )

        now = time.time()
        nearest: tuple[CacheEntry, float] | None = None
        with self._lock:
            entry = self.store.find_exact(normalized, scope) if normalized else None
            if entry is not None and self._expired(entry, now):
                self.store.delete(entry.id)
                entry = None
            similarity, exact = 1.0, True
            if entry is None:
                exact = False
                vector = None
                while True:
                    vector = self._embed_one(prompt) if vector is None else vector
                    results = self.store.search(vector, scope, k=1)
                    if not results:
                        break
                    candidate, score = results[0]
                    if score < threshold:
                        if not self._expired(candidate, now):
                            nearest = candidate, score
                        break
                    if self._expired(candidate, now):
                        # Continue only when deletion made progress. A custom backend that
                        # cannot delete this row must not leave lookup spinning forever.
                        if self.store.delete(candidate.id):
                            continue
                        break
                    entry, similarity = candidate, score
                    nearest = candidate, score
                    break

        # The verifier may call an LLM, so it runs without holding the lock.
        if entry is not None and not exact and self.verifier is not None:
            if not self.verifier(prompt, entry, similarity):
                entry = None

        if self.borderline_log is not None and nearest is not None:
            self.borderline_log.record(
                BorderlineMatch(
                    prompt,
                    nearest[0].prompt,
                    nearest[1],
                    threshold,
                    served=entry is not None,
                    namespace=namespace or self.namespace,
                    model=model,
                )
            )

        with self._lock:
            if entry is None:
                self._stats.record_miss(model)
                self._after_op()
                return None

            saved = self.entry_cost(entry)
            self.store.record_hit(entry.id, now)
            self._stats.record_hit(
                model or entry.model, entry.input_tokens, entry.output_tokens, saved, exact
            )
            self._after_op()
            return CacheHit(entry.response, similarity, entry, exact=exact, cost_saved=saved)

    def get(self, prompt: str, default: Any = None, **kwargs: Any) -> Any:
        """Return the cached response for ``prompt``, or ``default`` on a miss."""
        hit = self.lookup(prompt, **kwargs)
        return default if hit is None else hit.response

    def set(
        self,
        prompt: str,
        response: Any,
        *,
        model: str | None = None,
        namespace: str | None = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> CacheEntry:
        """Store ``response`` as the answer to ``prompt``.

        ``input_tokens`` and ``output_tokens`` describe the original call; they are priced
        with :attr:`pricing` and credited as savings every time this entry is served.
        Pass ``cost`` (USD) instead to skip the price lookup.
        """
        normalized = exact_key(prompt)
        scope = self._scope(namespace, model)
        entry = CacheEntry(
            prompt=prompt,
            response=response,
            embedding=self._embed_one(prompt),
            scope=scope,
            normalized_prompt=normalized,
            model=model,
            input_tokens=int(input_tokens),
            output_tokens=int(output_tokens),
            cost=cost,
            metadata=dict(metadata or {}),
        )
        with self._lock:
            existing = self.store.find_exact(normalized, scope) if normalized else None
            # Persist the replacement before removing the current value. If serialization
            # or the backend write fails, the existing answer remains available.
            self.store.add(entry)
            if existing is not None:
                self.store.delete(existing.id)
            self._stats.record_write(model, self.entry_cost(entry))
            self._evict()
            self._after_op()
        return entry

    # -- call-through helpers ----------------------------------------------------------

    def _store_result(self, prompt: str, result: Any, **kwargs: Any) -> Any:
        if isinstance(result, LLMResult):
            self.set(
                prompt,
                result.response,
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
                cost=result.cost,
                **kwargs,
            )
            return result.response
        self.set(prompt, result, **kwargs)
        return result

    def get_or_call(
        self,
        prompt: str,
        fn: Callable[[], Any],
        *,
        model: str | None = None,
        namespace: str | None = None,
        threshold: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Any:
        """Return the cached answer, or call ``fn()``, cache what it returns and return it.

        ``fn`` may return the response directly or an :class:`LLMResult` with token usage.
        """
        hit = self.lookup(prompt, model=model, namespace=namespace, threshold=threshold)
        if hit is not None:
            return hit.response
        return self._store_result(prompt, fn(), model=model, namespace=namespace, metadata=metadata)

    async def aget_or_call(
        self,
        prompt: str,
        fn: Callable[[], Awaitable[Any]],
        *,
        model: str | None = None,
        namespace: str | None = None,
        threshold: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Any:
        """Async version of :meth:`get_or_call`; ``fn`` is awaited on a miss.

        Lookups and writes run in a worker thread, so an embedding API call or a
        verifier never blocks the event loop.
        """
        hit = await self.alookup(prompt, model=model, namespace=namespace, threshold=threshold)
        if hit is not None:
            return hit.response
        result = await fn()
        return await asyncio.to_thread(
            self._store_result, prompt, result, model=model, namespace=namespace, metadata=metadata
        )

    async def alookup(self, prompt: str, **kwargs: Any) -> CacheHit | None:
        """:meth:`lookup` without blocking the event loop."""
        return await asyncio.to_thread(functools.partial(self.lookup, prompt, **kwargs))

    async def aset(self, prompt: str, response: Any, **kwargs: Any) -> CacheEntry:
        """:meth:`set` without blocking the event loop."""
        return await asyncio.to_thread(functools.partial(self.set, prompt, response, **kwargs))

    def cached(
        self,
        func: F | None = None,
        *,
        model: str | None = None,
        namespace: str | None = None,
        threshold: float | None = None,
        key: Callable[..., str] | None = None,
    ) -> Any:
        """Decorator that serves a function's result from the cache.

        By default the prompt is the ``prompt`` keyword argument or the first positional
        argument; pass ``key=lambda *args, **kwargs: ...`` to build it yourself. Works on
        regular and ``async`` functions, which may return an :class:`LLMResult`.

        Example::

            @cache.cached(model="claude-opus-5-5")
            def ask(prompt: str) -> LLMResult: ...
        """

        def prompt_of(args: tuple, kwargs: dict) -> str:
            if key is not None:
                return key(*args, **kwargs)
            if "prompt" in kwargs:
                return kwargs["prompt"]
            if args and isinstance(args[0], str):
                return args[0]
            raise TypeError("cannot find the prompt; pass key= to cache.cached()")

        options = {"model": model, "namespace": namespace, "threshold": threshold}

        def decorate(fn: F) -> F:
            if inspect.iscoroutinefunction(fn):

                @functools.wraps(fn)
                async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                    prompt = prompt_of(args, kwargs)
                    return await self.aget_or_call(prompt, lambda: fn(*args, **kwargs), **options)

                return async_wrapper  # type: ignore[return-value]

            @functools.wraps(fn)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                prompt = prompt_of(args, kwargs)
                return self.get_or_call(prompt, lambda: fn(*args, **kwargs), **options)

            return wrapper  # type: ignore[return-value]

        return decorate(func) if func is not None else decorate

    # -- stats -------------------------------------------------------------------------

    @property
    def stats(self) -> CacheStats:
        """A snapshot of hit rate, tokens saved and money saved."""
        return self._stats.snapshot()

    def reset_stats(self) -> None:
        self._stats.reset()
        self.flush_stats()

    def flush_stats(self) -> None:
        """Write stats to the store now (a no-op for in-memory stores)."""
        with self._lock:
            self.store.save_stats(self._stats.snapshot().to_dict())
            self._ops_since_flush = 0

    def prune_expired(self) -> int:
        """Delete every entry older than ``ttl``. Returns how many were removed."""
        if self.ttl is None:
            return 0
        now = time.time()
        with self._lock:
            stale = [e.id for e in self.store.entries() if self._expired(e, now)]
            for entry_id in stale:
                self.store.delete(entry_id)
        return len(stale)

    def delete(self, entry_id: str) -> bool:
        return self.store.delete(entry_id)

    def clear(self, namespace: str | None = None) -> int:
        """Remove all entries, or only those in ``namespace`` (every model)."""
        if namespace is None:
            return self.store.clear()
        scopes = {e.scope for e in self.store.entries() if in_namespace(e.scope, namespace)}
        return sum(self.store.clear(s) for s in scopes)

    def __len__(self) -> int:
        return len(self.store)

    def __contains__(self, prompt: str) -> bool:
        scope = self._scope(None, None)
        return self.store.find_exact(exact_key(prompt), scope) is not None

    def close(self) -> None:
        self.flush_stats()
        self.store.close()

    def __enter__(self) -> SemanticCache:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
