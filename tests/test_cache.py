import pytest

from semcache import InMemoryStore, SemanticCache


@pytest.fixture
def cache():
    return SemanticCache()


def test_miss_then_hit_exact(cache):
    assert cache.get("What is the capital of France?") is None
    cache.set("What is the capital of France?", "Paris")
    hit = cache.lookup("what is the capital of france")
    assert hit is not None and hit.exact and hit.response == "Paris"


def test_semantic_hit(cache):
    cache.set("How do I reverse a list in Python?", "Use reversed() or list[::-1]")
    hit = cache.lookup("python: how to reverse a list")
    assert hit is not None
    assert not hit.exact
    assert hit.similarity >= cache.threshold


def test_unrelated_prompt_misses(cache):
    cache.set("How do I reverse a list in Python?", "list[::-1]")
    assert cache.get("What is the best pizza topping?") is None


def test_default_threshold_comes_from_embedder(cache):
    assert cache.threshold == 0.7


def test_per_call_threshold_override(cache):
    cache.set("How do I reverse a list in Python?", "list[::-1]")
    assert cache.lookup("python: how to reverse a list", threshold=0.999) is None


def test_models_and_namespaces_are_isolated(cache):
    cache.set("hello there", "from gpt", model="model-a")
    assert cache.get("hello there", model="model-b") is None
    assert cache.get("hello there", model="model-a") == "from gpt"
    cache.set("hello there", "team b", namespace="b")
    assert cache.get("hello there") is None
    assert cache.get("hello there", namespace="b") == "team b"


def test_set_overwrites_same_prompt(cache):
    cache.set("Q?", "old")
    cache.set("q", "new")
    assert len(cache) == 1
    assert cache.get("Q") == "new"


def test_hits_are_recorded(cache):
    entry = cache.set("What is the capital of France?", "Paris")
    cache.get("What is the capital of France?")
    cache.get("what is the capital of france?")
    assert cache.store.get(entry.id).hits == 2


def test_clear_namespace(cache):
    cache.set("one", "1", namespace="a")
    cache.set("two", "2", namespace="a", model="m")
    cache.set("three", "3", namespace="b")
    assert cache.clear("a") == 2
    assert len(cache) == 1
    assert cache.clear() == 1


def test_contains_and_delete(cache):
    entry = cache.set("ping", "pong")
    assert "ping" in cache
    assert cache.delete(entry.id)
    assert "ping" not in cache


def test_invalid_threshold():
    with pytest.raises(ValueError):
        SemanticCache(threshold=0)


def test_store_search_orders_by_similarity():
    cache = SemanticCache(store=InMemoryStore())
    cache.set("reverse a python list", "a")
    cache.set("sort a python list", "b")
    cache.set("bake sourdough bread", "c")
    q = cache.embedder.embed(["how to reverse a list in python"])[0]
    results = cache.store.search(q, "default::*", k=3)
    assert [e.response for e, _ in results][0] == "a"
    assert results[0][1] >= results[1][1] >= results[2][1]


def test_questions_differing_only_in_symbols_are_different(cache):
    cache.set("What is 2+2?", "4")
    cache.set("What is 2-2?", "0")
    assert len(cache) == 2
    assert cache.get("What is 2+2?") == "4"
    assert cache.get("what is 2-2") == "0"
    assert cache.get("What is 2*2?") is None


def test_comparison_operators_are_not_merged(cache):
    cache.set("Is x > 5 here?", "yes")
    assert cache.get("Is x < 5 here?") is None
    assert cache.get("is x > 5 here") == "yes"


def test_clear_namespace_includes_wrapper_namespaces(cache):
    from semcache.cache import in_namespace

    cache.set("a", "1", namespace="anthropic/1a2b")
    cache.set("b", "2", namespace="anthropic")
    cache.set("c", "3", namespace="anthropic-other")
    assert cache.clear("anthropic") == 2
    assert len(cache) == 1
    assert in_namespace("anthropic/1a2b::m", "anthropic")
    assert not in_namespace("anthropic-other::*", "anthropic")


def test_readme_hotel_example_scores():
    """The README quotes these numbers; keep them true."""
    cache = SemanticCache()
    cache.set("Hotel in Rome for two", "a double room")
    asked = "Hotel in Rome for two and a baby"
    hit = cache.lookup(asked)
    assert hit is not None and round(hit.similarity, 2) == 0.85
    assert cache.threshold == 0.7
    assert cache.lookup(asked, threshold=0.95) is None


@pytest.mark.parametrize(
    "bad_threshold",
    [0, -0.1, 1.01, float("nan"), float("inf"), float("-inf"), True],
)
def test_lookup_rejects_invalid_threshold_overrides(cache, bad_threshold):
    with pytest.raises(ValueError, match="threshold"):
        cache.lookup("a prompt", threshold=bad_threshold)


@pytest.mark.parametrize("bad_threshold", [0, -0.1, 1.01, float("nan"), float("inf"), None])
def test_lookup_revalidates_mutated_namespace_thresholds(cache, bad_threshold):
    cache.thresholds["tenant"] = bad_threshold
    with pytest.raises(ValueError, match="tenant"):
        cache.lookup("a prompt", namespace="tenant")


def test_lookup_revalidates_mutated_default_threshold(cache):
    cache.threshold = float("nan")
    with pytest.raises(ValueError, match="threshold"):
        cache.lookup("a prompt", namespace="unconfigured-tenant")


class FirstEntrySearchStore(InMemoryStore):
    """Return entries in insertion order to exercise expired-neighbor skipping."""

    def search(self, vector, scope, k=1):
        entries = list(self.entries(scope))
        return [(entries[0], 1.0)] if entries else []


def test_lookup_skips_more_than_eight_expired_neighbors(monkeypatch):
    store = FirstEntrySearchStore()
    cache = SemanticCache(store=store, ttl=10)
    expired = [cache.set(f"expired prompt {i}", f"expired {i}") for i in range(9)]
    valid = cache.set("the valid cached prompt", "valid response")
    for entry in expired:
        entry.created_at = 0.0
    valid.created_at = 95.0
    monkeypatch.setattr("semcache.cache.time.time", lambda: 100.0)

    hit = cache.lookup("a different query")

    assert hit is not None
    assert hit.response == "valid response"
    assert len(cache) == 1
