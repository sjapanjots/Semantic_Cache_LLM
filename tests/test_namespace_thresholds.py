import asyncio

import pytest
from test_integrations import fake_openai, user

from semcache import SemanticCache
from semcache.integrations import wrap_openai

SAVED = "Hotel in Rome for two"
ASKED = "Hotel in Rome for two and a baby"  # similarity 0.85 with the default embedder


def filled(**kwargs):
    cache = SemanticCache(**kwargs)
    for tenant in ("strict", "relaxed"):
        cache.set(SAVED, "a double room", namespace=tenant)
    return cache


def test_each_namespace_uses_its_own_threshold():
    cache = filled(threshold=0.7, thresholds={"strict": 0.95})
    assert cache.get(ASKED, namespace="strict") is None
    assert cache.get(ASKED, namespace="relaxed") == "a double room"


def test_namespace_threshold_can_be_looser_than_the_default():
    cache = filled(threshold=0.95, thresholds={"relaxed": 0.7})
    assert cache.get(ASKED, namespace="strict") is None
    assert cache.get(ASKED, namespace="relaxed") == "a double room"


def test_call_threshold_wins():
    cache = filled(threshold=0.7, thresholds={"strict": 0.95})
    assert cache.get(ASKED, namespace="strict", threshold=0.7) == "a double room"
    assert cache.get(ASKED, namespace="relaxed", threshold=0.95) is None


def test_exact_matches_ignore_the_threshold():
    cache = filled(thresholds={"strict": 1.0})
    assert cache.lookup(SAVED, namespace="strict").exact


def test_applies_to_the_cache_default_namespace():
    cache = SemanticCache(threshold=0.7, thresholds={"acme": 0.95}, namespace="acme")
    cache.set(SAVED, "a double room")
    assert cache.threshold_for() == 0.95
    assert cache.get(ASKED) is None


def test_threshold_for_uses_the_closest_parent():
    cache = SemanticCache(threshold=0.7, thresholds={"acme": 0.9, "acme/bookings": 0.95})
    assert cache.threshold_for("acme") == 0.9
    assert cache.threshold_for("acme/1a2b") == 0.9
    assert cache.threshold_for("acme/bookings/1a2b") == 0.95
    assert cache.threshold_for("acme-other") == 0.7
    assert cache.threshold_for("acm") == 0.7
    assert cache.threshold_for("other/acme") == 0.7


def test_can_be_changed_while_running():
    given = {"strict": 0.95}
    cache = filled(threshold=0.7, thresholds=given)
    cache.thresholds["relaxed"] = 0.95
    assert cache.get(ASKED, namespace="relaxed") is None
    del cache.thresholds["strict"]
    assert cache.get(ASKED, namespace="strict") == "a double room"
    assert given == {"strict": 0.95}  # the caller's mapping is left alone


@pytest.mark.parametrize("bad", [0, -0.1, 1.01, float("nan")])
def test_invalid_threshold_names_the_namespace(bad):
    with pytest.raises(ValueError, match="'acme'"):
        SemanticCache(thresholds={"acme": bad})


def test_client_wrapper_uses_its_namespace_threshold():
    cache = SemanticCache(threshold=0.7, thresholds={"strict": 0.95})
    calls = {}
    for tenant in ("strict", "relaxed"):
        raw, create = fake_openai()
        client = wrap_openai(raw, cache, namespace=tenant)
        for text in (SAVED, ASKED):
            client.chat.completions.create(model="gpt-test", messages=[user(text)])
        calls[tenant] = len(create.calls)
    assert calls == {"strict": 2, "relaxed": 1}


def test_decorator_and_async_use_the_namespace_threshold():
    cache = filled(threshold=0.7, thresholds={"strict": 0.95})
    ask = cache.cached(lambda prompt: "fresh", namespace="strict")
    assert ask(ASKED) == "fresh"

    async def fresh():
        return "fresh"

    assert asyncio.run(cache.aget_or_call(ASKED, fresh, namespace="relaxed")) == "a double room"
