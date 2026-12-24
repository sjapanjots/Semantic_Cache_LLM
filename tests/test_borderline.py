import csv
import os
import stat
import sys
import threading

import pytest
from test_integrations import fake_openai, user

from semcache import BorderlineLog, BorderlineMatch, SemanticCache, calibrate, load_pairs
from semcache.borderline import COLUMNS, escape_cell, unescape_cell
from semcache.integrations import wrap_openai

SAVED = "Hotel in Rome for two"
ASKED = "Hotel in Rome for two and a baby"  # similarity 0.85 with the default embedder


@pytest.fixture
def path(tmp_path):
    return tmp_path / "borderline.csv"


def rows(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def label(path, labels):
    """Fill in the ``same`` column, as a person would in a spreadsheet."""
    data = rows(path)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, COLUMNS)
        writer.writeheader()
        for row, same in zip(data, labels, strict=True):
            writer.writerow({**row, "same": same})


def cache_with(path, *, margin=0.1, **kwargs):
    cache = SemanticCache(borderline_log=BorderlineLog(path, margin=margin), **kwargs)
    cache.set(SAVED, "a double room")
    return cache


def match(prompt="new", saved="old", similarity=0.8, threshold=0.8, namespace="default"):
    return BorderlineMatch(prompt, saved, similarity, threshold, True, namespace)


@pytest.mark.parametrize(("threshold", "served"), [(0.8, "yes"), (0.9, "no")])
def test_logs_both_sides_of_the_threshold(path, threshold, served):
    cache = cache_with(path, threshold=threshold)
    assert (cache.get(ASKED) is not None) == (served == "yes")
    (row,) = rows(path)
    assert (row["a"], row["b"], row["same"]) == (ASKED, SAVED, "")
    assert row["served"] == served
    assert float(row["similarity"]) == pytest.approx(0.845, abs=0.001)
    assert float(row["threshold"]) == threshold
    assert row["namespace"] == "default"


@pytest.mark.parametrize("threshold", [0.6, 0.99])
def test_ignores_matches_far_from_the_threshold(path, threshold):
    cache_with(path, threshold=threshold).get(ASKED)
    assert not path.exists()


def test_ignores_exact_matches_and_empty_caches(path):
    cache = cache_with(path, margin=1.0)
    cache.get(SAVED)
    cache.get("anything", namespace="empty")
    assert not path.exists()


def test_ignores_expired_entries(path, monkeypatch):
    cache = cache_with(path, threshold=0.9, ttl=60)
    now = __import__("time").time()
    monkeypatch.setattr("semcache.cache.time.time", lambda: now + 120)
    assert cache.get(ASKED) is None
    assert not path.exists()


def test_uses_the_namespace_threshold(path):
    cache = SemanticCache(
        threshold=0.5, thresholds={"acme": 0.9}, borderline_log=BorderlineLog(path)
    )
    for tenant in ("acme", "other"):
        cache.set(SAVED, "a double room", namespace=tenant)
        cache.get(ASKED, namespace=tenant)
    (row,) = rows(path)
    assert (row["namespace"], float(row["threshold"])) == ("acme", 0.9)


def test_rejected_by_the_verifier_is_logged_as_not_served(path):
    cache = cache_with(path, threshold=0.8, verifier=lambda *_: False)
    assert cache.get(ASKED) is None
    assert rows(path)[0]["served"] == "no"


def test_each_pair_is_logged_once_even_after_a_restart(path):
    for _ in range(2):
        cache = cache_with(path, threshold=0.8)
        cache.get(ASKED)
        cache.get(ASKED)
    assert len(rows(path)) == 1
    assert len(cache.borderline_log) == 1


def test_max_rows_counts_existing_rows(path):
    log = BorderlineLog(path, max_rows=2)
    assert [log.record(match(prompt=str(i))) for i in range(3)] == [True, True, False]
    assert not BorderlineLog(path, max_rows=2).record(match(prompt="later"))
    assert len(rows(path)) == 2


def test_label_then_calibrate(path):
    cache = cache_with(path, threshold=0.8)
    cache.get(ASKED)
    cache.set("How do I reverse a list in Python?", "use reversed()")
    cache.get("how do i reverse a python list")
    assert len(rows(path)) == 2
    label(path, ["no", ""])
    (pair,) = load_pairs(path)  # the row without a label is skipped, not "different"
    assert (pair.a, pair.b, pair.same) == (ASKED, SAVED, False)

    label(path, ["no", "yes"])
    pairs = load_pairs(path)
    assert [p.same for p in pairs] == [False, True]
    result = calibrate(cache.embedder, pairs)
    logged = [float(row["similarity"]) for row in rows(path)]
    assert result.scores == pytest.approx(logged, abs=1e-3)  # same scores the cache used


def test_load_one_namespace_including_wrapper_requests(path):
    cache = SemanticCache(threshold=0.8, borderline_log=BorderlineLog(path))
    for tenant in ("acme", "acme-other"):
        raw, _ = fake_openai()
        client = wrap_openai(raw, cache, namespace=tenant)
        for text in (SAVED, ASKED):
            client.chat.completions.create(model="gpt-test", messages=[user(text)])
    label(path, ["no", "yes"])
    assert [p.same for p in load_pairs(path, namespace="acme")] == [False]
    assert [p.same for p in load_pairs(path, namespace="acme-other")] == [True]
    assert load_pairs(path, namespace="nobody") == []


def test_namespace_needs_a_borderline_log(tmp_path):
    plain = tmp_path / "pairs.csv"
    plain.write_text("a,b,same\nx,y,1\n")
    with pytest.raises(ValueError, match="no namespace column"):
        load_pairs(plain, namespace="acme")


AWKWARD = ["=HYPERLINK(1)", "+1", "-2", "@x", "'=1", "''=1", "'quoted'", 'a,"b"\nc', "नमस्ते 🙂"]


@pytest.mark.parametrize("text", AWKWARD)
def test_awkward_text_survives_and_never_starts_a_formula(path, text):
    assert unescape_cell(escape_cell(text)) == text
    log = BorderlineLog(path)
    log.record(match(prompt=text, saved=text))
    (row,) = rows(path)
    assert row["a"][0] not in "=+-@\t\r"
    label(path, ["yes"])
    (pair,) = load_pairs(path)
    assert (pair.a, pair.b) == (text, text)
    assert not BorderlineLog(path).record(match(prompt=text, saved=text))


def test_file_saved_by_excel_with_a_bom_loads(path):
    BorderlineLog(path).record(match())
    label(path, ["yes"])
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
    assert len(load_pairs(path)) == 1
    assert len(BorderlineLog(path)) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
def test_file_is_private(path):
    BorderlineLog(path).record(match())
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600


def test_unwritable_file_warns_once_and_lookups_still_work(tmp_path):
    cache = cache_with(tmp_path / "missing" / "log.csv", threshold=0.8)
    with pytest.warns(UserWarning, match="cannot write borderline log") as caught:
        assert cache.get(ASKED) == "a double room"
        assert cache.get(ASKED) == "a double room"
    assert len(caught) == 1


def test_refuses_to_append_to_another_file(path):
    path.write_text("name,email\n")
    with pytest.raises(ValueError, match="not a borderline log"):
        BorderlineLog(path)


@pytest.mark.parametrize("kwargs", [{"margin": 0}, {"margin": 1.1}, {"max_rows": 0}])
def test_invalid_arguments(path, kwargs):
    with pytest.raises(ValueError):
        BorderlineLog(path, **kwargs)


def test_threads_write_whole_rows(path):
    log = BorderlineLog(path)
    threads = [
        threading.Thread(target=lambda n=n: [log.record(match(f"{n}-{i}")) for i in range(50)])
        for n in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len({r["a"] for r in rows(path)}) == len(log) == 200
