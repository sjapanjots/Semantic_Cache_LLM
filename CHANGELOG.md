# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed
- Include `extra_body` in wrapped-client request context hashes.
- Validate effective similarity thresholds on every lookup.
- Preserve existing cache entries when replacement writes fail.
- Include `word_weight` in the hashing embedder identity (identity version v3).
- Continue past any number of expired nearest neighbors without an arbitrary eight-entry limit.

### Compatibility
- Hashing embedder identity changed to v3 because v2 did not encode `word_weight`; persistent caches using the old identity must be rebuilt to avoid mixing incompatible vectors.

## [0.5.0] - 2026-12-24

### Added
- A separate similarity threshold for each namespace, such as one per tenant:
  `SemanticCache(thresholds={"acme": 0.93})`. It also applies to the client wrappers.
  `cache.threshold_for(namespace)` shows which threshold applies. A `threshold` passed
  to a single call still wins. Suggested by [@ela_euk](https://x.com/ela_euk).
- `BorderlineLog`: record matches that land close to the threshold, on both sides, in a
  CSV file with `SemanticCache(borderline_log=BorderlineLog("borderline.csv"))`. Label
  the rows and pass them to `calibrate` to tune the threshold from real traffic. Off by
  default, because the file contains users' questions. Suggested by
  [@ela_euk](https://x.com/ela_euk).
- `load_pairs` reads these files, skips rows without a label, and takes `namespace=` to
  tune one tenant.

## [0.4.2] - 2026-12-22

### Changed
- The GitHub repository was renamed to `sjapanjots/Semcacher`; all links updated.
- README: a clearer example of near-identical questions with different answers, suggested
  by Marco Andre Naves.

## [0.4.1] - 2026-12-19

### Changed
- New logo and icon: a cream script "semcacher" wordmark on a black background.

### Fixed
- PyPI metadata: the license is now the SPDX expression `Apache-2.0` instead of the
  full license text, the author and maintainer now include an email, and a `Source`
  link was added, so package indexes and stats sites show the author and license.

## [0.4.0] - 2026-11-18

### Added
- OpenAI Responses API: `wrap_openai` now also caches `client.responses.create`, sync
  and async (`semcache.responses`). The `input` text or last user message is matched by
  meaning; `instructions`, earlier input items, images and files, `tools`,
  `previous_response_id` and `conversation` must match exactly. Only `completed`
  responses are stored. Responses are cached separately from chat completions, under
  `<namespace>/responses`.
- Streaming for the Responses API: `responses.create(stream=True)` is cached, sync and
  async. A miss passes the stream through unchanged and stores the finished response
  from the final `response.completed` event (incomplete, failed and error streams are
  not stored); a hit replays it as the SDK's own stream events. Streamed and
  non-streamed requests share entries.

## [0.3.0] - 2026-11-18

### Added
- `PostgresStore` (`semcache.postgres_store`, `pip install "semcacher[postgres]"`): keep
  the cache in PostgreSQL with the pgvector extension, so every server shares answers
  and stats and the similarity search runs in the database. Exact search by default;
  `index="hnsw"` adds a pgvector HNSW index for very large tables, with an exact
  fallback when the approximate search misses a namespace. Tables are created on the
  first write; `table=` keeps several caches apart; stats from all servers add up.

## [0.2.0] - 2026-11-18

### Added
- `semcache.verifier`: `LLMVerifier` asks a cheap LLM whether a semantic match's saved
  answer really answers the new question, and turns the hit into a miss if not. Pass it
  as `SemanticCache(verifier=...)`. Includes `anthropic_judge` (Claude Haiku 5.5 at low
  effort by default) and `openai_judge`, `verify_below` to skip close matches,
  remembered decisions, a safe `on_error` default, and `verifier.stats`.
- `semcache.metrics`: export cache stats to monitoring. `PrometheusCollector` for
  `prometheus_client` (`[prometheus]` extra), `prometheus_text()` for any web framework
  with no extra packages, and `register_opentelemetry()` (`[otel]` extra). Covers
  lookups, exact/semantic hits, misses, tokens and money saved and spent, hit ratio,
  entries, and per-model breakdowns.
- Vector indexes (`semcache.index`): `index="hnsw"` on `SemanticCache`,
  `InMemoryStore` or `SQLiteStore` uses an HNSW graph (`pip install "semcacher[hnsw]"`)
  for fast lookups in very large caches: 0.30 ms instead of 1.35 ms at 100,000
  entries, finding the closest entry 99.7% of the time. `ExactIndex` stays the
  default; any object with `add`/`remove`/`search` can be plugged in. SQLite caches
  rebuild their index in bulk when they open.
- Streaming in the client wrappers (`semcache.streaming`): `stream=True` requests to
  `wrap_anthropic` and `wrap_openai`, sync and async, are now cached. A miss passes the
  provider's stream through unchanged and saves the response once it completes; a hit
  replays it as the provider's own stream events. Streamed and non-streamed requests
  share entries. Supports text, tool use, thinking and citations (Anthropic) and
  content, refusals and tool calls (OpenAI).

### Changed
- **License: Apache License 2.0** (was MIT), with a `NOTICE` file. Anyone sharing a
  modified version must keep the notices and state which files they changed; the
  license also includes a patent grant. Versions up to and including 0.1.0 remain
  available under the MIT License.
- The project is branded **semcacher**, matching `pip install semcacher`; the import
  name is still `semcache`.
- **Upgrade note:** the built-in matcher is now named `hashing-v2-...`. A SQLite or
  Redis cache built with 0.1.0's default matcher is refused with
  `EmbedderMismatchError` instead of mixing incompatible vectors; clear it once with
  `semcache clear --db <file>` (or `cache.clear()`).

### Fixed
- **Wrong answers from the exact-match path:** prompts that differed only in symbols
  were treated as the same question ("What is 2+2?" and "What is 2-2?", "x > 5" and
  "x < 5"), so `set()` overwrote one with the other and `get()` returned the wrong
  answer. Exact matching now ignores only case, spacing, Unicode form and trailing
  `?`/`!`/`.` (new `exact_key()`).
- **Wrong answers from the built-in matcher:** `HashingEmbedder` dropped one-letter
  words and operators and gave numbers little weight, so "read a file in C" and
  "in R" scored 1.0. It now keeps them and weighs them up; on the bundled sample
  pairs the default threshold gives no wrong hits and finds more rewordings.
- **Wrong answers from the client wrappers:** images and other non-text parts of the
  last message were ignored, so two different images with the same question shared
  an answer. They are now part of the match.
- Price fallback priced other models by prefix (`gpt-x-mini` at `gpt-x` prices). Only
  snapshot ids (`-2024-08-06`, `-20240806`, `@...`, `:...`, `-latest`) fall back now.
- The async API (`aget_or_call`, async `@cached`, async OpenAI/Anthropic clients)
  blocked the event loop while embedding or verifying; that work now runs in a thread.
  New `alookup()` and `aset()`.
- `cache.clear(namespace)` and `semcache clear --namespace` missed entries created by
  the client wrappers.
- A full cache (`max_entries`) scanned the whole store on every write; it now evicts
  the least recently used tenth at once.
- Exact search rebuilt its whole matrix after every write, so alternating writes and
  lookups slowed down with cache size (61 ms per write + lookup at 50,000 entries,
  now 1.8 ms).

## [0.1.0] - 2026-11-09

### Added
- First release on PyPI: `pip install semcacher` (import name `semcache`).
- Supports Python 3.10 and later.
- `SemanticCache` with exact-match fast path and cosine-similarity lookup.
- Embedders: dependency-free `HashingEmbedder`, `SentenceTransformerEmbedder`,
  `OpenAIEmbedder`, and `CallableEmbedder` for anything else.
- `InMemoryStore` and persistent `SQLiteStore`.
- `RedisStore` (`pip install "semcacher[redis]"`): keep the cache in Redis so several
  processes or servers share answers and stats. Works with any Redis-compatible
  server; stats from all processes add up instead of overwriting each other.
- Namespace and model isolation, TTL expiry, LRU `max_entries` limit.
- Stats: hit rate, exact vs semantic hits, tokens saved, money saved and spent,
  per-model breakdown; persisted with `SQLiteStore`.
- `PriceBook` with bundled Claude list prices and custom prices.
- `get_or_call`, `aget_or_call` and the `@cache.cached` decorator (sync and async).
- `wrap_openai` and `wrap_anthropic` drop-in client wrappers.
- `semcache` CLI: `stats`, `list`, `clear`, `prune`, `prices`.
- `semcache.tuning`: `calibrate()` recommends a similarity threshold from labelled
  prompt pairs, and `load_pairs()` reads them from CSV.
