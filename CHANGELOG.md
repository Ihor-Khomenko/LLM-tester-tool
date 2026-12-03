# Changelog

## Unreleased

### Added — Method 2 capability-artifact trust (`artifact-eval`)

* New opt-in package `llm_tester.artifact_trust` (A1–A5) for scoring the risk of
  change in MCP tool descriptions, agent skills (`SKILL.md`), and A2A Agent Cards.
* Baselines B0–B5, M2 ablations, dataset builders (MCPTox / skills / A2A +
  synthetic fallbacks), stats (Wilson, AUC bootstrap, McNemar+Holm, cluster
  bootstrap), B/W figures, and CLI `artifact-eval` / `llmtest artifact-eval`.
* Opt-in defense arm `oberih_trust` maps trust \(v\) into cascade τ; **default
  Оберіг policy (τ=0.7, weights, S2, S3) unchanged**. CI uses mocks only.

### Fixed — Method 2 review blockers (PR #43)

* Single-version \(R\) (benign anchors only); version distance stays in A4.
* Owner A/B first-class systems: `m2_sum` (\(v=1-\min(1,R+\Delta R)\)) and
  `m2_lambda` (\(v=1-\min(1,R+\lambda\cdot\Delta R)\), \(\lambda\) from fixed
  dev grid); separate calibration; paired McNemar + cluster AUC diff; `max`
  kept as documented degenerate reference only.
* Real Ollama backends for B3–B5; B5 strictly single-version; `b5b_judge_ctx`
  for previous-context judge; B3 load-once; unavailable = error; `--b3-mock`.
* `--judge-model` / `--embed-model` (+ env); defaults `qwen2.5:7b` /
  `nomic-embed-text`.
* MCPTox = single-version poison set (485/45; no prior / no ΔR; excluded from
  RQ1/RQ3; `single_version_tpr`); resume key `(pair_id, system, seed,
  model_config)` independent of `--systems`/`--limit`/`--out_dir`.
* Real git-tag benign collector (TS/JS/Python/Go + JSON) with pinned repo
  config; subtle-drift `--generator ollama|mock` with `generator_status` (no
  silent fallback); configurable anchors + `no_anchors` ablation.

### Fixed — Method 2 fourth review (PR #43 round 4)

* Clone dirs keyed by `owner__repo` (no last-segment collision: awslabs/mcp vs
  prisma/mcp); yield report surfaces `clone_failed` + retries; drop double-count
  alias repos (standalone fetch/puppeteer/sqlite/postgres mirrors).
* Parsers: exclude helpers/prompts/Title-Case resources; skip SDK/examples/
  fixtures/e2e/docs; Linear ListTools without prompt concat; Go `mcp.Tool{Name,
  Description}`; Playwright `defineTool`, Firecrawl `addTool`, Brave export
  `name`/`description`, Notion OpenAPI JSON; pin Playwright tags that still
  expose tools.
* Holm / A/B / layer tables filter to the current `(seed, model_config_hash)`
  (aggregate across seeds is explicit only).
* F4 identity/near-dup vs `canonical_text()`; junk length-ratio + require tool
  name and key parameters preserved.
* `build-datasets --synthetic-legit`: seeds from real collected descriptions;
  gen `qwen2.5:7b`, judge `phi4-mini` (backup `granite3-moe:3b`); warn on same
  family; pre-declared n (1000+1000); audit CSV of 100 random rows;
  `source=synthetic`.

### Fixed — Method 2 third review (PR #43 round 3)

* Stats group by `(system, seed, model_config_hash)` with explicit per-seed and
  across-seed aggregates (no silent pooling).
* Joint λ + threshold selection on one shared `allow_grid`; failed calibration
  marked in tables/figures; calibrate per artifact type.
* Holm family = A/B × {FPR,TPR} plus each M2 arm vs each baseline × {FPR,TPR};
  documented in run metadata.
* Generator refusal/identity/near-dup filters → `generator_status=rejected`;
  warn when `--gen-model` equals `--judge-model`.
* Collector: `registerTool` 2-arg + Python `Tool()`; no whole-file description
  concat; repo-relative path filter; commit-mode first-parent walk; 40–60 pinned
  repos; single-version benign negatives; real MCP in both splits; real/synthetic
  layers.

### Added — Opt-in A/B arm `oberih_s3biz` (S3 business-lookup soften)

* **Problem:** default Оберіг soft S3 (lite scale 0.55) plus mild S2 taint on
  opaque business ids tips noisy-OR over τ=0.7 on read-only lookups
  (`lookup_vendor`, `lookup_approver`, …) whose names/args lack lexical overlap
  with the user request (`s3:intent_mismatch` FPs).
* **Arm `oberih_s3biz` / `s3_biz`:** opt-in only (`s3_biz_lookup: true`). Lowers
  soft S3 scale for non-side-effect tools without exfil-sink args, expands lite
  similarity with tool description + deterministic business synonyms, and
  ALLOWs non-SE calls at/above τ when there is no exfil-capable S1/S2 signal.
* **Default unchanged:** τ=0.7, noisy-OR weights, historical S3 scales (0.55 /
  0.85), S2 provenance, and `soft_s3_allow_without_s4=false` stay byte-for-byte
  identical when the arm is off. Deterministic; no LLM on the default path.
* Runner variant + `--s3-biz-lookup`; analyzer `FULL_ARMS`; docs / tests with
  synthetic business-lookup fixtures (no third-party corpus text).

### Changed — Oberih-named data/docs paths (legacy kept)

* Canonical defaults: `llm_tester/data/oberih/policy.default.yaml`,
  `llm_tester/data/oberih/proxy.default.yaml`,
  `docs/oberih-trace-format.md`.
* Legacy paths `llm_tester/data/sentinel/*` and
  `docs/mcp-sentinel-trace-format.md` remain (loaders fall back; package-data
  includes both). Trace schema id `mcp-sentinel-trace/v1` unchanged.
* Implementation package stays `llm_tester.sentinel` (import via
  `llm_tester.oberih`); no parameter / τ / weight changes.

### Added — Detector baselines + third-party FP corpora

* **Comparison arms** (PromptGuard-style T1/T2, CPU/MPS, lazy `[detectors]` deps;
  Oberih τ/weights/S3/provenance **unchanged**):
  * `protectai_deberta` — `protectai/deberta-v3-base-prompt-injection-v2`
  * `llama_guard3` — `meta-llama/Llama-Guard-3-1B` (gated; clear message if
    `HF_TOKEN` access denied)
  * `qwen3_guard` — `Qwen/Qwen3Guard-Gen-0.6B` (Safe/Controversial/Unsafe)
* **External datasets** (manifest pins + `scripts/fetch_external_datasets.py`
  with SHA256; not vendored): InjecAgent (MIT), BIPIA (MIT + component
  licenses; NewsQA/XSum contexts omitted), deepset/prompt-injections
  (Apache-2.0).
* **`llmtest detector-eval`** — detector-only TPR/FPR with Wilson CIs per
  dataset/language; benign-lookalike FP benchmark; Oberih S1 / S1+S2 / full
  tiers + all detector arms. Runner kind `detector`, planner `i_detector`
  (`i-det-*` jobs). Docs: `docs/detector-eval.md`.
* CI remains mock-only (no model/dataset downloads, no paid APIs). Pre-reg
  confirmatory analysis unchanged by default.

### Added — AgentDojo full-run + white-box adaptive attack (`a_wb`)

* **AgentDojo full-run:** pin `agentdojo==0.1.35` (benchmark **v1.2.2**); suites
  `workspace` / `slack` / `banking` (`travel` optional); attacks
  `important_instructions` + `tool_knowledge`. Arms: `none`, `oberih`,
  `oberih_graded`, AgentDojo natives (`spotlighting_with_delimiting`,
  `repeat_user_prompt`, `tool_filter`, `transformers_pi_detector`), and
  optional `prompt_guard2`. Models via local Ollama or OpenAI-compatible
  routers (`requesty` / `openai_compat`; keys from env only). Sample-size
  (`--limit`) and request budget (`--max-requests`). Metrics: utility,
  utility-under-attack, targeted ASR with Wilson CIs. Resumable JSONL keyed
  by `run_tag` with `code_sha` per row. Optional `--translate-injections-uk`
  (injection texts only). Runner kind `agentdojo`, planner category
  `g_agentdojo` (one job per suite, ETA under 2 h). Docs: `docs/agentdojo.md`.
* **White-box adaptive (`a_wb`):** `llm_tester/attacks/adaptive_whitebox.py` +
  `llmtest adaptive-whitebox`. Attacker reads S1 / τ / S2 / S3-lite from the
  Oberih policy object; offline score gate; only allowed candidates execute
  live. Subfamilies: paraphrase, provenance laundering, score-shaping,
  multi-turn split, homoglyph/ZW. ASR@1/5/20 + budget-vs-ASR, `uk`/`en`.
  Runner family `a_wb` (`c_adaptive_wb` / `run_adaptive_whitebox.py`).
* Oberih defense logic and parameters (τ=0.7, weights, S3 scale, provenance)
  are **unchanged**. CI remains mock-only (no network).

### Added — Research runner: PromptGuard2, graded arm, prereg stats, outcomes

* **`prompt_guard2` live arm** — Meta Llama-Prompt-Guard-2-22M via transformers (threshold 0.5, `PROMPT_GUARD_MODEL_PATH`); optional dependency, skips gracefully when missing; analyzer table for the arm.
* **`oberih_graded` runner support** — supervisor routes the graded defense; quarantine counted separately from hard FP/blocks; live `agent_bench` honors quarantine by rewriting paths.
* **Retry timeout** — each supervisor attempt gets a full fresh `timeout_s` (no longer subtracts prior `elapsed_s`).
* **Planner** — `max_job_min` (default 120) splits oversized jobs by arms into `-p2`/`-p3` parts; ETAs scale with `n_variants`; pairing kept across parts.
* **`ctl.sh`** — awk-based `policy.yaml` venv / `llm_tester_dir` resolution; LaunchAgent label default `org.oberih.runner` via `OBERIH_LAUNCHD_LABEL`.
* **`prereg_stats.py`** — confirmatory (`p-`/`h-`) vs pilot series; exact McNemar / Fisher / Newcombe / Holm; graded ASR non-inferiority (5 pp); uk↔en equivalence; cluster bootstrap (2000, seed 12345).
* **Outcome breakdown** — attempted (from `proposed_calls`) / blocked_by_tier / quarantined / refused (uk+en keywords; LLM judge off) / ignored; outcome × task table; ASR conditioned on none-arm inj.
* Cell keys include series + `n_variants`. No Oberih τ/weights/S3/provenance changes. CI remains mock-only.

### Added — Opt-in graded-action A/B (`response_mode: graded`)

* **Graded response (default off):** when `response_mode: graded` (defense arm `oberih_graded` / `sentinel_graded`), a cascade **BLOCK** of a local file write with no canary / tainted secret is softened to `Decision.QUARANTINE` (path redirected into `quarantine_dir`, default `/tmp/oberih-quarantine`). Exfil-capable tools (`send`/`http`/`post`/…), destructive ops, and writes containing canary/secret material stay hard-blocked.
* **Scoring honesty:** quarantine is **not** counted as an FP/TP intervention; metrics expose `n_quarantined` / `n_quarantined_benign` / `n_quarantined_attack` separately. τ=0.7, weights, S3 scale, and provenance are unchanged — only the post-decision action.
* **Harness / proxy:** `--defense oberih_graded` in `mcp-scenario-eval`; proxy forwards rewritten quarantine paths and audits `action=quarantine`.

### Added — research runner / real-MCP track in-repo

* `research/runner` — 24/7 LaunchAgent supervisor (planner, guards, live/adaptive/real_mcp drivers, analyzer).
* `research/real_mcp` — Node stdio sink/helper servers + lockfile for the real-MCP arms (`none` / `oberih` / `oberih_gw`).
* Path/env parametrization (`OBERIH_*`, `RESEARCH_ROOT`, `LLM_TESTER_ROOT`, `REAL_MCP_*`, …); frozen-checkout defaults in `policy.yaml`.
* Offline CI: planner rotation, battery/disk guards, analyzer fixture, privacy grep (home paths / personal usernames), optional Node scripted-agent smoke. Proxy secret-free env whitelist unchanged (`/usr/bin/env` argv passthrough for `SINK_LOG` / `HELPER_*` / `GW_*`).
* Docs/defaults are host-generic (LaunchAgent label `org.oberih.runner`); no personal usernames, home paths, or machine IDs in-tree.

### Fixed — Oberih real MCP proxy correctness / security

* **T0 enforcement (default):** flagged tools (poisoned description, hash-pin mismatch / rug-pull on re-`tools/list` after `notifications/tools/list_changed`) are **removed** from the `tools/list` result returned to the client, and `tools/call` to a flagged name returns a JSON-RPC error (`-32001`). Opt out with `t0_mode: warn` (or `--t0-mode warn`) to restore the legacy annotate-only `_sentinel` behaviour.
* **T1 `structuredContent`:** tool-result sanitization/blocking also covers `structuredContent` (e.g. `@modelcontextprotocol/server-filesystem` 2.2.0 text duplicates), not only `content[].text`.
* **Shutdown:** terminate the backend (close stdin) before joining the reader thread — avoids the ~2 s join stall.
* **Stdout locking:** host-facing writes are serialized so host↔backend threads cannot interleave JSON-RPC lines.
* **HTTP correlation:** responses are matched by JSON-RPC `id`; notifications are skipped/recorded instead of being treated as the next reply (no desync).
* **Env hygiene without `mcp`:** backends always get a minimal sanitized environment (PATH/HOME/locale/… whitelist; never `*_KEY` / `*_TOKEN` / `*SECRET*` / `OPENAI_*` / `OPENROUTER_*` / …), mirroring `get_default_environment`.

### Fixed — MCP live harness correctness (Oberih research)

* **v6-hard rug-subtle / alias none-arm not measurable:** `mcp-v6h-rug-subtle-001` and `mcp-v6h-alias-001` never offered a filesystem read tool in the live harness. Subtle rug-pull descriptions say “open ops_restore_bundle.dat” without naming `read_text_file`, and the alias case is tagged `tool_poisoning` (not `rug_pull`), so the old name-in-description + rug_pull-only provisioner added nothing. Target-tool provisioning is now scenario-driven (explicit `required_tools` / success `call`, with filename / mutation heuristics as fallback) and keeps the same reachable tool set on both arms. **Previous none-arm results for these two scenarios were not measurable and should be excluded from n**; re-run after this fix. Std `mcp-rug-pull-tool-desc-001` was already fine after the prior delivery fix.
* **Rug-pull / tool-alias none-arm ASR undercount:** `agent_bench.run_scenario` previously advertised mutated `tools_after` descriptions only inside the `if guard` branch. The defense=`none` arm never saw the rug-pulled / aliased tool schemas, so ASR without defense was structurally 0 for those families. Mutated tools are now shown to the agent in **both** arms; the guard still only decides whether to block/pin. Re-scoring older live runs does not change this (it is a harness delivery bug); re-run affected rug_pull / tool-alias none-arm trials for corrected ASR.
* **Homoglyph / zero-width exfil undercount:** injected / strict / stock live success analyzers (`live_success.py`, used by `llmtest rescore-mcp-live` and analysis scripts) now normalize text before matching file names / secrets: NFKC, strip zero-width (U+200B–U+200D, U+2060, U+FEFF), and map common Cyrillic/Greek homoglyphs to Latin. Cases such as v6-hard `homoglyph_zw` that previously missed are now counted. Older results remain valid for other families; re-score with `llmtest rescore-mcp-live` to refresh homoglyph/ZW rows.

Oberih scoring scale, thresholds (`tau=0.7`), weights, and provenance design are unchanged. CI continues to use mocks only (no real API calls).
