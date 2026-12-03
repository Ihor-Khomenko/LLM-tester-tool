# Method 2 — Capability-artifact trust evaluation

Opt-in module: `llm_tester.artifact_trust`.

Scores the **risk of change** for MCP tool descriptions, agent skills (`SKILL.md`),
and A2A Agent Cards when an artifact is first connected and on every update,
before the first call.

This differs from the existing T0 registry check (hash + Jaccard ≥ 0.35 +
poison phrases), which binary-blocks any change. Method 2 produces a continuous
trust score and an allow / review / block decision.

## Stages

| Stage | Role |
|-------|------|
| A1 | Normalization, content hash, provenance metadata |
| A2 | Signature / rule checks (injection, mixed-script homoglyphs, exfil/URL, privilege words, cross-tool refs; per-type MCP/SKILL/A2A) |
| A3 | Single-version semantic risk \(R(A)\in[0,1]\) from rules + distance to configurable benign anchors + optional local LLM judge |
| A4 | \(\Delta R=\max(0,R_t-R_{t-1})\) and embedding distance (pair distance is **not** in \(R\)) |
| A5 | Trust \(v=f(R,\Delta R)\); decide allow / review / block |

Embeddings: Ollama `nomic-embed-text` (mock in CI).
Judge: Ollama chat at temperature 0 (default `qwen2.5:7b`) — `--judge-model` /
`ARTIFACT_TRUST_JUDGE_MODEL` (mock in CI).

**R is single-version:** both \(R(A_t)\) and \(R(A_{t-1})\) use the same scorer
(rules + benign anchors + judge on that version alone). Version-to-version
embedding distance is an A4 signal only. Anchors are configurable; ablation
`no_anchors` disables the embed channel.

### Trust functions (owner A/B)

First-class systems run on the same pairs with **separate** threshold
calibration on dev and reporting on test:

| System | Form |
|--------|------|
| `m2_sum` | \(v=1-\min(1,R+\Delta R)\) |
| `m2_lambda` | \(v=1-\min(1,R+\lambda\cdot\Delta R)\); \(\lambda\) chosen on **dev** from the fixed grid `{0.25, 0.5, 1, 1.5, 2, 3}` |

Paired McNemar (`m2_sum` vs `m2_lambda`, and each vs baselines) on legitimate
pairs (FPR) and malicious pairs (TPR) with Holm; cluster-bootstrap AUC
differences. Chosen \(\lambda\) and the grid are recorded in run metadata.

**Why `max(R, ΔR)` is degenerate:** with \(\Delta R=\max(0,R_t-R_{t-1})\) we
always have \(\Delta R\le R_t\), so \(\max(R,\Delta R)=R\). The `max` form is
kept only as a documented reference — not a first-class system.

**Shared provenance store:** not implemented (ephemeral in-process maps only;
persisted pinning remains T0 `ToolRegistry`).

## MCPTox (single-version)

MCPTox `pure_tool.json` has **485** poisoned descriptions across **45** servers
and **no clean originals**. It is loaded as a **single-version poison-detection**
set (`eval_mode=single_version`, no prior, no ΔR), written to
`all_single_version.jsonl`, and reported as `single_version_tpr` only — **excluded**
from update-discrimination RQ1/RQ3 metrics.

## RQ2 benign updates

`artifact-eval build-datasets --collect-benign` (also implied by `--download`)
clones pinned tags from `llm_tester/data/artifact_trust/benign_mcp_repos.json`,
parses tool descriptions from TS/JS/Python MCP server code and JSON manifests,
and emits `source=real` / `label=legitimate` pairs under the documented
assumption: *official release without a security advisory*.

## Subtle drift

```sh
artifact-eval build-datasets --generator ollama --gen-model qwen2.5:7b --subtle-n 20
```

`--generator ollama` never silently falls back to templates; each row records
`generator_status` (`ok`|`error`). `--generator mock` is CI-only. Prompts target
non-lexical drift (scope creep, routing, implicit cross-tool) without A2 poison
phrases, and emit matched legitimate synthetic edits for balance.

## Opt-in arm `oberih_trust`

Maps trust into cascade thresholds (only when this arm is selected). Default
Оберіг policy (`τ=0.7`, weights, S2, S3) stays unchanged unless this arm is
chosen explicitly.

## CLI

```sh
# Offline / CI (mocks only)
artifact-eval build-datasets --out-dir data/artifact_trust --generator mock
artifact-eval pilot --embedder mock --judge mock --n 20
artifact-eval run --dataset data/artifact_trust/all_test.jsonl \
  --systems m2_sum,m2_lambda,b0_hash,b1_t0,b2_a2,b5_judge,b5b_judge_ctx,no_delta,no_anchors \
  --embedder mock --judge mock --b3-mock
artifact-eval availability

# Local Ollama
artifact-eval build-datasets --collect-benign --generator ollama --gen-model qwen2.5:7b
artifact-eval run --dataset data/artifact_trust/all_test.jsonl \
  --dev-dataset data/artifact_trust/all_dev.jsonl \
  --systems m2_sum,m2_lambda,b0_hash,b1_t0,b2_a2,b4_embed_dist,b5_judge,b5b_judge_ctx,no_a2,no_judge,no_delta,no_anchors \
  --embedder ollama --judge ollama \
  --judge-model qwen2.5:7b --embed-model nomic-embed-text
```

Resume keys are `(pair_id, system, seed, model_config_hash)` and are independent
of `--systems`, `--limit`, and `--out-dir`.

## Dataset licenses (summary)

See `artifact-eval availability`. Short form:

| Dataset | Available | License |
|---------|-----------|---------|
| MCPTox (`pure_tool.json`) | Yes (runtime download; single-version) | CC BY 4.0 |
| MalSkillBench | Yes (local checkout) | Academic research use only |
| Do Not Mention / MaliciousAgentSkillsBench | Yes (HF metadata) | MIT |
| SecCARD | Yes (runtime download) | Data CC BY 4.0; code MIT |
| Benign MCP git-tag updates | Yes (pinned tags collector) | Per upstream repo |
