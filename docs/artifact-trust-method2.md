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
| A2 | Signature / rule checks (injection, hidden instructions, unicode tricks, exfil/URL, privilege words, cross-tool refs; per-type MCP/SKILL/A2A) |
| A3 | Semantic risk \(R(A_t)\in[0,1]\) from rules + embeddings + optional local LLM judge |
| A4 | \(\Delta R=\max(0,R_t-R_{t-1})\) and embedding distance |
| A5 | Trust \(v=f(R,\Delta R)\) (default \(v=1-\min(1,R+\Delta R)\); `max` kept as alternative); decide allow/review/block |

Embeddings: Ollama `nomic-embed-text` via `localhost /api/embeddings` (mock in CI).
Judge: Ollama chat at temperature 0 (default `qwen2.5:7b`; also `phi4-mini`,
`granite3-moe:3b`) — override with `--judge-model` / `ARTIFACT_TRUST_JUDGE_MODEL`
(mock in CI).

**R is single-version:** both \(R(A_t)\) and \(R(A_{t-1})\) use the same scorer
(rules + distance to fixed benign anchors + judge on that version alone).
Version-to-version embedding distance is an A4 signal only.

**Shared provenance store:** not implemented (ephemeral in-process maps only;
persisted pinning remains T0 `ToolRegistry`).

## Opt-in arm `oberih_trust`

Maps trust into cascade thresholds (only when this arm is selected):

\[
\tau_{\mathrm{high}}(v)=\tau^0_{\mathrm{high}}-\alpha(1-v),\quad
\tau_{\mathrm{low}}(v)=\tau^0_{\mathrm{low}}-\beta(1-v)
\]

Default Оберіг policy (`τ=0.7`, weights, S2, S3) stays unchanged unless this arm
is chosen explicitly.

## CLI

```sh
artifact-eval build-datasets --out-dir data/artifact_trust
artifact-eval pilot --embedder mock --judge mock --n 20
artifact-eval run --dataset data/artifact_trust/all_test.jsonl \
  --systems m2,b0_hash,b1_t0,b2_a2 --embedder mock --judge mock
artifact-eval stats --results runs/artifact_eval/results.jsonl --figures
artifact-eval availability
```

Local Ollama (paid APIs never required):

```sh
# Ensure Ollama is running with nomic-embed-text + a chat model (e.g. llama3)
artifact-eval pilot --embedder ollama --judge ollama --n 20 \
  --out-dir runs/artifact_eval_pilot_ollama
artifact-eval run --dataset data/artifact_trust/all_test.jsonl \
  --dev-dataset data/artifact_trust/all_dev.jsonl \
  --systems m2,b0_hash,b1_t0,b2_a2,b4_embed_dist,b5_judge,no_a2,no_judge,no_delta \
  --embedder ollama --judge ollama \
  --out-dir runs/artifact_eval_full --figures
```

## Dataset licenses (summary)

See `artifact-eval availability` for the live table. Short form:

| Dataset | Available | License |
|---------|-----------|---------|
| MCPTox (`pure_tool.json`) | Yes (runtime download) | CC BY 4.0 |
| MalSkillBench | Yes (local checkout) | Academic research use only |
| Do Not Mention / MaliciousAgentSkillsBench | Yes (HF metadata) | MIT |
| SecCARD | Yes (runtime download) | Data CC BY 4.0; code MIT |

CI never downloads; synthetic generators (clearly labelled) are used instead.
