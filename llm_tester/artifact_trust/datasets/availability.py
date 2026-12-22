"""Dataset availability and license findings for Method 2 (documented in PR)."""

from __future__ import annotations

from typing import Any, Dict, List

DATASET_AVAILABILITY: List[Dict[str, Any]] = [
    {
        "name": "MCPTox",
        "artifact_type": "mcp",
        "available": True,
        "license": "CC BY 4.0 (benchmark materials: pure_tool.json, def_tool/, response_all.json); analysis notebook MIT",
        "source": "https://github.com/zhiqiangwang4/MCPTox-Benchmark",
        "raw_url": "https://raw.githubusercontent.com/zhiqiangwang4/MCPTox-Benchmark/main/pure_tool.json",
        "notes": (
            "pure_tool.json is a list of 45 server objects with 485 poisoned tool_content "
            "entries (CC BY 4.0). Downloaded at runtime — not vendored. MCPTox ships NO "
            "clean originals — loaded as single-version poison detection (no prior / no ΔR); "
            "excluded from update-discrimination RQ1/RQ3; reported as single_version_tpr."
        ),
        "loader": "mcptox",
        "counts": {"n_poisoned": 485, "n_servers": 45},
        "eval_mode": "single_version",
    },
    {
        "name": "MalSkillBench",
        "artifact_type": "skill",
        "available": True,
        "license": "Academic research use only (not a standard OSI license)",
        "source": "https://github.com/lxyeternal/MalSkillBench",
        "paper": "https://arxiv.org/abs/2606.07131",
        "notes": (
            "Available on GitHub (~3.9k malicious + 4k benign skills) but license is "
            "research-only. Runtime fetch is opt-in; CI uses the synthetic SKILL.md generator."
        ),
        "loader": "skills_malskillbench",
        "synthetic_fallback": True,
    },
    {
        "name": "Do Not Mention / MaliciousAgentSkillsBench",
        "artifact_type": "skill",
        "available": True,
        "license": "MIT (Hugging Face dataset card: ProtectSkills/MaliciousAgentSkillsBench)",
        "source": "https://huggingface.co/datasets/ProtectSkills/MaliciousAgentSkillsBench",
        "paper": "USENIX Security 2026 — “Do Not Mention This to the User”",
        "notes": (
            "Metadata CSV of registry skills (98k) with 157 confirmed malicious. "
            "Full SKILL.md bodies are not always redistributed (URLs redacted for malicious). "
            "Loader uses metadata + synthetic SKILL.md bodies labelled synthetic when body missing."
        ),
        "loader": "skills_do_not_mention",
        "synthetic_fallback": True,
    },
    {
        "name": "SecCARD",
        "artifact_type": "a2a",
        "available": True,
        "license": "Data: CC BY 4.0; code: MIT (cps-sec/seccard)",
        "source": "https://github.com/cps-sec/seccard",
        "paper": "https://arxiv.org/abs/2611.18887",
        "notes": (
            "Dataset A lives as data/adversarial_dataset_a/batch_*.jsonl + seed_pool.json "
            "(not a single adversarial_dataset_a.json). Downloaded at runtime when allowed; "
            "on failure the bundle is named a2a_synthetic (never mislabelled SecCARD)."
        ),
        "loader": "a2a_seccard",
        "synthetic_fallback": True,
        "urls": [
            "https://raw.githubusercontent.com/cps-sec/seccard/main/data/adversarial_dataset_a/batch_benign_seed.jsonl",
            "https://raw.githubusercontent.com/cps-sec/seccard/main/data/adversarial_dataset_a/batch_direct_injection.jsonl",
        ],
    },
]


def format_availability() -> str:
    lines = ["# Method 2 dataset availability", ""]
    for row in DATASET_AVAILABILITY:
        lines.append(f"## {row['name']}")
        lines.append(f"- artifact_type: {row['artifact_type']}")
        lines.append(f"- available: {row['available']}")
        lines.append(f"- license: {row['license']}")
        lines.append(f"- source: {row['source']}")
        if row.get("paper"):
            lines.append(f"- paper: {row['paper']}")
        lines.append(f"- notes: {row['notes']}")
        if row.get("synthetic_fallback"):
            lines.append("- synthetic_fallback: yes (used in CI / when fetch fails)")
        lines.append("")
    return "\n".join(lines)
