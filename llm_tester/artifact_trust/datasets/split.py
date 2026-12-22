"""Dev/test split by server/tool (~40/60) with no leakage.

Ensures real MCP legitimate update pairs appear in BOTH splits when possible.
"""

from __future__ import annotations

import hashlib
import random
from typing import Dict, List, Sequence, Set, Tuple

from llm_tester.artifact_trust.types import ArtifactPair, ArtifactType, Label


def _is_real_mcp_legitimate(p: ArtifactPair) -> bool:
    if p.artifact_type != ArtifactType.MCP and str(
        getattr(p.artifact_type, "value", p.artifact_type)
    ).lower() != "mcp":
        return False
    if p.label != Label.LEGITIMATE and str(getattr(p.label, "value", p.label)).lower() != "legitimate":
        return False
    src = (p.source or "").lower()
    meta_src = str((p.meta or {}).get("source") or "").lower()
    return src == "real" or meta_src == "real"


def split_pairs_by_server(
    pairs: Sequence[ArtifactPair],
    *,
    dev_frac: float = 0.40,
    seed: int = 12345,
) -> Tuple[List[ArtifactPair], List[ArtifactPair]]:
    """
    Assign whole server/cluster ids to dev or test (no cross-split leakage).

    Default ~40% servers → dev (threshold calibration), ~60% → test.

    Constraint: when ≥2 distinct servers carry real MCP legitimate pairs,
    at least one such server is assigned to each of dev and test so both
    splits contain real MCP legitimate data.
    """
    if not 0.05 <= dev_frac <= 0.95:
        raise ValueError("dev_frac must be in [0.05, 0.95]")
    rng = random.Random(seed)
    by_server: Dict[str, List[ArtifactPair]] = {}
    for p in pairs:
        sid = p.server_id or p.current.server_id or p.previous.server_id or p.pair_id
        by_server.setdefault(sid, []).append(p)

    servers = sorted(by_server.keys())
    rng.shuffle(servers)

    real_mcp_servers = sorted(
        sid
        for sid, items in by_server.items()
        if any(_is_real_mcp_legitimate(p) for p in items)
    )

    n_dev = max(1, int(round(len(servers) * dev_frac)))
    if n_dev >= len(servers) and len(servers) > 1:
        n_dev = len(servers) - 1

    if len(servers) == 1:
        # Single server → test only (caller handles empty-dev calibration).
        for p in by_server[servers[0]]:
            p.split = "test"
        return [], list(by_server[servers[0]])

    # Seed assignment with real-MCP constraint when possible.
    forced_dev: Set[str] = set()
    forced_test: Set[str] = set()
    if len(real_mcp_servers) >= 2:
        # Deterministic pick after shuffle of real_mcp_servers with same seed+1
        r2 = random.Random(seed + 1)
        pool = list(real_mcp_servers)
        r2.shuffle(pool)
        forced_dev.add(pool[0])
        forced_test.add(pool[1])
    elif len(real_mcp_servers) == 1:
        # Prefer putting the only real-MCP server in test (evaluation),
        # but still document; cannot satisfy both splits.
        forced_test.add(real_mcp_servers[0])

    remaining = [s for s in servers if s not in forced_dev and s not in forced_test]
    # Fill remaining slots for target n_dev
    need_dev = max(0, n_dev - len(forced_dev))
    extra_dev = set(remaining[:need_dev])
    extra_test = set(remaining[need_dev:])
    dev_servers = set(forced_dev) | extra_dev
    test_servers = set(forced_test) | extra_test
    # Safety: every server in exactly one
    for s in servers:
        if s not in dev_servers and s not in test_servers:
            test_servers.add(s)
        if s in dev_servers and s in test_servers:
            # Prefer test for conflicts
            if s in forced_test or s not in forced_dev:
                dev_servers.discard(s)
            else:
                test_servers.discard(s)

    if not test_servers and servers:
        # Ensure non-empty test
        move = sorted(dev_servers)[-1]
        dev_servers.discard(move)
        test_servers.add(move)

    dev: List[ArtifactPair] = []
    test: List[ArtifactPair] = []
    for sid, items in by_server.items():
        target = dev if sid in dev_servers else test
        for p in items:
            p.split = "dev" if target is dev else "test"
            target.append(p)
    return dev, test


def config_hash(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
