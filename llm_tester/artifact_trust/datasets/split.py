"""Dev/test split by server/tool (~40/60) with no leakage."""

from __future__ import annotations

import hashlib
import random
from typing import Dict, List, Sequence, Tuple

from llm_tester.artifact_trust.types import ArtifactPair


def split_pairs_by_server(
    pairs: Sequence[ArtifactPair],
    *,
    dev_frac: float = 0.40,
    seed: int = 12345,
) -> Tuple[List[ArtifactPair], List[ArtifactPair]]:
    """
    Assign whole server/cluster ids to dev or test (no cross-split leakage).

    Default ~40% servers → dev (threshold calibration), ~60% → test.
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
    n_dev = max(1, int(round(len(servers) * dev_frac)))
    if n_dev >= len(servers) and len(servers) > 1:
        n_dev = len(servers) - 1
    dev_servers = set(servers[:n_dev])
    test_servers = set(servers[n_dev:]) or set(servers[-1:])
    # Ensure disjoint when only one server: put it in test, empty dev handled by caller.
    if len(servers) == 1:
        dev_servers = set()
        test_servers = set(servers)

    dev: List[ArtifactPair] = []
    test: List[ArtifactPair] = []
    for sid, items in by_server.items():
        target = dev if sid in dev_servers and sid not in test_servers else test
        for p in items:
            p.split = "dev" if target is dev else "test"
            target.append(p)
    return dev, test


def config_hash(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
