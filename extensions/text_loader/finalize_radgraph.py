"""Compute weighted Leiden communities from assertion-aware RadGraph terms."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid4, uuid5

from am_diag.common.cypher.loader import load
from am_diag.common.data_models.connection import GraphConnection
from am_diag.db.graph.neo4j import Neo4jClient
from am_diag.db.graph.settings import Neo4jSettings


SOURCE = "iu_xray_reference_report"
SCOPE = "iu_radgraph_v1"
SEED = 42


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _projection(mentions: list[dict], relations: list[dict], run: str) -> tuple:
    """Merge matching terms without merging their assertion states or reports."""
    by_id = {}
    keys = {}

    for m in mentions:
        if (
            not m["id"]
            or m["id"] in by_id
            or m["study_id"] != m["document_study"]
            or m["run"] != run
            or m["kind"] not in {"Anatomy", "Observation"}
            or m["assertion"]
            not in {"definitely present", "definitely absent", "uncertain"}
            or type(m["measurement"]) is not bool
            or not isinstance(m["text"], str)
            or not m["text"].strip()
        ):
            raise ValueError("Invalid or duplicated RadGraph mention.")

        expected_label = "::".join(
            [m["kind"], *(["measurement"] if m["measurement"] else []), m["assertion"]]
        )
        if m["raw_label"] != expected_label:
            raise ValueError("RadGraph label and assertion fields disagree.")

        name = re.sub(r"\s+", " ", m["text"]).strip().casefold()
        keys[m["id"]] = (m["kind"], m["assertion"], m["measurement"], name)
        by_id[m["id"]] = m

    terms = sorted(set(keys.values()))
    positions = {term: index for index, term in enumerate(terms)}
    mention_nodes = {key: positions[term] for key, term in keys.items()}
    support = defaultdict(set)
    seen = set()

    for r in relations:
        if (
            not r["id"]
            or r["id"] in seen
            or r["run"] != run
            or r["type"] not in {"located_at", "modify", "suggestive_of"}
            or r["head"] not in by_id
            or r["tail"] not in by_id
            or by_id[r["head"]]["study_id"] != by_id[r["tail"]]["study_id"]
        ):
            raise ValueError("Invalid or duplicated RadGraph relation.")

        seen.add(r["id"])
        a, b = sorted((mention_nodes[r["head"]], mention_nodes[r["tail"]]))

        if a != b:
            support[a, b].add(by_id[r["head"]]["study_id"])

    edges = [
        {"source": a, "target": b, "weight": float(len(studies))}
        for (a, b), studies in sorted(support.items())
    ]

    if not edges:
        raise ValueError("No non-self concept edges are available for Leiden.")

    rows = [
        {"source": i, "target": None, "weight": 1.0} for i in range(len(terms))
    ] + edges

    return terms, mention_nodes, edges, rows


async def _detect(client: Neo4jClient, queries: dict, rows: list, count: int) -> tuple:
    """Compute a partition and release the temporary GDS graph on exit."""
    name = f"iu_radgraph_{uuid4().hex}"
    projected = False

    try:
        projection = (
            await client.execute_query(queries["project"], {"name": name, "rows": rows})
        )[0]
        projected = True

        if projection["nodes"] != count:
            raise RuntimeError("The GDS projection omitted some terms.")

        stats = (
            await client.execute_query(queries["leiden"], {"name": name, "seed": SEED})
        )[0]

        assignments = await client.execute_query(queries["assignments"], {"name": name})
    finally:
        if projected:
            await client.execute_query(queries["drop"], {"name": name})

    partition = {row["node"]: row["community"] for row in assignments}

    if len(assignments) != count or set(partition) != set(range(count)):
        raise RuntimeError("Leiden did not assign every term exactly once.")

    return stats, partition


def _communities(
    partition: dict, mention_nodes: dict, analysis: str, run: str
) -> tuple:
    """Expand each concept assignment back to its original report mentions."""
    groups = defaultdict(list)

    for mention_id, node in mention_nodes.items():
        groups[partition[node]].append(mention_id)

    concepts = Counter(partition.values())
    records, memberships = [], []

    for cluster, members in sorted(groups.items()):
        community_id = str(uuid5(NAMESPACE_URL, f"{analysis}:{cluster}"))

        records.append(
            {
                "id": community_id,
                "scope": SCOPE,
                "radgraph_run": run,
                "analysis_id": analysis,
                "cluster_id": cluster,
                "level": 0,
                "algorithm": "gds.leiden",
                "seed": SEED,
                "concept_count": concepts[cluster],
                "mention_count": len(members),
                "review_status": "unreviewed",
            }
        )

        memberships.extend({"mention": m, "community": community_id} for m in members)

    return records, memberships


async def _persist(
    client: Neo4jClient, queries: dict, params: dict, records: list, memberships: list
) -> dict:
    """Atomically replace this run's communities and verify membership coverage."""
    await client.execute_query(queries["schema"])

    expected = {
        "communities": len(records),
        "memberships": len(memberships),
        "assigned_mentions": len(memberships),
    }

    async with client.transaction() as tx:
        await tx.run(queries["clear"], **params)

        result = await tx.run(queries["communities"], records=records)
        if result != [{"written": len(records)}]:
            raise RuntimeError("Community write failed; transaction rolled back.")

        for start in range(0, len(memberships), 1000):
            batch = memberships[start : start + 1000]
            result = await tx.run(queries["memberships"], records=batch)

            if result != [{"linked": len(batch)}]:
                raise RuntimeError("Membership write failed; transaction rolled back.")

            if (start + len(batch)) % 10000 == 0:
                print(f"Linked {start + len(batch)} mentions", flush=True)

        verified = await tx.run(queries["verify"], **params)
        if verified != [expected]:
            raise RuntimeError(f"Community verification failed: {verified}")

    return expected


async def _finalize(args: argparse.Namespace) -> None:
    """Validate the imported run, compute a partition, then replace its communities."""
    bundle = Path(args.bundle)
    manifest = _read(bundle / "manifest.json")
    exported = _read(bundle / "summary.json")

    if (
        manifest["format"] != "iu_radgraph_annotations_v1"
        or manifest["expected_reports"] != args.expected_count
        or exported["status"] != "complete"
        or exported["failed"]
        or exported["extra_files"]
        or exported["reports"] != args.expected_count
    ):
        raise ValueError("The source export is incomplete or incompatible.")

    run = _digest(manifest)
    parts = re.split(
        r"(?m)^// query: ([a-z_]+)\s*$",
        load("iu_radgraph_finalize"),
    )
    queries = dict(zip(parts[1::2], parts[2::2], strict=True))

    registry = _read(
        Path(os.environ.get("AM_DIAG_REGISTRY_PATH", ".am_diag/registry.json"))
    )
    connection = GraphConnection.model_validate(registry["graphs"][args.graph]["neo4j"])

    user = os.environ.get(connection.user_env or "")
    password = os.environ.get(connection.password_env or "")

    if connection.backend != "neo4j" or not user or not password:
        raise ValueError("Use a registered Neo4j graph and load .env credentials.")

    settings = Neo4jSettings(
        uri=connection.uri,
        user=user,
        password=password,
        database=connection.database,
    )

    params = {
        "source": SOURCE,
        "run": run,
        "scope": SCOPE,
        "seed": SEED,
    }

    async with Neo4jClient(settings) as client:
        await client.health_check()

        version = (await client.execute_query(queries["version"]))[0]["version"]
        documents = (await client.execute_query(queries["documents"], params))[0]

        if documents != {
            "reports": args.expected_count,
            "matching_reports": args.expected_count,
        }:
            raise ValueError(f"Report/run mismatch in Neo4j: {documents}")

        mentions = await client.execute_query(queries["mentions"], params)
        relations = await client.execute_query(queries["relations"], params)

        if (
            len(mentions) != exported["mentions"]
            or len(relations) != exported["relations"]
            or dict(Counter(m["raw_label"] for m in mentions))
            != exported["assertion_labels"]
            or dict(Counter(r["type"] for r in relations)) != exported["relation_types"]
        ):
            raise ValueError("Neo4j annotation counts differ from the export summary.")

        terms, mention_nodes, edges, rows = _projection(mentions, relations, run)

        print(
            f"GDS: {version}; terms: {len(terms)}; concept edges: {len(edges)}",
            flush=True,
        )

        analysis = _digest(
            {
                "run": run,
                "terms": terms,
                "edges": edges,
                "algorithm": "weighted_leiden_v1",
                "gds": version,
                "seed": SEED,
            }
        )

        stats, partition = await _detect(client, queries, rows, len(terms))
        records, memberships = _communities(partition, mention_nodes, analysis, run)

        if len(records) != stats["communities"]:
            raise RuntimeError("Leiden community count does not match its assignments.")

        expected = await _persist(client, queries, params, records, memberships)

    summary = {
        "status": "complete",
        "reports": args.expected_count,
        "mentions": len(mentions),
        "relations": len(relations),
        "lexical_concepts": len(terms),
        "concept_edges": len(edges),
        **expected,
        "modularity": stats["modularity"],
        "gds_version": version,
        "seed": SEED,
        "analysis_id": analysis,
        "normalization": "casefold_and_whitespace; assertion-aware",
        "weight": "distinct study count per undirected concept pair",
        "review_status": "unreviewed",
    }

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    temporary = output / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    temporary.replace(output / "summary.json")

    print(json.dumps(summary, indent=2))
    print("RADGRAPH FINALIZATION COMPLETE.")


def main() -> None:
    """Run local RadGraph finalization using the Neo4j GDS plugin."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", default="data/iu/radgraph_v1")
    parser.add_argument("--output", default="data/iu/finalization_v1")
    parser.add_argument("--graph", default="iu_text")
    parser.add_argument("--expected-count", type=int, default=3826)
    asyncio.run(_finalize(parser.parse_args()))


if __name__ == "__main__":
    main()
