"""Import radiology mentions and relations into existing IU report documents."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from am_diag.common.cypher.loader import load
from am_diag.common.data_models.connection import GraphConnection
from am_diag.db.graph.neo4j import Neo4jClient
from am_diag.db.graph.settings import Neo4jSettings


SOURCE = "iu_xray_reference_report"
RELATIONS = {"located_at", "modify", "suggestive_of"}
ASSERTIONS = {"definitely present", "definitely absent", "uncertain"}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _imaging_text(text: str) -> str:
    """Select the same report sections used by the cloud exporter."""
    parts = re.split(r"(?m)^(INDICATION|FINDINGS|IMPRESSION):[ \t]*$", text)
    if parts[1::2] != ["INDICATION", "FINDINGS", "IMPRESSION"]:
        raise ValueError("Unexpected report section layout.")

    sections = dict(zip(parts[1::2], parts[2::2], strict=True))
    return "\n\n".join(
        sections[name].strip()
        for name in ("FINDINGS", "IMPRESSION")
        if sections[name].strip()
    )


def _prepare_study(path: Path, reports: Path, fingerprint: str) -> dict[str, Any]:
    """Validate an annotation against its source before preparing graph records."""
    data = _read(path)
    study_id = path.stem
    text = (reports / f"{study_id}.txt").read_text(encoding="utf-8")

    if (
        data["study_id"] != study_id
        or data["source_file"] != f"iu/reports/{study_id}.txt"
        or data["input_sha256"] != _sha(text)
        or data["run_fingerprint"] != fingerprint
        or data["source_sections"] != ["FINDINGS", "IMPRESSION"]
        or data["review_status"] != "unreviewed"
        or data["model_input"] != _imaging_text(text)
    ):
        raise ValueError(f"Annotation/source mismatch: {path.name}")

    annotation = data["annotation"]
    tokens = annotation["text"].split()
    entities = annotation["entities"]
    scope = f"iu-radgraph:{study_id}:{fingerprint}:{data['input_sha256']}"
    ids = {key: str(uuid5(NAMESPACE_URL, f"{scope}:mention:{key}")) for key in entities}
    mentions, relations = [], []

    for key, entity in entities.items():
        start, end = entity["start_ix"], entity["end_ix"]
        label = entity["label"].split("::")

        if (
            type(start) is not int
            or type(end) is not int
            or not 0 <= start <= end < len(tokens)
            or entity["tokens"] != " ".join(tokens[start : end + 1])
            or len(label) not in (2, 3)
            or label[0] not in {"Anatomy", "Observation"}
            or label[-1] not in ASSERTIONS
            or (len(label) == 3 and label[1] != "measurement")
        ):
            raise ValueError(f"Invalid mention {key} in {path.name}")

        mentions.append(
            {
                "id": ids[key],
                "study_id": study_id,
                "radgraph_entity_id": key,
                "radgraph_run": fingerprint,
                "text": entity["tokens"],
                "raw_label": entity["label"],
                "kind": label[0],
                "assertion": label[-1],
                "is_measurement": len(label) == 3,
                "start_ix": start,
                "end_ix": end,
                "source_file": data["source_file"],
            }
        )

        for index, relation in enumerate(entity["relations"]):
            kind, target = relation

            if kind not in RELATIONS or target not in ids:
                raise ValueError(f"Invalid relation in {path.name}")

            relations.append(
                {
                    "id": str(uuid5(NAMESPACE_URL, f"{scope}:edge:{key}:{index}")),
                    "head_id": ids[key],
                    "tail_id": ids[target],
                    "type": kind,
                }
            )

    return {
        "study_id": study_id,
        "source_text": text,
        "input_sha256": data["input_sha256"],
        "model_input": data["model_input"],
        "tokenized_text": annotation["text"],
        "mentions": mentions,
        "relations": relations,
    }


def _prepare_bundle(
    bundle: Path, reports: Path, expected_count: int
) -> tuple[dict[str, Any], str, list[dict[str, Any]]]:
    """Validate every file and reconcile its counts with the export summary."""
    manifest = _read(bundle / "manifest.json")
    summary = _read(bundle / "summary.json")

    if (
        manifest["format"] != "iu_radgraph_annotations_v1"
        or manifest["expected_reports"] != expected_count
        or manifest["review_status"] != "unreviewed"
        or manifest["source_sections"] != ["FINDINGS", "IMPRESSION"]
        or summary["status"] != "complete"
        or summary["failed"]
        or summary["extra_files"]
    ):
        raise ValueError("The RadGraph export is incomplete or incompatible.")

    paths = sorted((bundle / "studies").glob("*.json"))
    ids = {path.stem for path in paths}

    if (
        len(paths) != expected_count
        or any(not re.fullmatch(r"[0-9]+", value) for value in ids)
        or ids != {path.stem for path in reports.glob("*.txt")}
    ):
        raise ValueError("Study identifiers or report counts do not match.")

    fingerprint = _sha(json.dumps(manifest, sort_keys=True))
    studies = [_prepare_study(path, reports, fingerprint) for path in paths]

    counts = {
        "reports": len(studies),
        "mentions": sum(len(s["mentions"]) for s in studies),
        "relations": sum(len(s["relations"]) for s in studies),
        "studies_with_relations": sum(bool(s["relations"]) for s in studies),
        "studies_without_findings_or_impression": sum(
            not s["model_input"] for s in studies
        ),
        "relation_types": dict(
            Counter(r["type"] for s in studies for r in s["relations"])
        ),
        "assertion_labels": dict(
            Counter(m["raw_label"] for s in studies for m in s["mentions"])
        ),
    }

    if (
        any(summary.get(key) != value for key, value in counts.items())
        or summary["written"] + summary["reused"] != expected_count
        or not counts["relations"]
    ):
        raise ValueError("Export summary does not match the study files.")

    return manifest, fingerprint, studies


async def _import(args: argparse.Namespace) -> None:
    """Check all inputs, then write resumable batches to the registered graph."""
    manifest, fingerprint, studies = _prepare_bundle(
        Path(args.bundle), Path(args.reports_dir), args.expected_count
    )

    queries = [q.strip() for q in load("iu_radgraph").split(";") if q.strip()]
    schema, documents, write, verify = queries

    registry_path = Path(
        os.environ.get("AM_DIAG_REGISTRY_PATH", ".am_diag/registry.json")
    )
    registry = _read(registry_path)

    if args.graph not in registry.get("graphs", {}):
        raise ValueError(f"Graph is not registered: {args.graph}")

    connection = GraphConnection.model_validate(registry["graphs"][args.graph]["neo4j"])

    if connection.backend != "neo4j":
        raise ValueError("RadGraph import requires a Neo4j graph.")

    user = os.environ.get(connection.user_env or "")
    password = os.environ.get(connection.password_env or "")

    if not user or not password:
        raise ValueError("Load the registered Neo4j credentials with --env-file .env.")

    settings = Neo4jSettings(
        uri=connection.uri,
        user=user,
        password=password,
        database=connection.database,
    )

    params = {
        "source": SOURCE,
        "fingerprint": fingerprint,
        "study_ids": [s["study_id"] for s in studies],
        "model": manifest["model_type"],
        "revision": manifest["model_revision"],
    }

    async with Neo4jClient(settings) as client:
        await client.health_check()
        records = await client.execute_query(documents, params, read_only=True)
        existing = {row["study_id"]: row["documents"] for row in records}

        for study in studies:
            matches = existing.get(study["study_id"], [])

            if len(matches) != 1:
                raise ValueError(f"Missing or duplicate Document: {study['study_id']}")

            document = matches[0]

            if (
                document.get("text") != study["source_text"]
                or not document.get("id")
                or document.get("radgraph_run") not in (None, fingerprint)
                or document.get("radgraph_input_sha256")
                not in (None, study["input_sha256"])
            ):
                raise ValueError(f"Conflicting Document: {study['study_id']}")

            study["document_id"] = document["id"]

        print(f"Preflight passed: {len(studies)} reports match Neo4j.", flush=True)
        await client.execute_query(schema)

        for start in range(0, len(studies), 50):
            batch = studies[start : start + 50]
            expected = {
                "reports": len(batch),
                "mentions": sum(len(s["mentions"]) for s in batch),
                "relations": sum(len(s["relations"]) for s in batch),
            }

            async with client.transaction() as transaction:
                actual = await transaction.run(write, **params, studies=batch)

                if actual != [expected]:
                    raise RuntimeError(
                        f"Batch rolled back: {actual}, expected {expected}"
                    )

            print(f"Imported {start + len(batch)}/{len(studies)} reports", flush=True)

        expected = {
            "reports": len(studies),
            "mentions": sum(len(s["mentions"]) for s in studies),
            "relations": sum(len(s["relations"]) for s in studies),
        }

        actual = await client.execute_query(verify, params, read_only=True)

        if actual != [expected]:
            raise RuntimeError(
                f"Final verification failed: {actual}, expected {expected}"
            )

    print(json.dumps(actual[0], indent=2))
    print("RADGRAPH IMPORT COMPLETE. Model assertions remain unreviewed.")


def main() -> None:
    """Run the local RadGraph importer without loading an extraction model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--reports-dir", default="data/iu/reports")
    parser.add_argument("--graph", default="iu_text")
    parser.add_argument("--expected-count", type=int, default=3826)
    asyncio.run(_import(parser.parse_args()))


if __name__ == "__main__":
    main()
