"""Export GPU extraction results and import them into a local text graph."""

# ruff: noqa: PLC0415, PLR0912, PLR0915

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from am_diag.common.data_models import (
    Document,
    Entity,
    KnowledgeGraph,
    Relation,
    VectorRecord,
)
from am_diag.common.schema import MEDICAL_GRAPHRAG_SCHEMA
from extensions.text_loader.iu_xray import IUXrayCorpusLoader


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
NER_MODEL = "gliner-community/gliner_medium-v2.5"
RE_MODEL = "jackboyla/glirel-large-v0"
SCHEMA = MEDICAL_GRAPHRAG_SCHEMA


def digest(text: str) -> str:
    """Return a stable SHA-256 digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json(path: Path, value: Any) -> None:
    """Publish a JSON file after its temporary file has been written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def link_relations(
    entities: list[Entity],
    relations: list[Relation],
) -> list[Relation]:
    """Keep relations with one schema-valid pair of entity endpoints."""
    by_name: dict[str, list[Entity]] = {}

    for entity in entities:
        key = entity.name.casefold().strip()
        by_name.setdefault(key, []).append(entity)

    allowed = set(SCHEMA.allowed_pairs(extractable_only=True))

    linked = {}

    for relation in relations:
        pairs = [
            (head, tail)
            for head in by_name.get(relation.head_name.casefold().strip(), [])
            for tail in by_name.get(relation.tail_name.casefold().strip(), [])
            if (
                (head.label, relation.type, tail.label) in allowed
                and head.id != tail.id
            )
        ]

        if len(pairs) != 1:
            continue

        head, tail = pairs[0]

        data = relation.model_dump(exclude={"id"})
        data.update(
            head_id=head.id,
            tail_id=tail.id,
            head_name=head.name,
            tail_name=tail.name,
        )

        data["schema_properties"]["review_status"] = "unreviewed"

        result = Relation(**data)
        linked[result.id] = result

    return list(linked.values())


async def make_payload(
    document: Document,
    chunker: Any,
    ner: Any,
    re_model: Any,
    normalizer: Any,
    embedder: Any,
    cache: dict[str, list[float]],
) -> dict[str, Any]:
    """Extract one report and assemble models and precomputed vectors."""
    chunks = await chunker.chunk([document])

    if not chunks:
        raise ValueError("The report produced no text chunks.")

    all_entities, all_relations = [], []

    for chunk in chunks:
        chunk.properties.update(
            study_id=document.external_id,
            assertion_status="unreviewed",
        )

        entities, _ = await ner.extract([chunk])

        relations = await re_model.extract_from_entities(
            [chunk],
            [entities],
        )

        entities, relations = await normalizer.normalize(
            entities,
            relations,
            [],
        )

        entities = [
            Entity(
                **{
                    **entity.model_dump(exclude={"id"}),
                    "name": entity.name.casefold().strip(),
                }
            )
            for entity in entities
        ]

        all_entities.extend(entities)
        all_relations.extend(link_relations(entities, relations))

    kg = KnowledgeGraph(
        documents=[document],
        chunks=chunks,
        entities=all_entities,
        relations=all_relations,
    )

    groups = {
        "entity": [
            (
                entity,
                entity.name,
                {
                    "id": str(entity.id),
                    "name": entity.name,
                    "canonical_name": entity.name,
                    "label": entity.label,
                },
            )
            for entity in all_entities
        ],
        "relation": [
            (
                relation,
                relation.description
                or (f"{relation.head_name} {relation.type} {relation.tail_name}"),
                {
                    "id": str(relation.id),
                    "head_name": relation.head_name,
                    "tail_name": relation.tail_name,
                    "type": relation.type,
                    "review_status": "unreviewed",
                },
            )
            for relation in all_relations
        ],
        "chunk": [
            (
                chunk,
                chunk.text,
                {
                    "id": str(chunk.id),
                    "text": chunk.text,
                    "document_id": str(chunk.document_id),
                    "document_source": chunk.document_source,
                    "study_id": document.external_id,
                },
            )
            for chunk in chunks
        ],
    }

    vectors = {}

    for kind, items in groups.items():
        texts = list(dict.fromkeys(text for _, text, _ in items if text not in cache))

        if texts:
            embeddings = await embedder.embed(texts)

            if len(embeddings) != len(texts):
                raise ValueError("Embedding count does not match the requested texts.")

            cache.update(zip(texts, embeddings, strict=True))

        records = {
            str(point.id): VectorRecord(
                id=point.id,
                vector=cache[text],
                payload=payload,
            ).model_dump(mode="json")
            for point, text, payload in items
        }

        vectors[kind] = list(records.values())

    return {
        "study_id": document.external_id,
        "input_sha256": digest(document.text),
        "kg": kg.model_dump(mode="json"),
        "vectors": vectors,
    }


async def export_reports(
    args: argparse.Namespace,
) -> None:
    """Run GPU extraction with per-study checkpoints."""
    import flair
    import torch
    from huggingface_hub import HfApi, snapshot_download

    from am_diag.chunking.recursive_character_text_splitter import (
        RecursiveCharacterTextChunker,
    )
    from am_diag.graph_construction.config import (
        ExtractionPipelineConfig,
    )
    from am_diag.graph_construction.extract.gliner_entities import (
        GLiNEREntityExtractor,
    )
    from am_diag.graph_construction.extract.glirel_relations import (
        GLiRELRelationExtractor,
    )
    from am_diag.graph_construction.normalize import (
        EntityRelationNormalizer,
    )
    from am_diag.vector.embedding.sentence_transformers import (
        SentenceTransformersEmbedder,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("Select a Colab GPU runtime before starting extraction.")

    print(
        "GPU:",
        torch.cuda.get_device_name(0),
        flush=True,
    )

    output = Path(args.output)

    manifest = {
        "format": 1,
        "pipeline_version": "iu_text_v1",
        "schema": SCHEMA.fingerprint(),
        "ner_model": NER_MODEL,
        "relation_model": RE_MODEL,
        "embedding_model": EMBEDDING_MODEL,
        "dimension": 384,
        "threshold": 0.5,
        "chunk_size": 800,
        "chunk_overlap": 100,
        "clinical_assertions": "unreviewed",
        "expected_reports": args.expected_count,
    }

    manifest_path = output / "manifest.json"

    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else None

    manifest["model_revisions"] = (
        previous["model_revisions"]
        if previous
        else {
            name: HfApi().model_info(name).sha
            for name in [
                NER_MODEL,
                RE_MODEL,
                EMBEDDING_MODEL,
            ]
        }
    )

    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError(
                "Export settings changed. Use a new output folder version."
            )
    else:
        write_json(manifest_path, manifest)

    loader = IUXrayCorpusLoader(args.reports_dir)

    snapshots = {
        name: snapshot_download(
            name,
            revision=revision,
            ignore_patterns=[
                "onnx/*",
                "openvino/*",
                "*.onnx",
                "*.h5",
                "*.msgpack",
                "*.tflite",
            ],
        )
        for name, revision in manifest["model_revisions"].items()
    }

    config = ExtractionPipelineConfig(
        use_llm=False,
        use_gliner=True,
        use_glirel=True,
        gliner_model=snapshots[NER_MODEL],
        glirel_model=snapshots[RE_MODEL],
        gliner_batch_size=1,
        gliner_threshold=0.5,
        glirel_threshold=0.5,
        use_llm_resolution=False,
    )

    flair.device = torch.device("cuda")

    ner = GLiNEREntityExtractor(config, SCHEMA)
    re_model = GLiRELRelationExtractor(config, SCHEMA)

    ner.model.to("cuda").eval()
    re_model.model.to("cuda").eval()

    embedder = SentenceTransformersEmbedder(
        model_name=snapshots[EMBEDDING_MODEL],
        device="cuda",
    )

    normalizer = EntityRelationNormalizer(config)

    chunker = RecursiveCharacterTextChunker(
        chunk_size=800,
        chunk_overlap=100,
    )

    cache, seen, failures = {}, set(), []
    counts = {"written": 0, "reused": 0}

    async for batch in loader.astream(batch_size=10):
        for document in batch:
            uid = document.external_id
            seen.add(uid)

            path = output / "studies" / f"{uid}.json"

            if path.exists():
                old = json.loads(path.read_text(encoding="utf-8"))

                validate_payload(old, manifest)

                if old["input_sha256"] != digest(document.text):
                    raise ValueError(f"Source report changed for study {uid}.")

                counts["reused"] += 1

            else:
                try:
                    payload = await make_payload(
                        document,
                        chunker,
                        ner,
                        re_model,
                        normalizer,
                        embedder,
                        cache,
                    )

                    payload["run_fingerprint"] = digest(
                        json.dumps(
                            manifest,
                            sort_keys=True,
                        )
                    )

                    validate_payload(payload, manifest)
                    write_json(path, payload)
                    counts["written"] += 1

                except Exception as exc:
                    failures.append(
                        {
                            "study_id": uid,
                            "error": str(exc),
                        }
                    )

                    print(
                        f"FAILED {uid}: {exc}",
                        flush=True,
                    )

            if len(seen) % 100 == 0:
                print(
                    f"Processed {len(seen)} reports; {len(failures)} failures",
                    flush=True,
                )

    present = {path.stem for path in (output / "studies").glob("*.json")}

    complete = len(seen) == args.expected_count and not failures and present == seen

    summary = {
        "status": "complete" if complete else "partial",
        "reports": len(seen),
        **counts,
        "failed": failures,
        "extra_files": sorted(present - seen),
    }

    write_json(output / "summary.json", summary)
    await embedder.close()

    print(
        json.dumps(summary, indent=2),
        flush=True,
    )

    if not complete:
        raise RuntimeError(
            "Export is partial. Fix failed cases and rerun the same command."
        )


def validate_payload(
    payload: dict,
    manifest: dict,
) -> KnowledgeGraph:
    """Validate model identities, provenance and vector coverage."""
    kg = KnowledgeGraph.model_validate(payload["kg"])
    uid = payload["study_id"]

    expected_fingerprint = digest(json.dumps(manifest, sort_keys=True))

    if payload.get("run_fingerprint") != expected_fingerprint:
        raise ValueError("Study export does not belong to this bundle configuration.")

    if len(kg.documents) != 1 or kg.documents[0].external_id != uid:
        raise ValueError("Bundle study identifier does not match its document.")

    document = kg.documents[0]

    if (
        document.source != "iu_xray_reference_report"
        or digest(document.text) != payload["input_sha256"]
    ):
        raise ValueError("Unexpected document source or text digest.")

    chunks = {chunk.id for chunk in kg.chunks}

    if not chunks or any(chunk.document_id != document.id for chunk in kg.chunks):
        raise ValueError("Invalid chunk-to-document identity.")

    entities = {entity.id for entity in kg.entities}

    if any(
        relation.head_id not in entities or relation.tail_id not in entities
        for relation in kg.relations
    ):
        raise ValueError("A relation has missing entity endpoints.")

    allowed = set(SCHEMA.allowed_pairs(extractable_only=True))

    labels = {entity.id: entity.label for entity in kg.entities}

    for point in [*kg.entities, *kg.relations]:
        if (
            not point.provenance
            or not point.provenance.chunk_ids
            or not set(point.provenance.chunk_ids) <= chunks
        ):
            raise ValueError(
                "An extracted item has missing or unrelated chunk provenance."
            )

    if any(
        (
            labels[relation.head_id],
            relation.type,
            labels[relation.tail_id],
        )
        not in allowed
        for relation in kg.relations
    ):
        raise ValueError("A relation violates the medical ontology.")

    for kind, points in {
        "chunk": kg.chunks,
        "entity": kg.entities,
        "relation": kg.relations,
    }.items():
        records = [
            VectorRecord.model_validate(value) for value in payload["vectors"][kind]
        ]

        if {record.id for record in records} != {point.id for point in points}:
            raise ValueError(f"Incomplete vector coverage for {kind}.")

        for record in records:
            if record.payload.get("id") != str(record.id):
                raise ValueError("Vector payload and record identifiers differ.")

            if len(record.vector) != manifest["dimension"] or not all(
                math.isfinite(value) for value in record.vector
            ):
                raise ValueError("Invalid embedding dimension or non-finite vector.")

    return kg


async def import_reports(
    args: argparse.Namespace,
) -> None:
    """Upsert a complete exported bundle into a local graph."""
    from am_diag.api import Workspace

    root = Path(args.bundle)

    manifest = json.loads((root / "manifest.json").read_text())

    summary = json.loads((root / "summary.json").read_text())

    paths = sorted((root / "studies").glob("*.json"))

    if summary["status"] != "complete" or len(paths) != manifest["expected_reports"]:
        raise ValueError("Import requires a complete bundle with all expected studies.")

    if manifest["schema"] != SCHEMA.fingerprint():
        raise ValueError("The bundle ontology differs from the local ontology.")

    seen = set()

    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))

        uid = payload["study_id"]

        if path.stem != uid or uid in seen or not uid.isascii() or not uid.isdigit():
            raise ValueError(f"Invalid or repeated study identifier in {path.name}")

        seen.add(uid)
        validate_payload(payload, manifest)

    print(
        f"Validated all {len(paths)} study files before import.",
        flush=True,
    )

    async with Workspace.open() as workspace:
        record = await workspace.graphs.get(args.graph)

        if (
            record.vector.embedding_model != manifest["embedding_model"]
            or record.vector.dim != manifest["dimension"]
            or record.graph_schema.fingerprint() != manifest["schema"]
        ):
            raise ValueError(
                "The graph schema or embedding configuration differs from the bundle."
            )

        graph = workspace.graph(args.graph)

        await graph.graph_store.health_check()
        await graph.graph_store.setup_schema(SCHEMA)

        for name in graph.collections.values():
            await graph.vector_store.ensure_collection(
                name,
                manifest["dimension"],
            )

        seen = set()

        for index, path in enumerate(paths, 1):
            payload = json.loads(path.read_text(encoding="utf-8"))

            if path.stem != payload["study_id"] or path.stem in seen:
                raise ValueError(f"Invalid or repeated study identifier in {path.name}")

            seen.add(path.stem)

            kg = validate_payload(payload, manifest)

            await graph.graph_store.write_knowledge_graph(kg)

            for kind, rows in payload["vectors"].items():
                records = [VectorRecord.model_validate(row) for row in rows]

                await graph.vector_store.upsert(
                    graph.collections[kind],
                    records,
                )

            if index % 100 == 0 or index == len(paths):
                print(
                    f"Imported {index}/{len(paths)} studies",
                    flush=True,
                )

    print("Text graph import completed. Clinical assertions remain unreviewed.")


def main() -> None:
    """Run the cloud exporter or the local importer."""
    parser = argparse.ArgumentParser(description=__doc__)

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    export = commands.add_parser("export")
    export.add_argument("--reports-dir", required=True)
    export.add_argument("--output", required=True)
    export.add_argument(
        "--expected-count",
        type=int,
        default=3826,
    )

    importer = commands.add_parser("import")
    importer.add_argument("--bundle", required=True)
    importer.add_argument("--graph", default="iu_text")

    args = parser.parse_args()

    asyncio.run(
        export_reports(args) if args.command == "export" else import_reports(args)
    )


if __name__ == "__main__":
    main()
