"""Validate an entire exported IU X-ray corpus without ingestion."""

from __future__ import annotations

import argparse
import asyncio
import json

from extensions.text_loader.iu_xray import IUXrayCorpusLoader


async def check_reports(
    reports_dir: str,
    expected_count: int,
) -> None:
    """Read every report and check that study identities are unique.

    Args:
        reports_dir: Folder containing the exported report files.
        expected_count: Usable report count from the export summary.

    Raises:
        ValueError: Identifiers repeat or the document count differs.
    """
    loader = IUXrayCorpusLoader(reports_dir)

    seen = set()
    first_document = None
    batch_count = 0

    async for batch in loader.astream(batch_size=100):
        batch_count += 1

        for document in batch:
            study_id = document.external_id

            if study_id in seen:
                raise ValueError(f"Repeated study identifier: {study_id}")

            seen.add(study_id)

            if first_document is None:
                first_document = document

    if len(seen) != expected_count:
        raise ValueError(f"Expected {expected_count} documents; loaded {len(seen)}.")

    print(f"Documents loaded: {len(seen)}")
    print(f"Batches: {batch_count}")
    print("Duplicate study identifiers: 0")

    if first_document is not None:
        print("First document metadata:")
        print(
            json.dumps(
                first_document.properties,
                indent=2,
            )
        )

    print("Loader validation completed. No graph ingestion was performed.")


def main() -> None:
    """Read command arguments and validate the report folder."""
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--reports-dir",
        required=True,
    )

    parser.add_argument(
        "--expected-count",
        type=int,
        required=True,
    )

    args = parser.parse_args()

    asyncio.run(
        check_reports(
            args.reports_dir,
            args.expected_count,
        )
    )


if __name__ == "__main__":
    main()
