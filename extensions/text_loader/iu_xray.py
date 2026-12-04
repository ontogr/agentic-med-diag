"""Read exported IU X-ray reports as batches of corpus documents."""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, ClassVar

from am_diag.common.data_models import Document
from am_diag.loaders.corpus.base import CorpusLoader


REPORT_PATTERN = re.compile(
    r"\AINDICATION:\n(?P<indication>.*?)\n\n"
    r"FINDINGS:\n(?P<findings>.*?)\n\n"
    r"IMPRESSION:\n(?P<impression>.*)\Z",
    re.DOTALL,
)


class IUXrayCorpusLoader(CorpusLoader):
    """Stream local TXT reports using the shared IU X-ray exchange format.

    Each filename stem is the original study identifier. Document identity is
    derived by the upstream model from the source and external identifier.
    Files are read without downloading data or contacting a model or database.

    Args:
        reports_dir: Folder containing the exported UTF-8 report files.

    Raises:
        FileNotFoundError: The reports folder does not exist.
    """

    corpus_name: ClassVar[str] = "iu_xray_reference_report"
    hf_repo: ClassVar[str] = "ykumards/open-i"

    def __init__(self, reports_dir: str | Path) -> None:
        """Bind the loader to an existing reports folder."""
        self.reports_dir = Path(reports_dir)

        if not self.reports_dir.is_dir():
            raise FileNotFoundError(f"Reports folder not found: {self.reports_dir}")

    def _row_to_document(
        self,
        row: dict[str, Any],
    ) -> Document:
        """Validate one exported report and preserve its source text."""
        study_id = row["study_id"]
        text = row["text"]
        source_file = row["source_file"]

        if not re.fullmatch(r"[0-9]+", study_id):
            raise ValueError(f"Invalid study identifier in {source_file}")

        match = REPORT_PATTERN.fullmatch(text)

        if match is None:
            raise ValueError(f"Invalid report headings or order in {source_file}")

        if not any(value.strip() for value in match.groupdict().values()):
            raise ValueError(f"Report has no clinical text: {source_file}")

        return Document(
            text=text,
            source=self.corpus_name,
            external_id=study_id,
            title=f"IU X-ray report {study_id}",
            properties={
                "dataset": "iu",
                "study_id": study_id,
                "source_type": "reference_report",
                "modality": "text",
                "source_file": source_file,
            },
        )

    def _report_paths(self) -> list[Path]:
        """Return report paths in a stable filename order."""
        paths = sorted(
            path for path in self.reports_dir.glob("*.txt") if path.is_file()
        )

        if not paths:
            raise FileNotFoundError(f"No TXT reports found in {self.reports_dir}")

        return paths

    def _load_batch(
        self,
        paths: list[Path],
    ) -> list[Document]:
        """Read and validate a batch in the worker thread."""
        return [
            self._row_to_document(
                {
                    "study_id": path.stem,
                    "text": path.read_text(encoding="utf-8"),
                    "source_file": f"iu/reports/{path.name}",
                }
            )
            for path in paths
        ]

    async def astream(
        self,
        batch_size: int = 100,
        offset: int = 0,
        limit: int | None = None,
    ) -> AsyncIterator[list[Document]]:
        """Yield document batches without blocking file reads.

        Args:
            batch_size: Maximum documents in each yielded batch.
            offset: Files to skip in the stable filename order.
            limit: Maximum files to read, or None for all remaining.

        Yields:
            Batches of validated upstream Document objects.

        Raises:
            ValueError: A parameter, identifier, or report is invalid.
            FileNotFoundError: No TXT report files are available.
            UnicodeError: A report cannot be read as UTF-8.
        """
        if batch_size <= 0 or offset < 0 or (limit is not None and limit < 0):
            raise ValueError("Use batch_size > 0, offset >= 0, and limit >= 0.")

        if limit == 0:
            return

        paths = await asyncio.to_thread(self._report_paths)

        stop = None if limit is None else offset + limit
        paths = paths[offset:stop]

        for start in range(0, len(paths), batch_size):
            batch_paths = paths[start : start + batch_size]

            yield await asyncio.to_thread(
                self._load_batch,
                batch_paths,
            )
