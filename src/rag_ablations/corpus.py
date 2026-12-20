"""BEIR corpus loading.

Only the stdlib is used to fetch and parse datasets: no `datasets`, no
`beir`. Those pull a large dependency tree for what is, in the end, three
files of JSONL and TSV, and every extra dependency is another way for a
reviewer's `pip install` to fail.

Datasets are cached under `data/` and never re-downloaded.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import shutil
import ssl
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import certifi

from . import paths

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"

# Deliberately small corpora. All of them fit in memory and embed on a CPU,
# which is what keeps the benchmark reproducible without a GPU.
DATASETS = {
    "scifact": "Scientific claim verification. 5k abstracts, 300 test claims.",
    "nfcorpus": "Medical information retrieval. 3.6k docs, 323 test queries.",
    "arguana": "Counter-argument retrieval. 8.7k arguments, 1,406 test queries.",
    "fiqa": "Financial question answering. 58k posts, 648 test queries.",
    "scidocs": "Citation prediction. 26k papers, 1,000 test queries.",
}

# ArguAna asks for the counter to an argument that is itself in the corpus, so
# every query would retrieve its own text first. BEIR drops that hit before
# scoring, and so does the benchmark.
QUERIES_ARE_DOCUMENTS = frozenset({"arguana"})

# SHA-256 of each published archive. A download that does not match is
# rejected before anything is unpacked, so a corrupted transfer or a changed
# file on the mirror cannot silently become the corpus every figure rests on.
SHA256 = {
    "scifact": "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165",
    "nfcorpus": "efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b",
    "arguana": "cfdf79adce27a401b3cd3ea267903134dbfab2c6afeb95d7fe5724a00bf7557b",
    "fiqa": "32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02",
    "scidocs": "96640201687767c9b1fcc5af7a80b90fb325b37fa25329c2586c25edcfa17ef1",
}


class ChecksumError(RuntimeError):
    """A downloaded archive did not match its published SHA-256."""

def _default_data_dir() -> Path:
    """Resolved per call, not at import, so a test or CI can move it."""
    return paths.data_dir()


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str

    @property
    def content(self) -> str:
        """Title and body joined, because BEIR's own baselines index both."""
        return f"{self.title}\n\n{self.text}".strip()


@dataclass(frozen=True)
class Dataset:
    name: str
    documents: list[Document]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]
    queries_are_documents: bool = False

    def __repr__(self) -> str:  # pragma: no cover - convenience only
        return (
            f"Dataset({self.name!r}, {len(self.documents)} docs, "
            f"{len(self.queries)} queries)"
        )


ATTEMPTS = 4


def _fetch(url: str, archive: Path) -> str:
    """Download to ``archive`` and return its SHA-256, riding out a bad connection.

    The corpora live on one university server that now and then stops answering.
    A benchmark that gives up on the first timeout fails for a reason that has
    nothing to do with what it measures.
    """
    # Python does not use the operating system trust store on Windows and does
    # not chase AIA links to fetch missing intermediate certificates, so the
    # default context fails on hosts that browsers and curl accept. Pinning
    # certifi's bundle makes the download behave the same on every platform.
    context = ssl.create_default_context(cafile=certifi.where())

    for attempt in range(1, ATTEMPTS + 1):
        digest = hashlib.sha256()
        try:
            with urllib.request.urlopen(url, context=context, timeout=60) as response:
                with archive.open("wb") as fh:
                    for block in iter(lambda: response.read(1 << 20), b""):
                        digest.update(block)
                        fh.write(block)
            return digest.hexdigest()
        except (OSError, http.client.HTTPException) as exc:
            refused = isinstance(exc, urllib.error.HTTPError) and exc.code < 500
            if refused or attempt == ATTEMPTS:
                raise
            time.sleep(5 * 3 ** (attempt - 1))
    raise AssertionError("unreachable")


def download(name: str, data_dir: Path | None = None) -> Path:
    """Fetch and unzip a BEIR dataset, returning its directory. Idempotent."""
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}. Known: {sorted(DATASETS)}")

    root = data_dir or _default_data_dir()
    target = root / name
    if target.exists():
        return target

    root.mkdir(parents=True, exist_ok=True)
    archive = root / f"{name}.zip.part"

    digest = _fetch(BEIR_URL.format(name=name), archive)

    if digest != SHA256[name]:
        archive.unlink()
        raise ChecksumError(
            f"{name}.zip has SHA-256 {digest}, expected {SHA256[name]}. "
            "The download was discarded; nothing was unpacked."
        )

    # Extract to a temporary directory first so an interrupted run cannot leave
    # a half-populated dataset that the `target.exists()` check would then
    # treat as a valid cache.
    staging = root / f".{name}.staging"
    if staging.exists():
        shutil.rmtree(staging)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(staging)
    (staging / name).rename(target)

    shutil.rmtree(staging, ignore_errors=True)
    archive.unlink()
    return target


def _read_jsonl(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def load(name: str, split: str = "test", data_dir: Path | None = None) -> Dataset:
    """Load a BEIR dataset, downloading it on first use.

    Queries are filtered to those that actually appear in the qrels for the
    split. BEIR ships the full query file regardless of split, and scoring
    queries with no judgments would silently dilute every metric.
    """
    directory = download(name, data_dir)

    documents = [
        Document(
            doc_id=row["_id"],
            title=row.get("title", ""),
            text=row.get("text", ""),
        )
        for row in _read_jsonl(directory / "corpus.jsonl")
    ]

    qrels: dict[str, dict[str, int]] = {}
    with (directory / "qrels" / f"{split}.tsv").open(encoding="utf-8") as fh:
        header = next(fh)
        if not header.lower().startswith("query-id"):
            fh.seek(0)
        for line in fh:
            if not line.strip():
                continue
            query_id, doc_id, score = line.split("\t")[:3]
            gain = int(score)
            if gain > 0:
                qrels.setdefault(query_id, {})[doc_id] = gain

    queries = {
        row["_id"]: row["text"]
        for row in _read_jsonl(directory / "queries.jsonl")
        if row["_id"] in qrels
    }

    return Dataset(
        name=name,
        documents=documents,
        queries=queries,
        qrels=qrels,
        queries_are_documents=name in QUERIES_ARE_DOCUMENTS,
    )
