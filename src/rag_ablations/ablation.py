"""One design choice at a time, on five corpora, against one baseline.

The README tables compare a handful of whole systems. This module holds the
longer list: every parameter, analyzer, chunk size, encoder and reranker worth
asking about, each changed on its own and measured against the same BM25
baseline on the same queries.

    python -m rag_ablations.ablation list
    python -m rag_ablations.ablation run scifact-bm25-k1-2.0

Two things separate a row here from a pair of averages:

* **The difference is tested per query.** Both systems answer the same queries,
  so the per-query differences are resampled to give a 95% interval. A variant
  is called better or worse only when that interval excludes zero.
* **The list is fixed.** Every experiment in `plan()` is published whatever it
  shows, so a run of unflattering rows cannot be dropped quietly.

The plan is worked through on weekdays by `.github/workflows/ablations.yml`.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import random
import sys
import time
from collections import Counter
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from . import chunking, corpus, paths
from .benchmark import retrieve
from .chunking import Chunked
from .metrics import evaluate, ndcg_per_query
from .retrievers import BM25, RRF, Dense, Reranked

TITLES = {
    "scifact": "SciFact",
    "nfcorpus": "NFCorpus",
    "arguana": "ArguAna",
    "fiqa": "FiQA",
    "scidocs": "SCIDOCS",
}

FAMILIES = {
    "bm25": "BM25 parameters",
    "analyzer": "Stemming and stopwords",
    "fields": "Which fields are indexed",
    "chunking": "Chunking, BM25 over the chunks",
    "dense": "Dense encoders",
    "dense-chunking": "Chunking, dense over the chunks",
    "hybrid": "Hybrid fusion",
    "rerank": "Cross-encoder reranking",
}

VIEWS: dict[str, Callable[[corpus.Document], str]] = {
    "title and text": lambda d: d.content,
    "text": lambda d: d.text,
    "title": lambda d: d.title,
    "title twice and text": lambda d: f"{d.title}\n\n{d.content}",
}

# The families that need no model, so nothing has to be downloaded and each one
# takes a minute or two. RESERVE of them are kept for the days a model fails.
QUICK = frozenset({"bm25", "analyzer", "fields", "chunking"})
RESERVE = 25

# How many experiments the scheduled job runs: one group per week, one digit per
# day from Monday to Friday. Drawn at random once and then fixed, never leaving
# so many days without a run that GitHub drops the cached corpora.
FIRST_DAY = date(2026, 12, 21)
LAST_DAY = date(2027, 12, 31)
_WEEKS = """
    11010 01101 21012 10010 01001 02112 00220 11111 01001 01212 00111 10001 21101
    12111 10112 01002 20100 12002 12210 01212 02011 01002 10120 11001 02110 01200
    20211 00100 10011 11001 01001 01001 00110 21211 11120 12212 00201 10102 11011
    12001 02110 01002 10010 11012 20111 11100 10001 01101 20100 10102 01102 00220
    11011 12001
""".split()


@dataclass(frozen=True)
class Experiment:
    """One change to the baseline, on one corpus."""

    id: str
    family: str
    dataset: str
    variant: str
    build: Callable[[], object]
    fields: str = "title and text"


# ------------------------------------------------------------------- the plan

_BGE_QUERY = "Represent this sentence for searching relevant passages: "

# Name in the table, model id, and the prefixes the model card asks for.
_ENCODERS = (
    ("all-MiniLM-L6-v2", "sentence-transformers/all-MiniLM-L6-v2", "", ""),
    ("all-MiniLM-L12-v2", "sentence-transformers/all-MiniLM-L12-v2", "", ""),
    ("multi-qa-MiniLM-L6", "sentence-transformers/multi-qa-MiniLM-L6-cos-v1", "", ""),
    ("msmarco-MiniLM-L6", "sentence-transformers/msmarco-MiniLM-L6-cos-v5", "", ""),
    ("paraphrase-MiniLM-L3", "sentence-transformers/paraphrase-MiniLM-L3-v2", "", ""),
    ("bge-small-en-v1.5", "BAAI/bge-small-en-v1.5", _BGE_QUERY, ""),
    ("e5-small-v2", "intfloat/e5-small-v2", "query: ", "passage: "),
    ("gte-small", "thenlper/gte-small", "", ""),
    ("arctic-embed-xs", "Snowflake/snowflake-arctic-embed-xs", _BGE_QUERY, ""),
)

_RERANKERS = (
    ("TinyBERT-L2", "cross-encoder/ms-marco-TinyBERT-L2-v2", (20, 100)),
    ("MiniLM-L2", "cross-encoder/ms-marco-MiniLM-L2-v2", (20, 100)),
    ("MiniLM-L4", "cross-encoder/ms-marco-MiniLM-L4-v2", (20,)),
    ("MiniLM-L6", "cross-encoder/ms-marco-MiniLM-L6-v2", (10, 20, 50)),
    ("MiniLM-L12", "cross-encoder/ms-marco-MiniLM-L12-v2", (20,)),
)


def _encoder(name: str) -> Dense:
    _, model, query_prefix, doc_prefix = next(row for row in _ENCODERS if row[0] == name)
    return Dense(model, query_prefix=query_prefix, doc_prefix=doc_prefix, name=name)


def _variants() -> list[Experiment]:
    """Every change, before it is crossed with the corpora."""
    rows: list[Experiment] = []

    def add(slug: str, family: str, variant: str, build, fields: str = "title and text"):
        rows.append(Experiment(slug, family, "", variant, build, fields))

    for k1 in (0.6, 0.9, 1.5, 2.0, 3.0):
        add(f"bm25-k1-{k1}", "bm25", f"BM25 k1={k1}", lambda k1=k1: BM25(k1=k1))
    for b in (0.0, 0.3, 0.5, 1.0):
        add(f"bm25-b-{b}", "bm25", f"BM25 b={b}", lambda b=b: BM25(b=b))
    add("bm25-k1-0.9-b-0.4", "bm25", "BM25 k1=0.9 b=0.4", lambda: BM25(k1=0.9, b=0.4))

    add("no-stemming", "analyzer", "BM25, no stemming", lambda: BM25(stem=False))
    add("keep-stopwords", "analyzer", "BM25, stopwords kept", lambda: BM25(drop_stopwords=False))
    add(
        "raw-tokens",
        "analyzer",
        "BM25, no stemming, stopwords kept",
        lambda: BM25(stem=False, drop_stopwords=False),
    )

    add("text-only", "fields", "BM25, text only", BM25, "text")
    add("title-only", "fields", "BM25, title only", BM25, "title")
    add("title-twice", "fields", "BM25, title counted twice", BM25, "title twice and text")

    for size, overlap in ((32, 8), (64, 16), (128, 0), (128, 32), (128, 64), (256, 64)):
        add(
            f"chunk-w{size}-o{overlap}",
            "chunking",
            f"BM25, {size}-word windows, {overlap} overlap",
            lambda size=size, overlap=overlap: Chunked(BM25(), chunking.fixed_window(size, overlap)),
        )
    for per_chunk, stride in ((1, 1), (3, 2), (5, 3)):
        add(
            f"chunk-s{per_chunk}-{stride}",
            "chunking",
            f"BM25, {per_chunk}-sentence windows, stride {stride}",
            lambda per_chunk=per_chunk, stride=stride: Chunked(
                BM25(), chunking.sentences(per_chunk, stride)
            ),
        )

    for name, *_ in _ENCODERS:
        add(f"dense-{name.lower()}", "dense", f"Dense {name}", lambda name=name: _encoder(name))

    add(
        "dense-chunk-w64-o16",
        "dense-chunking",
        "Dense all-MiniLM-L6-v2, 64-word windows, 16 overlap",
        lambda: Chunked(_encoder("all-MiniLM-L6-v2"), chunking.fixed_window(64, 16)),
    )
    add(
        "dense-chunk-w128-o32",
        "dense-chunking",
        "Dense all-MiniLM-L6-v2, 128-word windows, 32 overlap",
        lambda: Chunked(_encoder("all-MiniLM-L6-v2"), chunking.fixed_window(128, 32)),
    )
    add(
        "dense-chunk-s3-2",
        "dense-chunking",
        "Dense all-MiniLM-L6-v2, 3-sentence windows, stride 2",
        lambda: Chunked(_encoder("all-MiniLM-L6-v2"), chunking.sentences(3, 2)),
    )

    for name in ("all-MiniLM-L6-v2", "bge-small-en-v1.5", "e5-small-v2"):
        add(
            f"hybrid-{name.lower()}",
            "hybrid",
            f"BM25 + {name}, RRF k=60",
            lambda name=name: RRF([BM25(), _encoder(name)]),
        )
    for rrf_k in (10, 30, 100):
        add(
            f"hybrid-rrf-{rrf_k}",
            "hybrid",
            f"BM25 + all-MiniLM-L6-v2, RRF k={rrf_k}",
            lambda rrf_k=rrf_k: RRF([BM25(), _encoder("all-MiniLM-L6-v2")], rrf_k=rrf_k),
        )

    for name, model, depths in _RERANKERS:
        for depth in depths:
            add(
                f"rerank-{name.lower()}-d{depth}",
                "rerank",
                f"BM25, top {depth} reranked by {name}",
                lambda model=model, depth=depth: Reranked(BM25(), model, depth=depth),
            )
    return rows


def plan() -> list[Experiment]:
    """Every experiment, in a fixed order."""
    return [
        replace(variant, id=f"{dataset}-{variant.id}", dataset=dataset)
        for variant in _variants()
        for dataset in TITLES
        # FiQA is forum posts, which have no titles to index or leave out.
        if not (variant.family == "fields" and dataset == "fiqa")
    ]


# --------------------------------------------------------------- the schedule


def ablations_dir() -> Path:
    return paths.results_dir() / "ablations"


def report_path() -> Path:
    return paths.project_root() / "docs" / "ablations.md"


def records() -> list[dict]:
    """Every stored result, oldest first."""
    found = [json.loads(p.read_text(encoding="utf-8")) for p in ablations_dir().glob("*.json")]
    return sorted(found, key=lambda r: (r["date"], r["id"]))


def quota(day: date) -> int:
    """How many experiments the schedule runs on a day: none, one or two.

    Read from a fixed table, so every attempt on the same day gets the same
    answer. Weekends are always zero.
    """
    if not FIRST_DAY <= day <= LAST_DAY or day.weekday() >= 5:
        return 0
    return int(_WEEKS[(day - FIRST_DAY).days // 7][day.weekday()])


def due(day: date) -> int:
    """How many of today's experiments are still to run."""
    done = sum(record["date"] == day.isoformat() for record in records())
    return max(quota(day) - done, 0)


def pick(day: date, skip: Collection[str] = (), *, quick: bool = False) -> Experiment | None:
    """An experiment with no result yet, or None when the plan is finished.

    Drawn at random rather than taken from the front, so one experiment that
    cannot run (a model that has been withdrawn, say) does not stand in front
    of all the others for ever.

    ``quick`` asks for one without a model, for a day on which a model has
    already failed or the time is short. Otherwise the last RESERVE of those are
    left alone while there is anything else to run.
    """
    done = {path.stem for path in ablations_dir().glob("*.json")}
    open_ = [e for e in plan() if e.id not in done and e.id not in skip]
    if not open_:
        return None
    without_model = [e for e in open_ if e.family in QUICK]
    if quick:
        open_ = without_model or open_
    elif len(without_model) <= RESERVE:
        open_ = [e for e in open_ if e.family not in QUICK] or open_
    return random.Random(f"{day.isoformat()} {len(done)}").choice(open_)


# --------------------------------------------------------------- the verdicts


def paired_bootstrap(
    baseline: Mapping[str, float],
    variant: Mapping[str, float],
    *,
    resamples: int = 10_000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """The mean per-query difference and its 95% interval.

    Queries are resampled with replacement and the difference re-averaged each
    time. Pairing matters: queries differ from one another far more than two
    systems differ on the same query, so comparing two separate averages would
    bury most real effects.
    """
    differences = np.array([variant[q] - baseline[q] for q in sorted(baseline)])
    rng = np.random.default_rng(seed)
    means = np.empty(resamples)
    # In blocks, so 10,000 resamples of 1,400 queries stay within a few MB.
    for start in range(0, resamples, 500):
        stop = min(start + 500, resamples)
        rows = rng.integers(0, len(differences), size=(stop - start, len(differences)))
        means[start:stop] = differences[rows].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(differences.mean()), float(low), float(high)


def verdict(low: float, high: float) -> str:
    if low > 0:
        return "better"
    if high < 0:
        return "worse"
    return "no clear difference"


# ----------------------------------------------------------------- the runner


def _measure(retriever, dataset: corpus.Dataset, fields: str) -> tuple[dict, dict[str, float]]:
    started = time.perf_counter()
    retriever.index(
        [d.doc_id for d in dataset.documents], [VIEWS[fields](d) for d in dataset.documents]
    )
    index_seconds = time.perf_counter() - started

    started = time.perf_counter()
    found = retrieve(retriever, dataset)
    query_seconds = time.perf_counter() - started

    row = {
        **evaluate(dataset.qrels, found),
        "index_seconds": round(index_seconds, 2),
        "ms_per_query": round(1000 * query_seconds / max(len(found), 1), 2),
    }
    return row, ndcg_per_query(dataset.qrels, found)


def _versions() -> dict[str, str]:
    """What the numbers were produced on, leaving out what is not installed."""
    versions = {"python": sys.version.split()[0], "platform": platform.platform()}
    for package in ("numpy", "snowballstemmer", "sentence-transformers", "transformers", "torch"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def run(experiment: Experiment, dataset: corpus.Dataset, day: date) -> dict:
    """Measure one experiment and the baseline on the same queries."""
    baseline, baseline_scores = _measure(BM25(), dataset, "title and text")
    variant, variant_scores = _measure(experiment.build(), dataset, experiment.fields)
    delta, low, high = paired_bootstrap(baseline_scores, variant_scores)
    changes = [variant_scores[q] - baseline_scores[q] for q in baseline_scores]
    return {
        "id": experiment.id,
        "date": day.isoformat(),
        "family": experiment.family,
        "dataset": experiment.dataset,
        "documents": len(dataset.documents),
        "queries": len(baseline_scores),
        "name": experiment.variant,
        "baseline": {"name": "BM25 k1=1.2 b=0.75, stemmed", **baseline},
        "variant": variant,
        "delta": delta,
        "ci95": [low, high],
        "verdict": verdict(low, high),
        "improved": sum(c > 0 for c in changes),
        "hurt": sum(c < 0 for c in changes),
        "environment": _versions(),
    }


def message(record: dict) -> str:
    """The commit message for one result: the finding first, the evidence below."""
    low, high = record["ci95"]
    return (
        f"{TITLES[record['dataset']]}, {record['name']}: "
        f"nDCG@10 {record['variant']['ndcg@10']:.4f} "
        f"({record['delta']:+.4f}, {record['verdict']})\n\n"
        f"The BM25 baseline scores {record['baseline']['ndcg@10']:.4f} on the same "
        f"{record['queries']:,} queries. The 95% interval of the difference is "
        f"{low:+.4f} to {high:+.4f}: {record['improved']} queries improved and "
        f"{record['hurt']} got worse. Recall@100 is {record['variant']['recall@100']:.4f} "
        f"against {record['baseline']['recall@100']:.4f}.\n"
    )


# ----------------------------------------------------------------- the report


def _tally(rows: list[dict]) -> str:
    counts = Counter(row["verdict"] for row in rows)
    return (
        f"{counts['better']} better, {counts['worse']} worse, "
        f"{counts['no clear difference']} with no clear difference"
    )


def report(done: list[dict]) -> str:
    """The whole of docs/ablations.md, rebuilt from the stored results."""
    planned = plan()
    lines = [
        "# Ablations",
        "",
        "<!-- Written by `python -m rag_ablations.ablation`. Edits here are overwritten. -->",
        "",
        "One change at a time, each measured against the same baseline (BM25, k1=1.2 b=0.75,",
        "stemmed, title and text) on the same queries. The list of experiments is fixed and every row",
        "is published, whatever it shows.",
        "",
        "A variant is called better or worse only when the 95% interval of the per-query nDCG@10",
        "difference (paired bootstrap, 10,000 resamples) excludes zero. With this many comparisons",
        "about one row in twenty would cross that line by chance, so a single surprising row is a",
        "question and a pattern across corpora is an answer.",
        "",
        f"**{len(done)} of {len(planned)} experiments measured:** {_tally(done)}.",
        "",
    ]
    for family, title in FAMILIES.items():
        rows = [row for row in done if row["family"] == family]
        if not rows:
            continue
        total = sum(e.family == family for e in planned)
        lines += [
            f"## {title}",
            "",
            f"{len(rows)} of {total} measured: {_tally(rows)}.",
            "",
            "| Corpus | Variant | nDCG@10 | Baseline | Difference | 95% interval | Recall@100 | ms/query | Verdict |",
            "|---|---|---:|---:|---:|---|---:|---:|---|",
        ]
        for row in sorted(rows, key=lambda r: (r["name"], list(TITLES).index(r["dataset"]))):
            low, high = row["ci95"]
            lines.append(
                f"| {TITLES[row['dataset']]} | {row['name']} | {row['variant']['ndcg@10']:.4f} "
                f"| {row['baseline']['ndcg@10']:.4f} | {row['delta']:+.4f} "
                f"| {low:+.4f} to {high:+.4f} | {row['variant']['recall@100']:.4f} "
                f"| {row['variant']['ms_per_query']:.1f} | {row['verdict']} |"
            )
        lines.append("")
    return "\n".join(lines)


def save(record: dict) -> Path:
    """Store one result and rebuild the report from all of them."""
    target = ablations_dir() / f"{record['id']}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    report_path().parent.mkdir(parents=True, exist_ok=True)
    report_path().write_text(report(records()), encoding="utf-8")
    return target


# ---------------------------------------------------------------- the command


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m rag_ablations.ablation", description="Run the planned ablations."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="every experiment, and which are done")
    commands.add_parser("report", help="rebuild docs/ablations.md")
    commands.add_parser("due", help="how many the schedule still has to run today")
    choose = commands.add_parser("pick", help="the id of an experiment with no result yet")
    choose.add_argument("--skip", default="", help="space-separated ids to leave out")
    choose.add_argument("--quick", action="store_true", help="one that needs no model")
    execute = commands.add_parser("run", help="run one experiment and store its result")
    execute.add_argument("id")
    execute.add_argument("--message", type=Path, help="also write a commit message here")
    args = parser.parse_args(argv)
    today = datetime.now(timezone.utc).date()

    if args.command == "list":
        done = {record["id"]: record["verdict"] for record in records()}
        for experiment in plan():
            print(f"{experiment.id:<45} {done.get(experiment.id, '')}".rstrip())
    elif args.command == "report":
        report_path().write_text(report(records()), encoding="utf-8")
    elif args.command == "due":
        print(due(today))
    elif args.command == "pick":
        choice = pick(today, args.skip.split(), quick=args.quick)
        print(choice.id if choice else "")
    else:
        experiment = next((e for e in plan() if e.id == args.id), None)
        if experiment is None:
            parser.error(f"no experiment called {args.id!r}; see the list command")
        record = run(experiment, corpus.load(experiment.dataset), today)
        # The day it finished, which for a long run is not always the day it started.
        record["date"] = datetime.now(timezone.utc).date().isoformat()
        save(record)
        print(message(record), end="")
        if args.message:
            args.message.write_text(message(record), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
