"""The run loop every table is built from."""

from rag_ablations import benchmark, corpus
from rag_ablations.retrievers import BM25


def a_dataset(**changes):
    documents = [
        corpus.Document("a", "", "school uniforms reduce bullying"),
        corpus.Document("b", "", "school uniforms do not reduce bullying at all"),
        corpus.Document("c", "", "tax policy"),
    ]
    values = dict(
        name="arguana",
        documents=documents,
        queries={"a": documents[0].text},
        qrels={"a": {"b": 1}},
    )
    return corpus.Dataset(**{**values, **changes})


def index(dataset):
    return BM25().index([d.doc_id for d in dataset.documents], [d.content for d in dataset.documents])


def test_a_query_that_is_a_document_does_not_retrieve_itself():
    # Every ArguAna query is an argument from the corpus. Left in, it always
    # takes rank 1 and pushes the counter-argument down to rank 2.
    dataset = a_dataset(queries_are_documents=True)
    assert benchmark.retrieve(index(dataset), dataset)["a"] == ["b"]


def test_other_corpora_keep_a_document_that_shares_the_query_id():
    dataset = a_dataset()
    assert benchmark.retrieve(index(dataset), dataset)["a"] == ["a", "b"]
