# Ablations

<!-- Written by `python -m rag_ablations.ablation`. Edits here are overwritten. -->

One change at a time, each measured against the same baseline (BM25, k1=1.2 b=0.75,
stemmed, title and text) on the same queries. The list of experiments is fixed and every row
is published, whatever it shows.

A variant is called better or worse only when the 95% interval of the per-query nDCG@10
difference (paired bootstrap, 10,000 resamples) excludes zero. With this many comparisons
about one row in twenty would cross that line by chance, so a single surprising row is a
question and a pattern across corpora is an answer.

**1 of 257 experiments measured:** 1 better, 0 worse, 0 with no clear difference.

## Hybrid fusion

1 of 30 measured: 1 better, 0 worse, 0 with no clear difference.

| Corpus | Variant | nDCG@10 | Baseline | Difference | 95% interval | Recall@100 | ms/query | Verdict |
|---|---|---:|---:|---:|---|---:|---:|---|
| NFCorpus | BM25 + e5-small-v2, RRF k=60 | 0.3500 | 0.3219 | +0.0281 | +0.0162 to +0.0404 | 0.3067 | 40.6 | better |
