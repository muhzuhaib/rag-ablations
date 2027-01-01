# Ablations

<!-- Written by `python -m rag_ablations.ablation`. Edits here are overwritten. -->

One change at a time, each measured against the same baseline (BM25, k1=1.2 b=0.75,
stemmed, title and text) on the same queries. The list of experiments is fixed and every row
is published, whatever it shows.

A variant is called better or worse only when the 95% interval of the per-query nDCG@10
difference (paired bootstrap, 10,000 resamples) excludes zero. With this many comparisons
about one row in twenty would cross that line by chance, so a single surprising row is a
question and a pattern across corpora is an answer.

**6 of 257 experiments measured:** 3 better, 3 worse, 0 with no clear difference.

## BM25 parameters

1 of 50 measured: 0 better, 1 worse, 0 with no clear difference.

| Corpus | Variant | nDCG@10 | Baseline | Difference | 95% interval | Recall@100 | ms/query | Verdict |
|---|---|---:|---:|---:|---|---:|---:|---|
| FiQA | BM25 b=0.0 | 0.1582 | 0.2497 | -0.0915 | -0.1091 to -0.0743 | 0.4419 | 0.4 | worse |

## Chunking, BM25 over the chunks

1 of 45 measured: 0 better, 1 worse, 0 with no clear difference.

| Corpus | Variant | nDCG@10 | Baseline | Difference | 95% interval | Recall@100 | ms/query | Verdict |
|---|---|---:|---:|---:|---|---:|---:|---|
| SciFact | BM25, 64-word windows, 16 overlap | 0.6523 | 0.6862 | -0.0339 | -0.0549 to -0.0135 | 0.9059 | 0.3 | worse |

## Dense encoders

1 of 45 measured: 0 better, 1 worse, 0 with no clear difference.

| Corpus | Variant | nDCG@10 | Baseline | Difference | 95% interval | Recall@100 | ms/query | Verdict |
|---|---|---:|---:|---:|---|---:|---:|---|
| ArguAna | Dense e5-small-v2 | 0.4189 | 0.4839 | -0.0650 | -0.0838 to -0.0462 | 0.9239 | 112.5 | worse |

## Hybrid fusion

3 of 30 measured: 3 better, 0 worse, 0 with no clear difference.

| Corpus | Variant | nDCG@10 | Baseline | Difference | 95% interval | Recall@100 | ms/query | Verdict |
|---|---|---:|---:|---:|---|---:|---:|---|
| ArguAna | BM25 + all-MiniLM-L6-v2, RRF k=100 | 0.5345 | 0.4839 | +0.0506 | +0.0395 to +0.0617 | 0.9836 | 71.3 | better |
| NFCorpus | BM25 + all-MiniLM-L6-v2, RRF k=30 | 0.3536 | 0.3219 | +0.0317 | +0.0188 to +0.0450 | 0.3213 | 18.9 | better |
| NFCorpus | BM25 + e5-small-v2, RRF k=60 | 0.3500 | 0.3219 | +0.0281 | +0.0162 to +0.0404 | 0.3067 | 40.6 | better |
