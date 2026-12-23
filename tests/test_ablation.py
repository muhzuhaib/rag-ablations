"""The ablation plan, the paired test behind each verdict, and the generated report.

Nothing here downloads a corpus or a model: the runner is exercised on a small
in-memory dataset through the same code path the scheduled job uses.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import date, timedelta

import pytest

from rag_ablations import ablation, corpus
from rag_ablations.retrievers import BM25

MONDAY = date(2027, 3, 1)


@pytest.fixture
def tiny():
    documents = [
        corpus.Document("d1", "Lithium", "lithium treats bipolar disorder in adults"),
        corpus.Document("d2", "Pets", "the cat sat on the mat near the door"),
        corpus.Document("d3", "Batteries", "lithium batteries store energy for phones"),
        corpus.Document("d4", "Dogs", "dogs chase the cat around the garden"),
    ]
    return corpus.Dataset(
        name="scifact",
        documents=documents,
        queries={"q1": "lithium bipolar", "q2": "cat mat", "q3": "battery energy"},
        qrels={"q1": {"d1": 1}, "q2": {"d2": 1}, "q3": {"d3": 1}},
    )


@pytest.fixture
def home(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_ABLATIONS_HOME", str(tmp_path))
    return tmp_path


def an_experiment(**changes):
    values = dict(
        id="scifact-bm25-k1-2.0",
        family="bm25",
        dataset="scifact",
        variant="BM25 k1=2.0",
        build=lambda: BM25(k1=2.0),
    )
    return ablation.Experiment(**{**values, **changes})


# ------------------------------------------------------------------- the plan


def test_every_experiment_has_its_own_id():
    ids = [e.id for e in ablation.plan()]
    assert len(ids) == len(set(ids))


def test_every_experiment_names_a_known_corpus_and_family():
    for experiment in ablation.plan():
        assert experiment.dataset in corpus.DATASETS
        assert experiment.family in ablation.FAMILIES
        assert experiment.fields in ablation.VIEWS


def test_the_plan_never_tests_the_baseline_against_itself():
    for experiment in ablation.plan():
        if experiment.family == "bm25":
            retriever = experiment.build()
            assert (retriever.k1, retriever.b) != (1.2, 0.75)


def test_title_experiments_skip_the_corpus_without_titles():
    assert not [e for e in ablation.plan() if e.family == "fields" and e.dataset == "fiqa"]


def test_the_plan_outlasts_the_schedule():
    days = (ablation.FIRST_DAY + timedelta(n) for n in range(400))
    needed = sum(ablation.quota(day) for day in days)
    assert needed + 30 < len(ablation.plan())


# --------------------------------------------------------------- the schedule


def test_nothing_runs_at_the_weekend():
    saturdays = [date(2027, 1, 2) + timedelta(7 * n) for n in range(50)]
    assert not any(ablation.quota(day) or ablation.quota(day + timedelta(1)) for day in saturdays)


def test_a_day_runs_at_most_two_and_the_number_varies():
    weekdays = [MONDAY + timedelta(n) for n in range(140) if (MONDAY + timedelta(n)).weekday() < 5]
    assert set(Counter(ablation.quota(day) for day in weekdays)) == {0, 1, 2}


def test_every_attempt_on_one_day_agrees():
    assert len({ablation.quota(MONDAY) for _ in range(5)}) == 1


def test_the_schedule_covers_a_year_and_ends():
    assert ablation.LAST_DAY == date(2027, 12, 31)
    outside = [ablation.LAST_DAY + timedelta(n) for n in range(1, 30)]
    outside += [ablation.FIRST_DAY - timedelta(n) for n in range(1, 30)]
    assert sum(ablation.quota(day) for day in outside) == 0


def test_the_corpora_cache_is_used_before_github_drops_it():
    # GitHub deletes a cache nobody has read for seven days.
    ran = [
        ablation.FIRST_DAY + timedelta(n)
        for n in range((ablation.LAST_DAY - ablation.FIRST_DAY).days + 1)
        if ablation.quota(ablation.FIRST_DAY + timedelta(n))
    ]
    assert max(later - earlier for earlier, later in zip(ran, ran[1:])) < timedelta(7)


def test_due_counts_what_already_ran_today(home, monkeypatch):
    monkeypatch.setattr(ablation, "quota", lambda day: 2)
    assert ablation.due(MONDAY) == 2
    ablation.ablations_dir().mkdir(parents=True)
    for name, day in (("a", MONDAY), ("b", MONDAY - timedelta(1))):
        (ablation.ablations_dir() / f"{name}.json").write_text(
            json.dumps({"id": name, "date": day.isoformat()}), encoding="utf-8"
        )
    assert ablation.due(MONDAY) == 1


def test_pick_skips_finished_and_already_tried(home, monkeypatch):
    plan = [an_experiment(id=name) for name in ("one", "two", "three")]
    monkeypatch.setattr(ablation, "plan", lambda: plan)
    ablation.ablations_dir().mkdir(parents=True)
    (ablation.ablations_dir() / "one.json").write_text('{"id": "one", "date": "2027-01-04"}')
    assert ablation.pick(MONDAY, skip={"two"}).id == "three"
    assert ablation.pick(MONDAY, skip={"two", "three"}) is None


def test_a_quick_pick_needs_no_model(home):
    for n in range(40):
        choice = ablation.pick(MONDAY + timedelta(n), quick=True)
        assert choice.family in ablation.QUICK


def test_quick_experiments_are_held_back_for_the_days_a_model_fails(home, monkeypatch):
    quick = [an_experiment(id=f"quick{n}") for n in range(ablation.RESERVE)]
    slow = [an_experiment(id=f"slow{n}", family="dense") for n in range(3)]
    monkeypatch.setattr(ablation, "plan", lambda: quick + slow)
    days = [MONDAY + timedelta(n) for n in range(40)]
    assert {ablation.pick(day).family for day in days} == {"dense"}
    # With no model experiment left, the reserve is work like any other.
    assert ablation.pick(MONDAY, skip={"slow0", "slow1", "slow2"}).family == "bm25"


def test_the_tests_the_job_runs_first_do_not_depend_on_its_results(home):
    # They run before every experiment, so one that fails once most of the plan
    # is measured would end the schedule for good.
    ablation.ablations_dir().mkdir(parents=True)
    for experiment in ablation.plan():
        if experiment.family in ablation.QUICK:
            path = ablation.ablations_dir() / f"{experiment.id}.json"
            path.write_text(json.dumps({"id": experiment.id, "date": "2027-01-04"}))
    assert ablation.pick(MONDAY, quick=True).family not in ablation.QUICK


def test_a_quick_pick_falls_back_to_a_model_when_nothing_quick_is_left(home, monkeypatch):
    monkeypatch.setattr(ablation, "plan", lambda: [an_experiment(id="slow", family="rerank")])
    assert ablation.pick(MONDAY, quick=True).id == "slow"


# --------------------------------------------------------------- the verdicts


def test_identical_runs_have_no_difference():
    scores = {"q1": 0.5, "q2": 1.0, "q3": 0.0}
    assert ablation.paired_bootstrap(scores, scores) == (0.0, 0.0, 0.0)


def test_a_consistent_gain_excludes_zero():
    baseline = {f"q{i}": 0.2 + (i % 5) / 10 for i in range(60)}
    variant = {q: s + 0.1 + (i % 3) / 100 for i, (q, s) in enumerate(baseline.items())}
    delta, low, high = ablation.paired_bootstrap(baseline, variant)
    assert 0 < low < delta < high
    assert ablation.verdict(low, high) == "better"


def test_a_gain_on_one_query_is_not_called_a_win():
    baseline = {f"q{i}": 0.5 for i in range(50)}
    variant = {**baseline, "q0": 1.0}
    _, low, high = ablation.paired_bootstrap(baseline, variant)
    assert ablation.verdict(low, high) == "no clear difference"


def test_a_consistent_loss_is_worse():
    assert ablation.verdict(-0.03, -0.01) == "worse"


# ----------------------------------------------------------------- the runner


def test_run_records_both_systems_on_the_same_queries(tiny):
    record = ablation.run(an_experiment(), tiny, MONDAY)
    assert record["baseline"]["ndcg@10"] == pytest.approx(1.0)
    assert record["queries"] == 3
    assert record["date"] == "2027-03-01"
    assert record["improved"] == record["hurt"] == 0
    assert record["verdict"] == "no clear difference"


def test_run_uses_the_requested_fields(tiny):
    # d2 is called "Pets", so with only titles indexed "cat mat" finds nothing.
    record = ablation.run(an_experiment(fields="title", build=BM25), tiny, MONDAY)
    assert record["variant"]["ndcg@10"] < record["baseline"]["ndcg@10"]
    assert record["hurt"] >= 1


def test_the_report_lists_every_result_and_the_progress(home, tiny):
    record = ablation.run(an_experiment(), tiny, MONDAY)
    ablation.save(record)
    text = ablation.report_path().read_text(encoding="utf-8")
    assert f"1 of {len(ablation.plan())}" in text
    assert "BM25 k1=2.0" in text
    assert "no clear difference" in text


def test_the_commit_message_states_the_finding(tiny):
    record = ablation.run(an_experiment(), tiny, MONDAY)
    subject, blank, body = ablation.message(record).split("\n", 2)
    assert subject == "SciFact, BM25 k1=2.0: nDCG@10 1.0000 (+0.0000, no clear difference)"
    assert blank == ""
    assert "\n" not in body.strip()
