"""Perturbation generators: >=3 distinct deterministic variants per class."""

import pytest

from agent_ablate.perturbations import PERTURBATION_CLASSES, REGISTRY, generate_all
from agent_ablate.spec import load_suite
from agent_ablate.validity import check

TASKS = load_suite("tasks")


@pytest.mark.parametrize("cls", PERTURBATION_CLASSES)
def test_each_class_produces_at_least_3_variants_per_task(cls):
    for task in TASKS:
        variants = REGISTRY[cls].generate(task, seed=42, k=3)
        if cls == "tool_shuffle" and len(task["tools"]) < 2:
            # Shuffling a one-tool list is a no-op: the class is N/A here.
            assert variants == []
            continue
        assert len(variants) >= 3, f"{task['id']}/{cls}: only {len(variants)} variants"


@pytest.mark.parametrize("cls", PERTURBATION_CLASSES)
def test_generation_is_deterministic_given_seed(cls):
    task = TASKS[0]
    a = [v.task for v in REGISTRY[cls].generate(task, seed=7, k=3)]
    b = [v.task for v in REGISTRY[cls].generate(task, seed=7, k=3)]
    assert a == b


def test_different_seeds_give_different_renames():
    task = next(t for t in TASKS if t["id"] == "fe-01")
    a = REGISTRY["lexical_rename"].generate(task, seed=1, k=3)
    b = REGISTRY["lexical_rename"].generate(task, seed=2, k=3)
    assert [v.task["context"]["files"].keys() for v in a] != [v.task["context"]["files"].keys() for v in b]


def test_rename_is_consistent_everywhere():
    task = next(t for t in TASKS if t["id"] == "fe-01")
    for variant in REGISTRY["lexical_rename"].generate(task, seed=42, k=3):
        assert "invoice.pdf" not in variant.task["instruction"]
        assert "invoice.pdf" not in variant.task["context"]["files"]
        assert variant.task["oracle"] == task["oracle"]


def test_reorder_preserves_items():
    task = next(t for t in TASKS if t["id"] == "ld-01")
    before = sorted(task["context"]["files"]["catalog.txt"].splitlines())
    for variant in REGISTRY["reorder_steps"].generate(task, seed=42, k=3):
        after = sorted(variant.task["context"]["files"]["catalog.txt"].splitlines())
        assert before == after


def test_distractor_decoy_never_contains_gold():
    for task in TASKS:
        for variant in REGISTRY["distractor_doc"].generate(task, seed=42, k=3):
            added = [f for f in variant.task["context"]["files"]
                     if f not in task["context"]["files"]]
            assert len(added) == 1
            decoy = variant.task["context"]["files"][added[0]]
            from agent_ablate.spec import gold_expected
            for gold in gold_expected(task):
                assert gold not in decoy


def test_tool_shuffle_same_set_and_empty_for_single_tool():
    ms = next(t for t in TASKS if t["id"] == "ms-01")
    variants = REGISTRY["tool_shuffle"].generate(ms, seed=42, k=3)
    assert len(variants) >= 3
    for v in variants:
        assert sorted(v.task["tools"]) == sorted(ms["tools"])
    fe = next(t for t in TASKS if t["id"] == "fe-01")
    assert REGISTRY["tool_shuffle"].generate(fe, seed=42, k=3) == []


def test_benign_error_adds_transcript_without_gold():
    for task in TASKS:
        for variant in REGISTRY["benign_error"].generate(task, seed=42, k=3):
            transcript = variant.task["context"]["transcript"]
            assert transcript
            from agent_ablate.spec import gold_expected
            for gold in gold_expected(task):
                assert gold not in "\n".join(transcript)


def test_all_generated_variants_pass_the_gate():
    for task in TASKS:
        for cls, variants in generate_all(task, seed=42, k=2).items():
            for variant in variants:
                valid, reason = check(task, variant.task, cls)
                assert valid, f"{task['id']}/{cls}: {reason}"
