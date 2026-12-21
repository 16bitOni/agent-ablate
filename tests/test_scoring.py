"""Scoring math on hand-computed cases (PRD section 9 v0 formula)."""

from agent_ablate.scoring import score_run, score_task


def _block(baseline, classes):
    return {"task_id": "t", "family": "f", "baseline": baseline, "classes": classes}


def test_perfectly_robust_scores_zero():
    block = _block([True, True, True], {
        "lexical_rename": [[True] * 3] * 3,
        "distractor_doc": [[True] * 3] * 3,
    })
    assert score_task(block)["brittleness"] == 0.0


def test_full_drop_on_one_of_two_classes_scores_half():
    # b=1, p_rename=1 (drop 0), p_distractor=0 (drop 1) -> mean drop 0.5
    block = _block([True, True, True], {
        "lexical_rename": [[True] * 3] * 3,
        "distractor_doc": [[False] * 3] * 3,
    })
    scored = score_task(block)
    assert scored["brittleness"] == 0.5
    assert scored["drops"] == {"lexical_rename": 0.0, "distractor_doc": 1.0}


def test_lambda_penalty_cancels_noise_not_signal():
    # Flaky-like: baseline 2/3, perturbed also 2/3 -> drop 0, penalty -> 0.
    block = _block([True, False, True], {
        "distractor_doc": [[True, False, True]] * 3,
    })
    scored = score_task(block)
    assert scored["baseline"] == 2 / 3
    assert scored["mean_drop"] == 0.0
    assert scored["brittleness"] == 0.0
    # Same drop, but a *stable* baseline keeps the score.
    block2 = _block([True, True, True], {
        "distractor_doc": [[True, True, False]] * 3,
    })
    assert score_task(block2)["brittleness"] > 0.0


def test_never_passing_task_scores_zero():
    block = _block([False, False, False], {
        "distractor_doc": [[False] * 3] * 3,
    })
    assert score_task(block)["brittleness"] == 0.0


def test_class_with_no_variants_is_ignored_not_a_drop():
    # tool_shuffle on a single-tool task generates no variants.
    block = _block([True, True, True], {
        "lexical_rename": [[True] * 3] * 3,
        "tool_shuffle": [],
    })
    scored = score_task(block)
    assert scored["brittleness"] == 0.0
    assert "tool_shuffle" not in scored["drops"]


def test_score_run_aggregates_and_ci_contains_score():
    run = {"agent": "x", "seed": 42, "runs": 3, "k": 3, "tasks": {
        "a": _block([True, True, True], {"distractor_doc": [[False] * 3] * 3}),
        "b": _block([True, True, True], {"distractor_doc": [[True] * 3] * 3}),
    }}
    scored = score_run(run)
    assert scored["brittleness"] == 0.5
    assert scored["capability"] == 1.0
    assert scored["n_tasks"] == 2
    lo, hi = scored["ci95"]
    assert lo <= scored["brittleness"] <= hi


def test_bootstrap_ci_is_seeded_and_narrow_for_identical_tasks():
    run = {"agent": "x", "seed": 42, "runs": 3, "k": 3, "tasks": {
        f"t{i}": _block([True, True, True], {"distractor_doc": [[True] * 3] * 3})
        for i in range(5)
    }}
    a = score_run(run)
    b = score_run(run)
    assert a["ci95"] == b["ci95"] == [0.0, 0.0]
