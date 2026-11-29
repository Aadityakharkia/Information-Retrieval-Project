"""Metric helpers of eval/cluster_eval.py (K-Means vs. HAC evaluation). No retrieval is run."""
import pytest

from eval.cluster_eval import best_cluster, paired, purity, question_type


@pytest.mark.parametrize("title,label", [
    ("What are the symptoms of Glaucoma ?", "symptoms"),
    ("What are the treatments for Glaucoma ?", "treatment"),
    ("What are the genetic changes related to Glaucoma ?", "genetics"),
    ("How to diagnose Glaucoma ?", "diagnosis"),
    ("How to prevent Glaucoma ?", "prevention"),
    ("Who is at risk for Glaucoma? ?", "risk"),
    ("What is the outlook for Glaucoma ?", "outlook"),
    ("What is (are) Glaucoma ?", "definition"),
    ("What are common causes and relief methods for headache and migraine?", "treatment"),
    ("Glaucoma", "other"),
])
def test_question_type_from_medquad_titles(title, label):
    assert question_type(title) == label


def test_purity():
    assert purity([0, 0, 1, 1], ["a", "a", "b", "b"]) == 1.0
    assert purity([0, 0, 0, 0], ["a", "a", "b", "b"]) == 0.5
    assert purity([0, 0, 0, 1], ["a", "b", "b", "c"]) == 0.75  # majority b in cluster 0, c alone in cluster 1


def test_best_cluster_picks_most_relevant_then_precision():
    # cluster 0: 2 of 3 relevant; cluster 1: 1 of 1 relevant -> cluster 0 holds more relevant passages
    precision, share = best_cluster([0, 0, 0, 1], [1, 1, 0, 1])
    assert precision == pytest.approx(2 / 3) and share == pytest.approx(2 / 3)
    # tie on the count: the purer cluster wins
    assert best_cluster([0, 0, 1], [1, 0, 1]) == (1.0, 0.5)


def test_paired_counts_and_skips_missing_values():
    out = paired([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, None], [0.1, 0.2, 0.3, 0.2, 0.1, 0.0, 0.5])
    assert out["n"] == 6 and out["kmeans_better"] == 6 and out["hac_better"] == 0 and out["p"] < 0.05
    assert paired([0.5] * 8, [0.5] * 8)["p"] is None  # no differences -> no test
