from interlacing_recommendation import InterlacingRecommendation
from vhs_review_app import cadence_dropdown_guidance


def test_top_first_evidence_names_dropdown_choice_and_sample_count():
    cadence = InterlacingRecommendation(
        "field match (top-first cross pairing)",
        {"inconclusive": 10, "field match (top-first cross pairing)": 2},
        "fieldmatch_tff",
    )
    report = "\n".join(cadence_dropdown_guidance(cadence))
    assert "2 of 12 windows support “Field match · top field first”" in report
    assert "10 of 12 windows were inconclusive" in report
    assert "“Use cadence recommendation” selects “Field match · top field first”" in report


def test_review_candidates_are_not_presented_as_automatic_choices():
    cadence = InterlacingRecommendation("review", {"detelecine candidate": 1},
                                        "detelecine_candidate")
    report = "\n".join(cadence_dropdown_guidance(cadence))
    assert "“Detelecine · verified hard 3:2” (candidate; verify first)" in report
    assert "leaves the command pending" in report


def test_mixed_delivery_warning_names_default_dropdown_choice():
    cadence = InterlacingRecommendation("mixed", {
        "inconclusive": 4, "leave as-is": 3, "deinterlace candidate": 5,
    })
    report = "\n".join(cadence_dropdown_guidance(cadence))
    assert "Suggested treatment: “Deinterlace · one frame per field”" in report
    assert "5 of 8 decisive windows favor deinterlacing" in report
