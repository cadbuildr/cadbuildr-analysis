from cadbuildr.analysis.core.load_combinations import CombinationTerm, LoadCombination


def test_load_combination_terms() -> None:
    combo = LoadCombination(
        name="uls_1",
        terms=[
            CombinationTerm(load_case="dead", factor=1.2),
            CombinationTerm(load_case="live", factor=1.6),
        ],
    )
    assert combo.name == "uls_1"
    assert len(combo.terms) == 2
