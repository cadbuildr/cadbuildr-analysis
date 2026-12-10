import importlib
import warnings


def test_analysis_core_is_an_alias_of_analysis():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        old = importlib.import_module("cadbuildr.analysis_core")
        old_core = importlib.import_module("cadbuildr.analysis_core.core.elements")
    new = importlib.import_module("cadbuildr.analysis")
    assert old is new
    assert old_core is importlib.import_module("cadbuildr.analysis.core.elements")
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)
