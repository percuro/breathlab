"""Methods text, BibTeX and TRIPOD+AI rows (U4)."""

from breathlab.report.methods import bibtex


def test_bibtex_keeps_the_reference_and_invents_nothing() -> None:
    refs = [
        "DeLong ER, DeLong DM, Clarke-Pearson DL. Biometrics 1988;44:837-45",
        "DeLong ER et al. Another 1988 paper {x}",
        "unknown source",
    ]
    text = bibtex(refs)
    assert "@misc{delong1988,\n  note = {DeLong ER, DeLong DM" in text
    assert "@misc{delong1988a," in text and "Another 1988 paper x" in text  # braces removed
    assert "@misc{ref," in text
    assert bibtex([]) == ""
