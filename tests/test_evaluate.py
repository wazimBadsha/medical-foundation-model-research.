from mfm_research.evaluate import token_f1


def test_token_f1_exact_match():
    assert token_f1("The answer is 42", "The answer is 42") == 1.0


def test_token_f1_partial_overlap():
    score = token_f1("red blue", "red green")
    assert 0.0 < score < 1.0


def test_token_f1_empty_strings():
    assert token_f1("", "") == 1.0
    assert token_f1("", "non-empty") == 0.0
