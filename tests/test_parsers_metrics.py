from common import accuracy, bootstrap_ci, clean_pred, is_fully_valid, loose_parse, macro_f1, strict_parse

CFG = {"task": {"fields": {"intencao": ["compra", "duvida_produto"], "urgencia": ["baixa", "media", "alta"]}}}


def test_strict_accepts_plain_and_fenced_json():
    assert strict_parse('{"a": 1}') == {"a": 1}
    assert strict_parse('```json\n{"a": 1}\n```') == {"a": 1}
    assert strict_parse('<think>raciocinio</think>{"a": 1}') == {"a": 1}


def test_strict_rejects_surrounding_text_loose_accepts():
    s = 'Claro! Aqui esta: {"a": 1} espero ter ajudado'
    assert strict_parse(s) is None          # reward/eval never forgives extra text
    assert loose_parse(s) == {"a": 1}       # diagnosis only


def test_strict_rejects_garbage():
    for s in (None, "", "nao e json", "[1, 2]", "{quebrado"):
        assert strict_parse(s) is None


def test_clean_pred_validates_labels():
    p = clean_pred({"intencao": " COMPRA ", "urgencia": "urgentissima"}, CFG)
    assert p == {"intencao": "compra", "urgencia": None}
    assert not is_fully_valid(p)
    assert is_fully_valid({"intencao": "compra", "urgencia": "alta"})
    assert not is_fully_valid(None)


def test_macro_f1_and_accuracy():
    y = ["a", "a", "b", "b"]
    assert macro_f1(y, y, ["a", "b"]) == 1.0
    assert macro_f1(y, ["b", "b", "a", "a"], ["a", "b"]) == 0.0
    # always the majority class: accuracy 0.75 but low macro-F1
    y2 = ["a"] * 3 + ["b"]
    p2 = ["a"] * 4
    assert accuracy(y2, p2) == 0.75
    assert macro_f1(y2, p2, ["a", "b"]) < 0.5


def test_bootstrap_ci_ordered_and_contains_point():
    y = ["a", "b"] * 50
    p = ["a", "b"] * 45 + ["b", "a"] * 5
    f = lambda t, q: macro_f1(t, q, ["a", "b"])
    lo, hi = bootstrap_ci(y, p, f, n=300, seed=1)
    assert lo <= f(y, p) <= hi and lo < hi
