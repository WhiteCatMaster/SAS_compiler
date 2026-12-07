"""Tests for PROC HPNEURAL (feedforward neural network classification via
scikit-learn's MLPClassifier)."""
import pytest

from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse
from sas_compiler.codegen import generate, CodegenError
from sas_compiler import runtime as _r


def run_sas(source: str) -> dict:
    """Compile and execute SAS source, returning the _DS dict of datasets."""
    expanded = MacroProcessor().expand(source)
    prog = parse(expanded)
    code = generate(prog)
    g = {}
    exec(compile(code, "<test>", "exec"), g)
    return g["_DS"]


def _xor_src(extra_proc_opts: str = "") -> str:
    # A classic XOR-like pattern: class B sits in the "same sign"
    # quadrants, class A in the "opposite sign" quadrants. No single
    # linear boundary separates A from B (a linear classifier like
    # LOGISTIC/DISCRIM would struggle), but a small neural net with a
    # hidden layer can learn it.
    return f"""
    data xor;
      input x y grp $;
      datalines;
    -2 -2 A
    -2 -1.5 A
    -1.5 -2 A
    -1.8 -1.8 A
    2 2 A
    2 1.5 A
    1.5 2 A
    1.8 1.8 A
    -2 2 B
    -2 1.5 B
    -1.5 2 B
    -1.8 1.8 B
    2 -2 B
    2 -1.5 B
    1.5 -2 B
    1.8 -1.8 B
    ;
    run;
    proc hpneural data=xor out=scored {extra_proc_opts};
      class grp;
      model grp = x y;
    run;
    """


def test_hpneural_xor_high_resubstitution_accuracy_and_out_columns():
    src = _xor_src("hidden=8")
    ds = run_sas(src)
    df = ds["scored"]
    assert len(df) == 16
    assert "_INTO_" in df.columns

    accuracy = (df["_INTO_"] == df["grp"]).mean()
    assert accuracy > 0.85

    assert set(df["_INTO_"].unique()) <= {"A", "B"}


def test_hpneural_hidden_option_sets_hidden_layer_size(monkeypatch):
    # Exercise the runtime function directly, spying on MLPClassifier's
    # constructor to confirm HIDDEN=n produces hidden_layer_sizes=(n,)
    # (the compiled program only prints/returns the scored dataset, not
    # the model object itself, so this is the way to check it).
    import pandas as pd
    from sklearn.neural_network import MLPClassifier

    captured = {}
    orig_fit = MLPClassifier.fit

    def spy_fit(self, *args, **kwargs):
        captured["hidden_layer_sizes"] = self.hidden_layer_sizes
        return orig_fit(self, *args, **kwargs)

    monkeypatch.setattr(MLPClassifier, "fit", spy_fit)

    df = pd.DataFrame({
        "x": [1, 2, 1.5, 20, 21, 20.5],
        "y": [2, 1, 1.5, 21, 20, 20.5],
        "grp": ["A", "A", "A", "B", "B", "B"],
    })
    result = _r.proc_hpneural_fit(df, "grp", ["x", "y"], hidden=7)
    assert captured["hidden_layer_sizes"] == (7,)
    assert "_INTO_" in result.columns

    # Confirm the compiled program also runs cleanly end-to-end with HIDDEN=5.
    src = """
    data pts;
      input x y grp $;
      datalines;
    1 2 A
    2 1 A
    1.5 1.5 A
    20 21 B
    21 20 B
    20.5 20.5 B
    ;
    run;
    proc hpneural data=pts hidden=5 out=scored;
      class grp;
      model grp = x y;
    run;
    """
    ds = run_sas(src)
    assert len(ds["scored"]) == 6


def test_hpneural_output_out_form():
    src = """
    data pts;
      input x y grp $;
      datalines;
    1 2 A
    2 1 A
    1.5 1.5 A
    20 21 B
    21 20 B
    20.5 20.5 B
    ;
    run;
    proc hpneural data=pts;
      class grp;
      model grp = x y;
      output out=scored2;
    run;
    """
    ds = run_sas(src)
    df = ds["scored2"]
    assert len(df) == 6
    assert "_INTO_" in df.columns
    assert set(df["_INTO_"].unique()) <= {"A", "B"}


def test_hpneural_character_target_without_class_raises_at_runtime():
    """No CLASS, character response → all-NaN after to_numeric → RuntimeError."""
    src = """
    data pts;
      input x y grp $;
      datalines;
    1 2 A
    2 1 B
    ;
    run;
    proc hpneural data=pts out=scored;
      model grp = x y;
    run;
    """
    with pytest.raises(RuntimeError):
        run_sas(src)


def test_hpneural_requires_model_statement():
    src = """
    data pts;
      input x y grp $;
      datalines;
    1 2 A
    2 1 B
    ;
    run;
    proc hpneural data=pts out=scored;
      class grp;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_hpneural_model_response_must_match_class_variable():
    src = """
    data pts;
      input x y grp $ other $;
      datalines;
    1 2 A A1
    2 1 B B1
    ;
    run;
    proc hpneural data=pts out=scored;
      class grp;
      model other = x y;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_hpneural_rejects_multiple_class_variables():
    src = """
    data pts;
      input x y grp $ grp2 $;
      datalines;
    1 2 A A1
    2 1 B B1
    ;
    run;
    proc hpneural data=pts out=scored;
      class grp grp2;
      model grp = x y;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_hpneural_single_class_level_raises_clear_error():
    src = """
    data pts;
      input x y grp $;
      datalines;
    1 2 A
    2 1 A
    1.5 1.5 A
    2.5 2 A
    ;
    run;
    proc hpneural data=pts out=scored;
      class grp;
      model grp = x y;
    run;
    """
    with pytest.raises(RuntimeError):
        run_sas(src)
