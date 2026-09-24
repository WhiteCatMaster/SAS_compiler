import pytest
from statsmodels.stats.multitest import multipletests

from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse
from sas_compiler.codegen import generate, CodegenError


def run_sas(source: str) -> dict:
    """Compile and execute SAS source, returning the _DS dict of datasets."""
    expanded = MacroProcessor().expand(source)
    prog = parse(expanded)
    code = generate(prog)
    g = {}
    exec(compile(code, "<test>", "exec"), g)
    return g["_DS"]


RAW_P = [0.01, 0.02, 0.03, 0.04]


def _pvals_data_step(varname="p1"):
    lines = "\n".join(str(p) for p in RAW_P)
    return f"""
    data pvals;
      input {varname};
      datalines;
{lines}
    ;
    run;
    """


# ---------------- hand-computable adjustment values ----------------
def test_multtest_default_reports_all_three_methods(capsys):
    src = _pvals_data_step() + """
    proc multtest pdata=pvals;
      var p1;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out

    assert "The MULTTEST Procedure" in out
    assert "Variable: p1" in out
    assert "Bonferroni" in out
    assert "Holm" in out
    assert "FDR" in out
    # The two additions are opt-in: preserve the original no-method default.
    assert "Sidak" not in out
    assert "Hochberg" not in out

    _, bonf, _, _ = multipletests(RAW_P, method="bonferroni")
    _, holm, _, _ = multipletests(RAW_P, method="holm")
    _, fdr, _, _ = multipletests(RAW_P, method="fdr_bh")

    for v in bonf:
        assert f"{v:.4f}" in out
    for v in holm:
        assert f"{v:.4f}" in out
    for v in fdr:
        assert f"{v:.4f}" in out

    # Hand-computed sanity check for this specific small example.
    assert list(bonf) == [0.04, 0.08, 0.12, 0.16]
    assert list(holm) == [0.04, 0.06, 0.06, 0.06]
    assert all(abs(v - 0.04) < 1e-9 for v in fdr)


def test_multtest_data_synonym_for_pdata(capsys):
    """DATA= is accepted as a synonym for real SAS MULTTEST's PDATA=."""
    src = _pvals_data_step() + """
    proc multtest data=pvals;
      var p1;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "The MULTTEST Procedure" in out


# ---------------- method-selection options ----------------
def test_multtest_method_selection_only_requested_columns(capsys):
    src = _pvals_data_step() + """
    proc multtest pdata=pvals bonferroni;
      var p1;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "Bonferroni" in out
    assert "Holm" not in out
    assert "FDR" not in out


def test_multtest_holm_and_fdr_selection(capsys):
    src = _pvals_data_step() + """
    proc multtest pdata=pvals holm fdr;
      var p1;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "Holm" in out
    assert "FDR" in out
    assert "Bonferroni" not in out


def test_multtest_sidak_hochberg_values_labels_and_canonical_order(capsys):
    # Deliberately scramble the source order.  PROC MULTTEST's listing and
    # OUT= columns use one stable canonical order for reproducible schemas.
    src = _pvals_data_step() + """
    proc multtest pdata=pvals fdr hochberg bonferroni sidak holm out=adj;
      var p1;
    run;
    """
    ds = run_sas(src)
    out = capsys.readouterr().out
    out_df = ds["adj"]

    method_order = ["bonferroni", "sidak", "holm", "hochberg", "fdr"]
    assert list(out_df.columns) == ["_VAR_", "_TEST_", "raw_p"] + method_order
    assert "Bonferroni" in out
    assert "Sidak" in out
    assert "Holm" in out
    assert "Hochberg" in out
    assert "FDR" in out
    labels = ("Bonferroni", "Sidak", "Holm", "Hochberg", "FDR")
    header_positions = [out.index(label) for label in labels]
    assert header_positions == sorted(header_positions)

    statsmodels_methods = {
        "bonferroni": "bonferroni",
        "sidak": "sidak",
        "holm": "holm",
        "hochberg": "simes-hochberg",
        "fdr": "fdr_bh",
    }
    for method, statsmodels_method in statsmodels_methods.items():
        _, expected, _, _ = multipletests(
            RAW_P, method=statsmodels_method
        )
        assert out_df[method].tolist() == pytest.approx(expected)


# ---------------- validation ----------------
@pytest.mark.parametrize(
    "option",
    ["hommel", "stepsid", "permutation", "bootstrap", "mystery=1"],
)
def test_multtest_rejects_unsupported_adjustment_options(option):
    src = f"""
    proc multtest pdata=pvals {option};
      var p1;
    run;
    """
    with pytest.raises(CodegenError, match="unsupported PROC option"):
        run_sas(src)


def test_multtest_validates_method_flags_and_data_aliases():
    with pytest.raises(CodegenError, match="do not take values"):
        generate(parse("proc multtest pdata=pvals sidak=yes; var p1; run;"))
    with pytest.raises(CodegenError, match="malformed PROC option"):
        generate(parse("proc multtest pdata=pvals sidak-hochberg; var p1; run;"))
    with pytest.raises(CodegenError, match="cannot both"):
        generate(parse("proc multtest data=a pdata=b; var p1; run;"))


@pytest.mark.parametrize(
    ("statement", "keyword"),
    [
        ("test mean(p1) / permutation=20;", "TEST"),
        ("class treatment;", "CLASS"),
        ("strata batch;", "STRATA"),
    ],
)
def test_multtest_rejects_raw_test_and_resampling_statements(statement, keyword):
    src = f"""
    proc multtest pdata=pvals bonferroni;
      {statement}
      var p1;
    run;
    """
    with pytest.raises(CodegenError, match=keyword):
        run_sas(src)


# ---------------- OUT= dataset ----------------
def test_multtest_out_dataset_shape(capsys):
    src = _pvals_data_step() + """
    proc multtest pdata=pvals bonferroni holm fdr out=adj;
      var p1;
    run;
    """
    ds = run_sas(src)
    capsys.readouterr()
    out_df = ds["adj"]
    assert list(out_df.columns) == ["_VAR_", "_TEST_", "raw_p", "bonferroni", "holm", "fdr"]
    assert len(out_df) == len(RAW_P)
    assert list(out_df["raw_p"]) == RAW_P
    assert (out_df["_VAR_"] == "p1").all()
    assert list(out_df["_TEST_"]) == [1, 2, 3, 4]

    _, bonf, _, _ = multipletests(RAW_P, method="bonferroni")
    assert list(out_df["bonferroni"]) == list(bonf)


def test_multtest_multiple_var_columns_reported_separately(capsys):
    src = """
    data pvals;
      input p1 p2;
      datalines;
    0.01 0.20
    0.02 0.03
    0.20 0.001
    ;
    run;
    proc multtest pdata=pvals bonferroni;
      var p1 p2;
    run;
    """
    ds = run_sas(src)
    out = capsys.readouterr().out
    assert "Variable: p1" in out
    assert "Variable: p2" in out


# ---------------- error path ----------------
def test_multtest_requires_var_statement():
    src = _pvals_data_step() + """
    proc multtest pdata=pvals;
    run;
    """
    with pytest.raises(CodegenError, match="VAR statement"):
        run_sas(src)
