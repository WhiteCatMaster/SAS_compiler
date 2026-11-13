import pandas as pd
import pytest

from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse
from sas_compiler.codegen import generate


def run_sas(source: str) -> dict:
    """Compile and execute SAS source, returning the _DS dict of datasets."""
    expanded = MacroProcessor().expand(source)
    prog = parse(expanded)
    code = generate(prog)
    g = {}
    exec(compile(code, "<test>", "exec"), g)
    return g["_DS"]


SALES_DATA = """
data sales;
  input region $ product $ amount;
  datalines;
East Widget 100
East Widget 150
East Gadget 200
West Widget 300
West Gadget 400
West Gadget 100
;
run;
"""


# ---------------- PROC REPORT ----------------
def test_proc_report_group_and_analysis_sum(capsys):
    src = SALES_DATA + """
    proc report data=sales;
      column region amount;
      define region / group;
      define amount / analysis sum;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "East" in out and "450" in out
    assert "West" in out and "800" in out


def test_proc_report_analysis_default_stat_is_sum(capsys):
    # "analysis" alone (no explicit stat keyword) defaults to SUM, per SAS.
    src = SALES_DATA + """
    proc report data=sales;
      column region amount;
      define region / group;
      define amount / analysis;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "450" in out
    assert "800" in out


def test_proc_report_no_group_is_plain_listing(capsys):
    src = SALES_DATA + """
    proc report data=sales;
      column region product amount;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    # all 6 detail rows should appear untouched (no aggregation)
    assert out.count("Widget") + out.count("Gadget") == 6
    assert "100" in out and "150" in out and "400" in out


def test_proc_report_requires_column_statement():
    import pytest
    from sas_compiler.codegen import CodegenError

    src = SALES_DATA + "proc report data=sales; run;"
    with pytest.raises(CodegenError):
        run_sas(src)


# ---------------- PROC TABULATE ----------------
def test_proc_tabulate_two_way_sum(capsys):
    src = SALES_DATA + """
    proc tabulate data=sales;
      class region product;
      var amount;
      table region, product*amount*sum;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    # East/Gadget=200, East/Widget=250, West/Gadget=500, West/Widget=300
    assert "200" in out
    assert "250" in out
    assert "500" in out
    assert "300" in out


def test_proc_tabulate_mean_and_out_dataset():
    src = SALES_DATA + """
    proc tabulate data=sales out=avgtab;
      class region product;
      var amount;
      table region, product*amount*mean;
    run;
    """
    ds = run_sas(src)
    df = ds["avgtab"].set_index("region")
    assert df.loc["East", "Gadget"] == 200.0
    assert df.loc["East", "Widget"] == 125.0
    assert df.loc["West", "Gadget"] == 250.0
    assert df.loc["West", "Widget"] == 300.0


def test_proc_tabulate_single_axis_no_comma(capsys):
    src = """
    data sales;
      input region $ amount;
      datalines;
    East 100
    East 150
    West 300
    ;
    run;
    proc tabulate data=sales;
      class region;
      var amount;
      table region*amount*sum;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "250" in out  # East total
    assert "300" in out  # West total


def test_proc_tabulate_var_statement_supplies_analysis_var(capsys):
    # no var*stat on either axis -> analysis var comes from the VAR statement,
    # default stat is sum
    src = SALES_DATA + """
    proc tabulate data=sales;
      class region;
      var amount;
      table region;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "450" in out
    assert "800" in out


def test_proc_tabulate_requires_table_statement():
    import pytest
    from sas_compiler.codegen import CodegenError

    src = SALES_DATA + """
    proc tabulate data=sales;
      class region;
      var amount;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_proc_tabulate_multi_stat_min_max_median(capsys):
    # region amounts: East = 100, 150, 200 -> min 100, max 200, median 150
    #                 West = 300, 400, 100 -> min 100, max 400, median 300
    src = SALES_DATA + """
    proc tabulate data=sales;
      class region;
      var amount;
      table region, amount*(min max median);
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "--- MIN ---" in out
    assert "--- MAX ---" in out
    assert "--- MEDIAN ---" in out
    # East
    assert "100" in out
    assert "150" in out
    assert "200" in out
    # West
    assert "300" in out
    assert "400" in out


def test_proc_tabulate_std_var_out_dataset():
    src = SALES_DATA + """
    proc tabulate data=sales out=stdtab;
      class region;
      var amount;
      table region, amount*(std var);
    run;
    """
    ds = run_sas(src)
    df = ds["stdtab"]

    # cross-check against pandas' own groupby std/var on the same raw data
    raw = pd.DataFrame(
        {
            "region": ["East", "East", "East", "West", "West", "West"],
            "amount": [100, 150, 200, 300, 400, 100],
        }
    )
    expected_std = raw.groupby("region")["amount"].std()
    expected_var = raw.groupby("region")["amount"].var()

    std_rows = df[df["_stat_"] == "std"].set_index("region")
    var_rows = df[df["_stat_"] == "var"].set_index("region")
    assert std_rows.loc["East", "amount"] == pytest.approx(expected_std["East"])
    assert std_rows.loc["West", "amount"] == pytest.approx(expected_std["West"])
    assert var_rows.loc["East", "amount"] == pytest.approx(expected_var["East"])
    assert var_rows.loc["West", "amount"] == pytest.approx(expected_var["West"])


def test_proc_tabulate_pctsum_grand_total(capsys):
    # East sum=450, West sum=800, grand total=1250 -> East=36%, West=64%
    src = SALES_DATA + """
    proc tabulate data=sales out=pcttab;
      class region;
      var amount;
      table region, amount*pctsum;
    run;
    """
    ds = run_sas(src)
    out = capsys.readouterr().out
    assert "--- PCTSUM ---" in out
    df = ds["pcttab"].set_index("region")
    assert df.loc["East", "amount"] == pytest.approx(36.0)
    assert df.loc["West", "amount"] == pytest.approx(64.0)
    # structural correctness: percentages across all cells sum to ~100
    assert df["amount"].sum() == pytest.approx(100.0)


def test_proc_tabulate_pctn(capsys):
    # PCTN: each cell's count as a percentage of total N (6 rows)
    # East/Widget=2 -> 33.33%, East/Gadget=1 -> 16.67%, etc.
    src = SALES_DATA + """
    proc tabulate data=sales;
      class region product;
      var amount;
      table region, product*amount*pctn;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "--- PCTN ---" in out
    # 2/6 = 33.33%, 1/6 = 16.67% — accept any reasonable precision
    assert any(s in out for s in ("33.333333333", "33.333333", "33.3333", "33.33", "33.3"))
    assert any(s in out for s in ("16.666666667", "16.666667", "16.6667", "16.67", "16.7"))


def test_proc_tabulate_nmiss(capsys):
    # NMISS: count of missing values (none in this dataset)
    src = SALES_DATA + """
    proc tabulate data=sales;
      class region product;
      var amount;
      table region, product*amount*nmiss;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "--- NMISS ---" in out
    # No missing values, so all cells should be 0
    assert "0" in out


def test_proc_tabulate_cv(capsys):
    # CV: coefficient of variation (std/mean * 100)
    src = SALES_DATA + """
    proc tabulate data=sales;
      class region;
      var amount;
      table region, amount*cv;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "--- CV ---" in out
    # East: mean=150, std=50 -> CV=33.33%
    # West: mean=266.67, std=152.75 -> CV=57.28%
    assert "33.3" in out
    assert "57.2" in out or "57.3" in out


def test_proc_tabulate_stderr(capsys):
    # STDERR: standard error of the mean
    src = SALES_DATA + """
    proc tabulate data=sales;
      class region;
      var amount;
      table region, amount*stderr;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "--- STDERR ---" in out
    # East: std=50, n=3 -> SE=28.87
    # West: std=152.75, n=3 -> SE=88.19
    assert "28.8" in out
    assert "88.1" in out or "88.2" in out


def test_proc_tabulate_clm(capsys):
    # CLM: 95% confidence limit for the mean (lower bound)
    src = SALES_DATA + """
    proc tabulate data=sales;
      class region;
      var amount;
      table region, amount*clm;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "--- CLM ---" in out
    # East: mean=150, SE=28.87 -> CLM=150-1.96*28.87=93.4
    # West: mean=266.67, SE=88.19 -> CLM=266.67-1.96*88.19=93.8
    assert "93." in out


def test_proc_tabulate_all_keyword(capsys):
    # ALL keyword: grand totals row/column
    src = SALES_DATA + """
    proc tabulate data=sales;
      class region product;
      var amount;
      table ALL, product*amount*sum;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "--- SUM ---" in out
    # ALL row shows product totals: Widget=550, Gadget=700
    assert "ALL" in out
    assert "550" in out
    assert "700" in out
