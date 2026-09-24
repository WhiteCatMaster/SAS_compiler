from sas_compiler import compile_source


def run_sas(source: str):
    namespace = {}
    exec(compile(compile_source(source), "<freq-complete>", "exec"), namespace)
    return namespace["_DS"]


def test_freq_oneway_prints_cumulative_and_total_columns(capsys):
    source = """
    data g;
      input group $;
      datalines;
    A
    A
    B
    C
    ;
    run;
    proc freq data=g;
      tables group;
    run;
    """
    run_sas(source)
    output = capsys.readouterr().out
    assert "The FREQ Procedure" in output
    assert "Frequency" in output
    assert "Cumulative Frequency" in output
    assert "Cumulative Percent" in output
    assert "Total" in output


def test_freq_twoway_includes_zero_cells_percentages_and_totals(capsys):
    source = """
    data cells;
      input row $ col $;
      datalines;
    A X
    A X
    A Y
    B X
    ;
    run;
    proc freq data=cells;
      tables row * col;
      output out=listing;
    run;
    """
    datasets = run_sas(source)
    listing = datasets["listing"]
    output = capsys.readouterr().out

    assert "Row Percent" in output
    assert "Column Percent" in output
    assert "Total" in output
    # The Cartesian product has four cells, including the unobserved B/Y cell.
    assert len(listing) == 4
    zero = listing[(listing["row"] == "B") & (listing["col"] == "Y")]
    assert len(zero) == 1
    assert int(zero.iloc[0]["count"]) == 0
    assert "frequency" in listing.columns
    assert "row_percent" in listing.columns
    assert "column_percent" in listing.columns


def test_freq_renders_all_tables_statements(capsys):
    source = """
    data cells;
      input row $ col $;
      datalines;
    A X
    A Y
    B X
    ;
    run;
    proc freq data=cells;
      tables row;
      tables col;
    run;
    """
    run_sas(source)
    output = capsys.readouterr().out
    assert output.count("Frequency table for") == 2
    assert "row" in output
    assert "col" in output


def test_freq_tables_out_option_writes_cell_dataset():
    source = """
    data cells;
      input row $ col $;
      datalines;
    A X
    A Y
    B X
    ;
    run;
    proc freq data=cells;
      tables row * col / out=cell_listing;
    run;
    """
    datasets = run_sas(source)
    assert len(datasets["cell_listing"]) == 4
    assert int(datasets["cell_listing"]["count"].sum()) == 3


def test_freq_nway_table_keeps_every_cell(capsys):
    source = """
    data cells;
      input a $ b $ c $;
      datalines;
    A X R
    A X W
    A Y R
    B X R
    ;
    run;
    proc freq data=cells;
      tables a * b * c;
      output out=listing;
    run;
    """
    datasets = run_sas(source)
    listing = datasets["listing"]
    output = capsys.readouterr().out
    assert "Table: a*b*c" in output
    assert len(listing) == 8  # 2 * 2 * 2 Cartesian cells
    assert int(listing["count"].sum()) == 4
    assert "Cumulative Frequency" in output


def test_freq_missing_option_includes_missing_level(capsys):
    source = """
    data g;
      input group;
      datalines;
    1
    .
    1
    ;
    run;
    proc freq data=g;
      tables group / missing;
      output out=listing;
    run;
    """
    datasets = run_sas(source)
    listing = datasets["listing"]
    output = capsys.readouterr().out
    assert "Frequency table for group" in output
    assert len(listing) == 2
    assert int(listing["count"].sum()) == 3
    assert listing["percent"].sum() == 100.0
    assert listing["group"].isna().any()
    assert "." in output


def test_freq_sas_cell_diagnostics_and_cumcol(capsys):
    source = """
    data cells;
      input row $ col $;
      datalines;
    A X
    A X
    A X
    A Y
    B Y
    B Y
    ;
    run;
    proc freq data=cells;
      tables row * col / expected cellchi2 deviation residual cumcol;
      output out=listing;
    run;
    """
    datasets = run_sas(source)
    listing = datasets["listing"]
    output = capsys.readouterr().out
    for title in (
        "Expected", "Cell Chi-Square", "Deviation", "Residual",
        "Cumulative Column Percent",
    ):
        assert title in output
    assert float(listing["expected"].iloc[0]) == 2.0
    assert "cell_chi_square" in listing.columns
    assert "cumulative_column_percent" in listing.columns


def test_freq_frequency_and_percent_display_switches(capsys):
    source = """
    data g;
      input group $;
      datalines;
    A
    A
    B
    ;
    run;
    proc freq data=g;
      tables group / nofreq nopercent;
    run;
    """
    run_sas(source)
    output = capsys.readouterr().out
    assert "Frequency table for group" in output
    assert output.count("Frequency") == 1
    assert "Percent" not in output


def test_freq_order_freq_sorts_by_descending_frequency(capsys):
    source = """
    data g;
      input group $;
      datalines;
    A
    A
    B
    C
    C
    C
    ;
    run;
    proc freq data=g;
      tables group / order=freq;
    run;
    """
    run_sas(source)
    output = capsys.readouterr().out
    level_rows = [
        line for line in output.splitlines()
        if line.strip() and line.split()[0] in {"A", "B", "C"}
    ]
    assert [line.split()[0] for line in level_rows] == ["C", "A", "B"]
