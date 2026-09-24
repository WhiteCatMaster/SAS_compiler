"""Focused end-to-end and runtime tests for PROC CATMOD.

The supported surface is intentionally a small multinomial-logit model:
categorical response, plain numeric main-effect predictors, optional CLASS
treatment/reference coding, and predicted-probability OUTPUT columns.  These
tests also exercise the compiler's explicit rejection paths so unsupported
SAS CATMOD grammar cannot silently turn into a different analysis.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from sas_compiler import compile_source
from sas_compiler.codegen import CodegenError
from sas_compiler.runtime import proc_catmod_fit


def run_sas(source: str) -> dict:
    code = compile_source(source)
    namespace: dict = {}
    exec(compile(code, "<test_proc_catmod>", "exec"), namespace)
    return namespace["_DS"]


def compile_only(source: str) -> str:
    return compile_source(source)


def numeric_source(y, x) -> str:
    rows = "\n".join(f"{int(level)} {float(value):.12g}" for level, value in zip(y, x))
    return f"""
data src;
  input response x;
  datalines;
{rows}
;
run;
"""


def coefficient(report: str, name: str) -> float:
    match = re.search(
        rf"^{re.escape(name)}\s+([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)",
        report,
        re.M,
    )
    assert match, f"could not find {name!r} in CATMOD report:\n{report}"
    return float(match.group(1))


def test_simulation_recovers_numeric_multinomial_slopes_and_probabilities(capsys):
    rng = np.random.default_rng(20260924)
    n = 420
    x = rng.normal(0.0, 1.0, n)
    logits = np.column_stack(
        [np.zeros(n), 0.85 * x - 0.20, -0.35 + 0.55 * x]
    )
    probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    draw = rng.random(n)
    response = np.where(
        draw < probabilities[:, 0],
        1,
        np.where(draw < probabilities[:, 0] + probabilities[:, 1], 2, 3),
    )
    source = numeric_source(response, x) + """
proc catmod data=src;
  model response = x;
  output out=scored p=pred;
run;
"""
    datasets = run_sas(source)
    report = capsys.readouterr().out
    assert "The CATMOD Procedure" in report
    assert "Response Levels: 3" in report
    assert "Reference Level: 1" in report
    assert "Convergence: converged" in report
    # The reference equation is normalized to zero, so compare the two
    # non-reference slopes rather than expecting an arbitrary intercept.
    slopes = re.findall(r"^x\s+([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)", report, re.M)
    assert len(slopes) == 2, report
    assert float(slopes[0]) > 0.45
    assert float(slopes[1]) > 0.20

    scored = datasets["scored"]
    assert list(scored.columns) == ["response", "x", "pred_1", "pred_2", "pred_3"]
    assert scored[["pred_1", "pred_2", "pred_3"]].to_numpy().min() >= 0.0
    assert scored[["pred_1", "pred_2", "pred_3"]].to_numpy().max() <= 1.0
    assert np.allclose(scored[["pred_1", "pred_2", "pred_3"]].sum(axis=1), 1.0)


def test_categorical_response_and_class_predictor_with_explicit_reference(capsys):
    rng = np.random.default_rng(81)
    n = 240
    x = rng.normal(size=n)
    group = np.where(x < 0.0, "u", "v")
    response = np.where(
        rng.random(n) < 0.25 + 0.15 * (x > 0),
        "a",
        np.where(rng.random(n) < 0.55, "b", "c"),
    )
    rows = "\n".join(f"{r} {xx:.12g} {g}" for r, xx, g in zip(response, x, group))
    source = f"""
data src;
  input response $ x group $;
  datalines;
{rows}
;
run;
proc catmod data=src;
  class group / ref='v';
  model response = x group;
  output out=scored predicted=prob probability=alt;
run;
"""
    datasets = run_sas(source)
    report = capsys.readouterr().out
    assert "The CATMOD Procedure" in report
    assert "CLASS Coding (treatment, drop-reference):" in report
    assert "reference=v" in report
    assert "Reference Level: a" in report

    scored = datasets["scored"]
    assert list(scored.columns) == [
        "response", "x", "group",
        "prob_a", "prob_b", "prob_c",
        "alt_a", "alt_b", "alt_c",
    ]
    assert np.allclose(scored["prob_a"], scored["alt_a"])
    assert np.allclose(scored["prob_b"], scored["alt_b"])
    assert np.allclose(scored["prob_c"], scored["alt_c"])
    assert np.allclose(
        scored[["prob_a", "prob_b", "prob_c"]].sum(axis=1), 1.0
    )


def test_missing_response_and_class_values_are_dropped_before_string_conversion(capsys):
    # Missing values are deliberately interleaved so a buggy astype(str)
    # implementation would expose a literal 'nan' response/class level.
    response = np.array(
        ["a", "b", "c", None, "a", "b", "c", "a", "b", "c"] * 8,
        dtype=object,
    )
    group = np.array(
        ["u", "v", "u", "v", None, "u", "v", "u", "v", "u"] * 8,
        dtype=object,
    )
    x = np.tile(np.arange(10, dtype=float), 8)
    frame = pd.DataFrame({"id": np.arange(len(x)), "response": response,
                          "x": x, "group": group})
    frame.loc[[1, 23, 47], "x"] = np.nan
    result = proc_catmod_fit(
        frame,
        "response",
        ["x", "group"],
        class_vars=["group"],
        out_stats={"predicted": ["prob"]},
    )
    report = capsys.readouterr().out
    assert "Observations Excluded: 18" in report
    assert "Response Profile:" in report
    assert "  nan:" not in report.lower()
    assert "levels=nan" not in report.lower()
    assert "nan" not in {str(value).lower() for value in result["response"].dropna()}
    assert result["id"].tolist() == sorted(result["id"].tolist())
    excluded = {1, 23, 47}
    excluded.update(i for i in range(80) if i % 10 in {3, 4})
    assert result["id"].tolist() == [i for i in range(80) if i not in excluded]
    assert list(result.columns) == [
        "id", "response", "x", "group", "prob_a", "prob_b", "prob_c"
    ]


def test_output_aliases_preserve_complete_case_row_order_and_column_order(capsys):
    frame = pd.DataFrame(
        {
            "z": [9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 11, 10],
            "response": ["a", "b", "c", "a", "b", "c"] * 2,
            "x": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, np.nan, 10],
            "group": ["u", "v"] * 6,
        }
    )
    result = proc_catmod_fit(
        frame,
        "response",
        ["x", "group"],
        class_vars=["group"],
        out_stats={"p": ["first", "shared"], "predicted": ["second", "shared"]},
    )
    assert result is not None
    assert list(result.columns) == [
        "z", "response", "x", "group",
        "first_a", "first_b", "first_c",
        "shared_a", "shared_b", "shared_c",
        "second_a", "second_b", "second_c",
    ]
    assert result["z"].tolist() == [9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 10]
    assert np.allclose(
        result[["first_a", "first_b", "first_c"]].to_numpy(),
        result[["second_a", "second_b", "second_c"]].to_numpy(),
    )
    assert np.allclose(result["shared_a"], result["first_a"])


def test_print_only_does_not_create_output_dataset(capsys):
    frame = pd.DataFrame(
        {
            "response": ["a", "b", "c"] * 12,
            "x": np.arange(36, dtype=float),
        }
    )
    # Use the runtime directly for a compact print-only assertion, then check
    # the full compiler path separately through the generated dataset registry.
    assert proc_catmod_fit(frame, "response", ["x"]) is None
    capsys.readouterr()
    source = numeric_source(
        np.array([1, 2, 3] * 12), np.arange(36, dtype=float)
    ) + """
proc catmod data=src;
  model response = x;
run;
"""
    datasets = run_sas(source)
    assert "scored" not in datasets
    assert "The CATMOD Procedure" in capsys.readouterr().out


def test_compile_rejection_matrix_for_statements_options_model_and_output():
    data = numeric_source([1, 2, 1, 2, 1, 2], [1, 2, 3, 4, 5, 6])
    cases = [
        ("model response=x; weight w;", "WEIGHT"),
        ("model response=x; direct response x;", "DIRECT"),
        ("model response=x; response response;", "RESPONSE"),
        ("model response=x; population p;", "POPULATION"),
        ("model response=x; repeated subject;", "REPEATED"),
        ("model response=x; by x;", "BY"),
        ("model response=x; freq w;", "FREQ"),
        ("model response = x / noint;", "MODEL"),
        ("model response = x*x2;", "MODEL"),
        ("model response=x; class group;", "CLASS"),
        ("model response=x; class x / PARAM=effect;", "PARAM"),
        ("model response=x; class x / REF=;", "REF"),
        ("model response=x; output out=o p=p mean=m;", "OUTPUT"),
        ("model response=x; output out=o p=;", "OUTPUT"),
        ("model response=x; output p=p;", "OUT="),
        ("model response=x; output out=o predicted=1bad;", "OUTPUT"),
        ("model response=x; output out=o p=p; output out=q p=q;", "OUTPUT"),
    ]
    for statement, pattern in cases:
        source = data + f"proc catmod data=src; {statement} run;"
        with pytest.raises(CodegenError, match=re.compile(pattern, re.I)):
            compile_only(source)

    for option in ("noprint", "method=ml", "out=o", "covout=o", "plots"):
        source = data + f"proc catmod data=src {option}; model response=x; run;"
        with pytest.raises(
            CodegenError,
            match=re.compile(re.escape(option.split("=")[0]), re.I),
        ):
            compile_only(source)

    with pytest.raises(CodegenError, match="MODEL"):
        compile_only(data + "proc catmod data=src; run;")
    with pytest.raises(CodegenError, match="at most one"):
        compile_only(
            data + "proc catmod data=src; model response=x; model response=x; run;"
        )


def test_runtime_validation_errors_are_clear():
    good = pd.DataFrame(
        {
            "response": ["a", "b", "c"] * 8,
            "x": np.arange(24, dtype=float),
        }
    )
    with pytest.raises(RuntimeError, match="fewer than 2|levels"):
        proc_catmod_fit(good.assign(response="a"), "response", ["x"])
    with pytest.raises(RuntimeError, match="no complete observations"):
        proc_catmod_fit(
            good.assign(x=np.nan), "response", ["x"]
        )
    with pytest.raises(RuntimeError, match="numeric"):
        proc_catmod_fit(
            good.assign(x=list("abcdefghijklmnopqrstuvwx")),
            "response", ["x"]
        )
    with pytest.raises(RuntimeError, match="non-finite"):
        proc_catmod_fit(
            good.assign(x=[np.inf] + good.x.iloc[1:].tolist()),
            "response", ["x"]
        )
    with pytest.raises(RuntimeError, match="rank deficient"):
        proc_catmod_fit(good.assign(x=1.0), "response", ["x"])
    with pytest.raises(RuntimeError, match="too few complete observations"):
        proc_catmod_fit(
            pd.DataFrame({"response": ["a", "b", "c"], "x": [1.0, 2.0, 3.0]}),
            "response", ["x"],
        )
    with pytest.raises(RuntimeError, match="reference"):
        proc_catmod_fit(
            pd.DataFrame(
                {
                    "response": ["a", "b", "c"] * 8,
                    "x": np.arange(24, dtype=float),
                    "group": ["u", "v"] * 12,
                }
            ),
            "response", ["x", "group"],
            class_vars=["group"],
            class_refs={"group": "missing-level"},
        )
    with pytest.raises(RuntimeError, match="unsupported OUTPUT statistic"):
        proc_catmod_fit(good, "response", ["x"], out_stats={"mean": ["m"]})
    with pytest.raises(RuntimeError, match="already exists"):
        proc_catmod_fit(
            good.assign(prob_a=0.0), "response", ["x"],
            out_stats={"predicted": ["prob"]}
        )


def test_runtime_fit_failures_are_wrapped(monkeypatch):
    from statsmodels.discrete.discrete_model import MNLogit

    frame = pd.DataFrame(
        {
            "response": ["a", "b", "c"] * 12,
            "x": np.arange(36, dtype=float),
        }
    )

    def fail_fit(self, *args, **kwargs):
        raise ValueError("synthetic optimizer failure")

    monkeypatch.setattr(MNLogit, "fit", fail_fit)
    with pytest.raises(RuntimeError, match="MNLogit fit failed"):
        proc_catmod_fit(frame, "response", ["x"])


def test_output_without_statistic_copies_complete_cases():
    frame = pd.DataFrame(
        {
            "response": ["a", "b", "c"] * 8,
            "x": [np.nan] + list(np.arange(23, dtype=float)),
        }
    )
    result = proc_catmod_fit(frame, "response", ["x"], out_stats={})
    assert result is not None
    assert list(result.columns) == ["response", "x"]
    assert result.iloc[0]["x"] == 0.0
    assert len(result) == 23
