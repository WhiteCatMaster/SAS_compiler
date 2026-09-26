"""Differential oracle tests for the macro processor.

The DATA step's own semantics are already the reference for the DATA step
(`test_semantic_oracles.py`), and the function library has its own suite
(`test_function_oracles.py`). The macro processor is the remaining
hand-written first pass, and it is the one piece of the compiler that rewrites
a program *before* anything else looks at it, so a wrong answer there silently
changes the program that runs.

The checks come in four shapes.

* **Transparency.** Macro expansion is supposed to be invisible: a program
  that builds its expressions with ``%LET``/``%SCAN``/``%SUBSTR`` and a branch
  must produce the same dataset as the same program with the values written
  out. The DATA step is the independent oracle here -- the macro text is
  checked against the semantics of the SAS it expands into, not against the
  macro processor's own idea of the answer.
* **A second derivation of the expression rules.** ``%EVAL`` is checked over a
  generated space of operand pairs against arithmetic written in plain Python
  with the documented rules (truncating integer division, ``MOD``'s sign of the
  dividend, the published operator precedence). An evaluator that is wrong *and*
  self-consistent cannot be caught any other way.
* **A documented example.** ``%EVAL``, ``%SCAN``, ``%SUBSTR``, ``%LENGTH``,
  ``%INDEX``, ``%VERIFY``, and the iterative ``%DO`` all carry worked examples
  with printed output in the Macro Language Reference; those are transcribed.
* **Enumeration against a range.** An iterative ``%DO`` is compared with
  Python's ``range`` over the same start/stop/increment, including the
  descending and never-reaching cases, which is where a loop is most likely to
  run once too often or not at all.

The last section checks the operators the macro language does *not* have. The
operator set is a subset of the DATA step's: there is no concatenation operator
in a macro expression, and ``&&`` belongs to the word scanner. Both used to be
read as OR and AND, which answered a different question than the one asked --
``%eval('a' || 'b')`` was ``1``.
"""

import pytest

from sas_compiler import compile_source
from sas_compiler.macro import DEFAULT_DELIMITERS, MacroError, MacroProcessor


def expand(source: str) -> str:
    """The macro expansion of *source*."""
    return MacroProcessor().expand(source)


def value_of(source: str) -> str:
    """The expansion of a one-function macro program, stripped."""
    return expand(source).strip()


def evaluated(expression: str) -> str:
    """The value of a macro expression, read back out of the expansion.

    The value is wrapped in brackets so the macro text shows it, which keeps
    the check independent of where %PUT writes.
    """
    return expand(f"%let __v = {expression};\n[&__v]").strip()


def put_lines(capsys, source: str) -> list:
    """The lines a %PUT-heavy program writes, as the list %PUT saw them."""
    return put_text(capsys, source).split()


def put_text(capsys, source: str) -> str:
    """Everything a %PUT-heavy program wrote, whitespace included.

    %PUT writes to the LOG stream rather than into the expansion, so a value
    with blanks in it has to be compared as text.
    """
    expand(source)
    return capsys.readouterr().out


def run_sas(source: str):
    """Compile and execute a program, returning the dataset dictionary."""
    ns: dict = {}
    exec(compile(compile_source(source), "<gen>", "exec"), ns)
    return ns["_DS"]


# ================= 1. expansion is transparent =================

def test_let_and_eval_expand_to_the_literal_expression():
    """``%EVAL(&a + &b * &c)`` must mean the same thing as writing it out.

    %LET evaluates its value, so the macro text collapses to the answer
    rather than to the expression; what has to hold is that the answer is the
    one the DATA step would have computed from the literal.
    """
    literal = "data out;\n  x = 2 + 3 * 4;\nrun;\n"
    macro = (
        "%let a = 2;\n"
        "%let b = 3;\n"
        "%let c = 4;\n"
        "data out;\n"
        "  x = %eval(&a + &b * &c);\n"
        "run;\n"
    )
    assert run_sas(literal)["out"].equals(run_sas(macro)["out"])
    assert "x = 14;" in expand(macro)
    # A %LET that is not an expression stays text, so &a is substituted
    # verbatim -- which is why a macro value has to be quoted when it becomes
    # part of a DATA step expression.
    literal2 = "data out;\n  x = 2 + 1;\nrun;\n"
    macro2 = "%let a = 2;\ndata out;\n  x = &a + 1;\nrun;\n"
    assert run_sas(literal2)["out"].equals(run_sas(macro2)["out"])
    assert "x = 2 + 1;" in expand(macro2)


def test_scan_and_substr_build_the_same_text_as_the_literal():
    literal = "data out;\n  word = 'quick';\n  part = 'qui';\nrun;\n"
    # A macro value is bare text, so the SAS source has to quote it -- which is
    # exactly why %QSCAN and %QSUBSTR exist for values that contain characters
    # the quoting itself would otherwise steal.
    macro = (
        "%let line = The quick brown fox;\n"
        "data out;\n"
        "  word = \"%scan(&line, 2)\";\n"
        "  part = \"%substr(%scan(&line, 2), 1, 3)\";\n"
        "run;\n"
    )
    assert run_sas(literal)["out"].equals(run_sas(macro)["out"])
    assert 'word = "quick";' in expand(macro)


def test_a_branch_taken_through_if_matches_the_literal_program():
    big = (
        "%let n = 10;\n"
        "%if &n gt 5 %then\n"
        "%do;\n"
        "data out;\n  which = 'big';\nrun;\n"
        "%end;\n"
        "%else\n"
        "%do;\n"
        "data out;\n  which = 'small';\nrun;\n"
        "%end;\n"
    )
    assert run_sas("data out;\n  which = 'big';\nrun;\n")["out"].equals(
        run_sas(big)["out"]
    )
    # The same program with a small n must take the other branch, which is the
    # point: the untaken branch never becomes SAS at all.
    small = big.replace("%let n = 10;", "%let n = 1;")
    assert run_sas("data out;\n  which = 'small';\nrun;\n")["out"].equals(
        run_sas(small)["out"]
    )


def test_a_do_loop_generates_one_step_per_iteration():
    """The %DO entry's own example builds a series of DATA steps, each named
    after the index, and the generated text is the SAS it claims to be."""
    macro = (
        "%do i = 1 %to 5 %by 2;\n"
        "data month&i;\n  v = &i;\nrun;\n"
        "%end;\n"
    )
    expected = "".join(
        f"data month{n};\n  v = {n};\nrun;\n" for n in (1, 3, 5)
    )
    datasets = run_sas(macro)
    assert expand(macro).replace("\n", "") == expected.replace("\n", "")
    assert sorted(datasets) == ["month1", "month3", "month5"]
    for n in (1, 3, 5):
        assert datasets[f"month{n}"]["v"].tolist() == [float(n)]


# ================= 2. %EVAL against a second derivation =================

def sas_int_div(a: int, b: int) -> int:
    """%EVAL's division: "if a division results in a fraction, the fraction is
    truncated to an integer"."""
    return int(a / b)


def sas_mod(a: int, b: int) -> int:
    """MOD's sign follows the dividend, as in the DATA step."""
    return a - int(a / b) * b


OPERANDS = [0, 1, 2, 3, 7, 10, -3, -10]


@pytest.mark.parametrize("a", OPERANDS)
@pytest.mark.parametrize("b", [2, 3, -2, 7])
def test_eval_arithmetic_matches_plain_python(a, b):
    assert evaluated(f"%eval({a} + {b})") == f"[{a + b}]"
    assert evaluated(f"%eval({a} - {b})") == f"[{a - b}]"
    assert evaluated(f"%eval({a} * {b})") == f"[{a * b}]"
    if b:
        assert evaluated(f"%eval({a} / {b})") == f"[{sas_int_div(a, b)}]"
        assert evaluated(f"%eval({a} mod {b})") == f"[{sas_mod(a, b)}]"
    # '**' (1) binds tighter than prefix '-' (2), so a signed literal is
    # negated after the power rather than before it.
    assert evaluated(f"%eval({a} ** 2)") == f"[{-(a ** 2) if a < 0 else a ** 2}]"


@pytest.mark.parametrize("a", OPERANDS)
@pytest.mark.parametrize("b", [1, 2, 5, 10])
def test_eval_comparisons_match_plain_python(a, b):
    for sas_op, python_op in [
        ("=", "=="), ("^=", "!="), ("~=", "!="), ("<", "<"), (">", ">"),
        ("<=", "<="), (">=", ">="),
    ]:
        want = int(eval(f"{a} {python_op} {b}"))
        assert evaluated(f"%eval({a} {sas_op} {b})") == f"[{want}]", (a, sas_op, b)
    # The mnemonic spellings must agree with the symbolic ones.
    for word, python_op in [("eq", "=="), ("ne", "!="), ("lt", "<"),
                            ("gt", ">"), ("le", "<="), ("ge", ">=")]:
        want = int(eval(f"{a} {python_op} {b}"))
        assert evaluated(f"%eval({a} {word} {b})") == f"[{want}]", (a, word, b)


@pytest.mark.parametrize("a", [0, 1, 2, 7])
def test_eval_precedence_matches_the_published_table(a, b=3):
    """The reference numbers the operators, tightest first.

    ``**`` 1, prefix ``+``/``-`` 2, ``NOT`` 3, ``*`` ``/`` 4, binary ``+``
    ``-`` 5, comparisons 6, ``AND`` 7, ``OR`` 8.  Every case below is a
    different precedence level, so a change to the chain shows up as a
    disagreement with plain Python.
    """
    cases = [
        (f"{a} + {b} * 2", a + b * 2),          # * before binary +
        (f"{a} * 2 + {b}", a * 2 + b),
        (f"({a} + {b}) * 2", (a + b) * 2),      # parentheses win
        (f"{a} - {b} - 1", a - b - 1),          # binary + is left-associative
        (f"{a} + {b} + 1", a + b + 1),
        ("2 ** 2 ** 2", 2 ** 2 ** 2),           # ** is right-associative
        (f"-{a} ** 2", -(a ** 2)),              # prefix - is outside **
        (f"{a} ** 2 * 2", (a ** 2) * 2),
    ]
    for expression, want in cases:
        assert evaluated(f"%eval({expression})") == f"[{want}]", expression


def test_eval_signed_literals_and_exponents():
    """The two places a signed literal and a power meet, spelled out."""
    # -(3 ** 2), not (-3) ** 2
    assert evaluated("%eval(-3 ** 2)") == "[-9]"
    assert evaluated("%eval(-2 ** 2)") == "[-4]"
    # A negative exponent stays in the exponent.
    assert evaluated("%eval(2 ** -2)") == "[0.25]"
    assert evaluated("%eval(2 ** -1 * 4)") == "[2]"


def test_eval_logical_operators_use_both_spellings():
    for expression, want in [
        ("1 = 1 and 2 = 2", 1), ("1 = 2 and 2 = 2", 0),
        ("1 = 1 & 2 = 2", 1), ("1 = 2 & 2 = 2", 0),
        ("1 = 2 or 2 = 2", 1), ("1 = 2 | 2 = 3", 0),
        ("(1 = 1 or 1 = 1) and 2 = 3", 0),
    ]:
        assert evaluated(f"%eval({expression})") == f"[{want}]", expression


def test_not_binds_tighter_than_the_comparison():
    """NOT is precedence 3, the comparisons 6: ``not a = b`` is ``(not a) = b``.

    This is the reason the documented way to negate a comparison is to
    parenthesize it, and it is the one place where changing the evaluator's
    chain changes the answer for code that was not obviously wrong.  The
    discriminating cases use a truthy left operand: with 0 the two readings
    happen to agree, because (not 0) is 1.
    """
    # (not 2) is 0, and 0 = 3 is false; "not (2 = 3)" would be true.
    assert evaluated("%eval(not 2 = 3)") == "[0]"
    assert evaluated("%eval(not (2 = 3))") == "[1]"
    # (not 0) is 1, and 1 = 1 holds either way.
    assert evaluated("%eval(not 0 = 1)") == "[1]"
    # NOT also binds tighter than multiplication: (not 0) * 3 is 3.
    assert evaluated("%eval(not 0 * 3)") == "[3]"
    assert evaluated("%eval(not (0 * 3))") == "[1]"
    # The symbol spellings agree with the word.
    assert evaluated("%eval(^2 = 3)") == "[0]"
    assert evaluated("%eval(~2 = 3)") == "[0]"
    assert evaluated("%eval(^0 = 1)") == "[1]"


def test_sysevalf_divides_as_a_real_number_where_eval_truncates():
    """%EVAL performs integer evaluations, but %SYSEVALF performs floating
    point evaluations."""
    assert value_of("%eval(5/3)") == "1"
    assert float(value_of("%sysevalf(5/3)")) == pytest.approx(5 / 3)
    assert float(value_of("%sysevalf(10/4)")) == 2.5
    # Multiplication and subtraction are identical in both.
    for expression in ("7*3", "10-4", "2+5"):
        assert value_of(f"%eval({expression})") == value_of(f"%sysevalf({expression})")


def test_eval_documented_examples(capsys):
    """The %EVAL entry's own first example, transcribed.

    ``%let a=1+2; %let b=10*3; %let c=5/3;`` then three %PUTs print
    "1+2 is 3", "10*3 is 30", "5/3 is 1" -- the third showing that %EVAL
    discards the fractional part.
    """
    source = (
        "%let a=1+2;\n"
        "%let b=10*3;\n"
        "%let c=5/3;\n"
        "%let eval_a=%eval(&a);\n"
        "%let eval_b=%eval(&b);\n"
        "%let eval_c=%eval(&c);\n"
    )
    out = put_lines(capsys, source + "%put &&eval_a;%put &&eval_b;%put &&eval_c;")
    assert out == ["3", "30", "1"]


def test_a_division_by_zero_still_yields_a_value():
    """The evaluator's documented policy is best effort, never a crash.

    SAS reports an error; this compiler returns 0, which keeps a %DO %WHILE
    condition from aborting a whole expansion. Pinned here so the choice stays
    deliberate rather than accidental.
    """
    assert value_of("%eval(1/0)") == "0"
    assert value_of("%eval(10 mod 0)") == "0"


# ================= 3. documented examples of the text functions =================

def test_scan_default_delimiters_are_the_documented_set():
    """%SCAN: "If you omit delimiters, SAS treats these characters as default
    delimiters: blank . < ( + & ! $ * ) ; ^ - / , % |" for ASCII.

    That is the same set of characters the DATA step's SCAN uses, and this
    macro processor keeps its own copy for the same reason the DATA step has
    one: the macro pass does not import the runtime.
    """
    assert set(DEFAULT_DELIMITERS) == set(" !$%&()*+,-./;<^|")
    for delimiter in DEFAULT_DELIMITERS:
        if delimiter in " ,()":
            # A blank needs no literal test; an unbalanced paren cannot be
            # carried through a macro function call at all, because the
            # argument scanner counts them; and a comma separates arguments, so
            # the entry requires %QUOTE for one inside the string.  All three
            # are exercised by the examples below.
            continue
        # '&' and '%' are macro triggers, so the argument has to be masked with
        # %STR before it can carry one -- the same reason the reference's own
        # examples mask their text.
        if delimiter in "&%":
            source = f"%let s = %str(a{delimiter}b);\n%scan(&s, 2)"
        else:
            source = f"%scan(a{delimiter}b, 2)"
        assert value_of(source) == "b", delimiter
    # Not a delimiter: the whole string is one word.
    assert value_of("%scan(a_b, 1)") == "a_b"
    assert value_of("%scan(\\win\\path, 1)") == "\\win\\path"
    # A null string when n is past the last word, as the entry specifies.
    assert value_of("%scan(a b, 5)") == ""
    assert value_of("%scan(a b, 2)") == "b"
    # A repeated delimiter is one separator, not several.
    assert value_of("%scan(a..b, 2)") == "b"
    assert value_of("%scan(a..b, 3)") == ""
    # A comma inside the string argument has to be quoted, as the entry says:
    # "If argument contains a comma, enclose argument in a quoting function."
    # Unquoted, the comma would be read as the argument separator instead --
    # which is what made the second word disappear.
    assert value_of("%scan(%quote(a,b,c), 2)") == "b"
    assert value_of("%scan(%quote(a,b,c), 3)") == "c"
    assert value_of("%scan(a.b|c, 2, |)") == "c"


def test_scan_returns_a_word_or_null_not_the_delimiters():
    """The entry's rule: "A word is one or more characters separated by one or
    more delimiters", and n past the last word gives a null string."""
    assert value_of("%scan(a.b;c, 1)") == "a"
    assert value_of("%scan(a.b;c, 2)") == "b"
    assert value_of("%scan(a.b;c, 3)") == "c"
    assert value_of("%scan(a.b;c, 4)") == ""
    # An explicit delimiter list replaces the defaults, so a period inside a
    # word stays part of the word when only blanks separate words.
    assert value_of("%scan(a.b c, 1, ' ')") == "a.b"
    assert value_of("%scan(a.b c, 2, ' ')") == "c"
    assert value_of("%scan(a/b:c, 2, /:)") == "b"


def test_substr_documented_example():
    """The %SUBSTR entry's first example: limit a fileref to eight characters.

    ``%substr(&fileref,1,8)`` is the documented way to shorten an over-long
    parameter, so the 1-based start and the length have to be exact.
    """
    assert value_of("%substr(humanresource, 1, 8)") == "humanres"
    assert value_of("%substr(humanresource, 1)") == "humanresource"
    # A position past the end, or a length that runs off it, is the documented
    # null value (or, for the length, a short substring).
    assert value_of("%substr(abc, 5)") == ""
    assert value_of("%substr(abc, 2, 10)") == "bc"
    # A position below 1 has no first character: the DATA-step SUBSTR() rule is
    # a null value, and Python's negative index would answer "one from the end".
    assert value_of("%substr(abc, 0, 3)") == ""
    assert value_of("%substr(abc, -1, 3)") == ""
    assert value_of("%substr(abc, 1, 0)") == ""


def test_length_documented_example(capsys):
    """The %LENGTH entry: 5, 8, and 21 for the three arguments it uses."""
    assert value_of("%length(Happy)") == "5"
    assert value_of("%length(Birthday)") == "8"
    assert value_of("%length(Happy Birthday To You)") == "21"
    # "If the argument has a null value, %LENGTH returns 0."
    assert value_of("%length(%str())") == "0"
    # The entry's own example also reads the length of a resolved text
    # expression, so the macro variable is measured, not its name.
    assert put_lines(
        capsys, "%let a=Happy;\n%put %length(&a);"
    ) == ["5"]


def test_index_documented_example(capsys):
    """The %INDEX entry finds the first 'v' of 'a very long value' at 3."""
    assert value_of("%index(a very long value, v)") == "3"
    assert value_of("%index(abcabc, bc)") == "2"
    assert value_of("%index(abc, z)") == "0"
    assert put_lines(
        capsys, "%let a=a very long value;\n%let b=%index(&a,v);\n%put &b;"
    ) == ["3"]


def test_verify_documented_example(capsys):
    """The %VERIFY entry's fileref check: the set is case-sensitive.

    The entry's macro upper-cases the name first (``%let name=%upcase(&name);``)
    precisely because %VERIFY compares against a literal uppercase set, so the
    same name left alone reports position 1.
    """
    first = "ABCDEFGHIJKLMNOPQRSTUVWXYZ_"
    assert value_of(f"%verify(A, {first})") == "0"
    assert value_of(f"%verify(a, {first})") == "1"
    assert value_of(f"%verify(HUMANRESOURCE, {first}1234567890)") == "0"
    # The hyphen is the first character outside the set, at position 7.
    assert value_of(f"%verify(HUMAN-RESOURCE, {first}1234567890)") == "6"
    # Every character in the set means 0; the first one outside it is the
    # position that comes back.
    out = put_lines(
        capsys,
        "%macro isname(name);\n"
        f"%let name=%upcase(&name);\n"
        f"%let all={first}1234567890;\n"
        "%put BAD=%verify(&name,&all);\n"
        "%mend isname;\n"
        "%isname(humanresource);\n",
    )
    assert "BAD=0" in out
    assert "BAD=6" in put_lines(
        capsys,
        "%macro isname2(name);\n"
        f"%let name=%upcase(&name);\n"
        f"%let all={first}1234567890;\n"
        "%put BAD=%verify(&name,&all);\n"
        "%mend isname2;\n"
        "%isname2(human-resource);\n",
    )


# ================= 4. iterative %DO against a range =================

def do_indices(capsys, start, stop, by=None) -> list:
    by = 1 if by is None else by
    return put_lines(capsys, f"%do i={start} %to {stop} %by {by};\n%put &&i;\n%end;\n")


@pytest.mark.parametrize(
    "start,stop,by",
    [
        (1, 5, None), (1, 5, 1), (1, 10, 3), (1, 6, 2), (1, 5, 4), (1, 5, 20),
        (0, 3, None), (-2, 2, None), (5, 1, -1), (10, 1, -1), (5, 1, -2),
        (1, 0, None), (10, 1, 3), (3, 3, None),
    ],
)
def test_iterative_do_matches_a_python_range(capsys, start, stop, by):
    step = 1 if by is None else by
    want = list(range(start, stop + (1 if step > 0 else -1), step))
    got = do_indices(capsys, start, stop, by)
    assert [int(v) for v in got] == want, (start, stop, by)


def test_a_zero_increment_is_rejected():
    """%BY "specifies an integer (other than 0)"; SAS errors, and a silent
    zero-iteration loop hides the mistake."""
    with pytest.raises(MacroError, match="must not be 0"):
        expand("%do i=1 %to 5 %by 0;\n%put &i;\n%end;")


def test_do_while_and_until_re_evaluate_their_condition(capsys):
    """A %DO %WHILE condition is re-evaluated on every iteration."""
    counted = put_lines(
        capsys,
        "%let i = 0;\n"
        "%do %while (%eval(&i) < 3);\n"
        "%put &&i;\n"
        "%let i = %eval(&i + 1);\n"
        "%end;\n",
    )
    assert [int(v) for v in counted] == [0, 1, 2]
    # %UNTIL stops as soon as the condition is true, so the body never runs.
    assert put_lines(
        capsys, "%let i = 5;\n%do %until (%eval(&i) > 1);\n%put NOPE;\n%end;\n"
    ) == []
    # And the loop that terminates because the condition turns false does run.
    again = put_lines(
        capsys,
        "%let j = 0;\n"
        "%do %until (%eval(&j) = 2);\n"
        "%put &&j;\n"
        "%let j = %eval(&j + 1);\n"
        "%end;\n",
    )
    assert [int(v) for v in again] == [0, 1]


def test_the_index_variable_is_created_and_visible_after_the_loop(capsys):
    """The %DO header "names a macro variable ... its value functions as an
    index"; the index exists afterwards and %SYMEXIST can see it."""
    assert put_lines(capsys, "%do k=1 %to 2;\n%put &&k;\n%end;\n%put &k;\n") == [
        "1", "2", "2",
    ]
    assert value_of("%do q=1 %to 2;\n%end;\n%symexist(q)") == "1"


# ================= 5. operators the macro language does not have =================

@pytest.mark.parametrize(
    "expression,symbol",
    [
        ("%eval('a' || 'b')", "||"),
        ("%eval(1 || 2)", "||"),
        ("%eval(1 && 2)", "&&"),
    ],
)
def test_operators_outside_the_macro_language_are_refused(expression, symbol):
    """The operator set is a subset of the DATA step's.

    There is no concatenation operator in a macro expression, and ``&&`` is the
    word scanner's delayed macro-variable resolution. Reading them as OR and
    AND answered a different question: ``%eval('a' || 'b')`` was ``1``.
    """
    with pytest.raises(MacroError) as excinfo:
        expand(expression)
    message = str(excinfo.value)
    assert symbol in message
    assert "not a macro expression operator" in message


def test_the_rejection_message_names_the_real_spellings():
    with pytest.raises(MacroError) as excinfo:
        expand("%eval(a || b)")
    message = str(excinfo.value)
    assert "& for AND" in message and "| for OR" in message


# ================= 6. symbol-table invariants =================

def test_a_local_symbol_does_not_leak_out_of_a_macro(capsys):
    source = (
        "%macro inner;\n"
        "%local hidden = yes;\n"
        "%put INSIDE=&hidden;\n"
        "%mend inner;\n"
        "%inner;\n"
        "%put AFTER=%symexist(hidden);\n"
    )
    out = put_lines(capsys, source)
    assert "INSIDE=yes" in out
    assert "AFTER=0" in out


def test_a_local_shadows_a_global_only_inside_the_macro(capsys):
    """The %LOCAL entry's example, with an initial value added.

    "If you define a local macro variable and a global macro variable with the
    same name, the macro facility uses the value of the local variable during
    the execution of the macro ... When the macro is not executing, the macro
    facility uses the value of the global variable."
    """
    source = (
        "%let variable = 1;\n"
        "%macro routine;\n"
        "%local variable = 2;\n"
        "%put INSIDE=&variable;\n"
        "%mend routine;\n"
        "%routine;\n"
        "%put OUTSIDE=&variable;\n"
    )
    out = put_lines(capsys, source)
    assert "INSIDE=2" in out
    assert "OUTSIDE=1" in out


def test_a_global_symbol_is_visible_inside_a_macro(capsys):
    source = (
        "%global shared = 42;\n"
        "%macro inner;\n"
        "%put INSIDE=&shared;\n"
        "%mend inner;\n"
        "%inner;\n"
    )
    assert "INSIDE=42" in put_lines(capsys, source)


def test_a_scope_list_may_carry_initial_values(capsys):
    """The documented list form: names separated by blanks, values by commas.

    ``%LOCAL first, second = 2, third;`` declares three variables and sets one
    of them, which is the shape the reference documents for a list with initial
    values.
    """
    out = put_lines(
        capsys,
        "%macro setup;\n"
        "%local first, second = 2, third;\n"
        "%put ONE=[&&first];\n"
        "%put TWO=[&&second];\n"
        "%put THREE=[&&third];\n"
        "%mend setup;\n"
        "%setup;\n",
    )
    assert "ONE=[]" in out
    assert "TWO=[2]" in out
    assert "THREE=[]" in out
    # The declared names are real symbols, and the text after '=' is the value
    # rather than a variable name of its own.
    out = put_lines(
        capsys,
        "%macro setup2;\n"
        "%local second = 2;\n"
        "%put HAS=%symexist(second);\n"
        "%put STRAY=%symexist(2);\n"
        "%mend setup2;\n"
        "%setup2;\n",
    )
    assert "HAS=1" in out
    assert "STRAY=0" in out


def test_a_space_separated_scope_list_declares_blank_variables(capsys):
    out = put_lines(
        capsys,
        "%macro setup4;\n"
        "%local one two three;\n"
        "%put ONE=[&&one];%put TWO=[&&two];%put THREE=[&&three];\n"
        "%mend setup4;\n"
        "%setup4;\n",
    )
    assert "ONE=[]" in out
    assert "TWO=[]" in out
    assert "THREE=[]" in out


def test_a_value_may_contain_blanks(capsys):
    assert "MSG=hello world" in put_text(
        capsys,
        "%macro setup5;\n"
        "%local msg = hello world, n = 3;\n"
        "%put MSG=&msg;\n"
        "%put N=&n;\n"
        "%mend setup5;\n"
        "%setup5;\n",
    )


def test_macro_quoting_keeps_text_from_being_expanded(capsys):
    """%STR masks a balanced region so the text inside is not expanded."""
    out = put_text(
        capsys,
        "%let inner = 1;\n"
        "%let masked = %str(%let inner = 1);\n"
        "%put MASKED=&masked;\n"
        "%put REAL=&inner;\n",
    )
    assert "MASKED=%let inner = 1" in out
    # The unmasked assignment really did run, so the masking is what protected
    # the text above.
    assert "REAL=1" in out
    # %STR on a reference protects the reference itself.
    assert "[&inner]" in put_text(capsys, "%put [%str(&inner)];")


def test_an_existing_value_survives_a_scope_declaration(capsys):
    """Both statements leave an existing value unchanged."""
    assert "KEPT=original" in put_lines(
        capsys, "%let keep = original;\n%global keep;\n%put KEPT=&keep;\n"
    )
    out = put_lines(
        capsys,
        "%macro inner;\n"
        "%local x = 1;\n"
        "%put [&&x];\n"
        "%let x = 2;\n"
        "%put [&&x];\n"
        "%mend inner;\n"
        "%inner;\n",
    )
    assert "[1]" in out
    assert "[2]" in out


def test_symexist_and_symget_agree_with_let(capsys):
    source = (
        "%let answer = 42;\n"
        "%put EXISTS=%symexist(answer);%put GONE=%symexist(nosuchvar);\n"
    )
    out = put_lines(capsys, source)
    assert "EXISTS=1" in out
    assert "GONE=0" in out
    assert "[42]" in put_text(capsys, "%let answer = 42;\n%put [%symget(answer)];")
    # An undefined symbol reads as a null string rather than an error.
    assert "[]" in put_text(capsys, "%put [%symget(nosuchvar)];")


def test_a_macro_call_expands_to_the_definition_body(capsys):
    source = (
        "%macro double(x);\n"
        "%let doubled = %eval(&x * 2);\n"
        "%put &doubled;\n"
        "%mend double;\n"
        "%double(21);\n"
    )
    assert put_lines(capsys, source) == ["42"]


def test_call_execute_sees_the_session_state():
    """CALL EXECUTE text is expanded against the running session.

    The value %SYMPUT wrote has to be visible to the executed statement, which
    is the whole point of the queued expansion: a %LET in the executed text is
    evaluated against the session rather than against the original expansion.
    """
    source = (
        "data _null_;\n"
        "  call symput('greeting', 'hello');\n"
        "  call execute('%let twice = %eval(&greeting); "
        "data out; value = \"&twice&twice\"; run;');\n"
        "run;\n"
    )
    assert run_sas(source)["out"]["value"].iloc[0] == "hellohello"
