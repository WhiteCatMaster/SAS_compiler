# sas-compiler

> **Disclaimer:** SAS and SAS Studio are registered trademarks of SAS Institute Inc.,
> Cary, NC, USA. This project is an independent open-source compiler for the SAS
> language and is **not affiliated with, endorsed by, or in any way associated with
> SAS Institute Inc.** The SAS language specification referenced here is derived
> solely from publicly available SAS documentation.

A compiler for (a substantial subset of) the SAS language: the macro
language, the DATA step, and several common PROC steps. It compiles SAS
source to plain Python (pandas + duckdb), which you can run directly.

It is a real multi-stage compiler, not a line-by-line translator:

```
SAS source
   │
   ▼
sas_compiler/macro.py     macro preprocessor (%macro/%mend, %let, %if/%do,
   │                      &var resolution) — a recursive-descent scanner
   │                      over the raw text, producing plain SAS text
   ▼
sas_compiler/lexer.py     tokenizer
   ▼
sas_compiler/parser.py    recursive-descent parser -> AST
   │                      (sas_compiler/ast_nodes.py)
   ▼
sas_compiler/codegen.py   AST -> Python source (pandas/duckdb)
   ▼
sas_compiler/runtime.py   support library the generated code calls into
                          (missing-value semantics, BY-group iteration,
                          SAS built-in functions)
```

## Install

```
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

## Usage

```
sasc program.sas --run                 # compile and execute immediately
sasc program.sas --run --log run.log   # also save a SAS-style LOG file
sasc program.sas -o program.py         # write the generated Python
sasc program.sas --emit-macro          # show macro-expanded SAS (debugging)
sasc program.sas --check               # parse + validate code generation; report errors, run nothing
sasc --version                         # print the installed version and exit
```

Or from the repo without installing: `python -m sas_compiler.cli program.sas --run`.

The command-line runner prints SAS-style step headers and `NOTE:` lines to
its LOG stream (alongside the normal procedure LISTING).  Pass `--log PATH`
to save the same LOG separately, or `--no-log` to suppress it.  Code that
embeds the compiler can opt into the same behavior with
`runtime.configure_log(path, echo=True)`; embedded execution leaves the
historic stdout-as-LISTING behavior unchanged unless it configures the log.

See `examples/*.sas` for programs covering macros, arrays, DO loops,
BY-group processing, MERGE, dataset options, PROC SQL, and the focused
metadata report in `examples/proc_var.sas`.

## Recent fixes

A few small but load-bearing fixes are worth calling out for contributors:

* **The macro expression evaluator did not follow the published precedence,
  and read two DATA-step operators as logical ones**
  (`sas_compiler/macro.py`): "Macro Expressions" in the Macro Language
  Reference numbers the operators, tightest first — `**` 1, prefix `+`/`-` 2,
  `NOT` 3, `*` `/` 4, binary `+` `-` 5, the comparisons 6, `AND` 7, `OR` 8.
  Two things followed from that table and were not implemented:
  - `NOT` binds *tighter* than the comparisons, so `%eval(not 2 = 3)` is
    `(not 2) = 3` and evaluates false, where reading it as `not (2 = 3)` gives
    true. That is the reason the documented way to negate a comparison is to
    parenthesize it, and it is the one place where a program that was not
    obviously wrong changes answer: `%if not %eval(&x) = 5 %then` now means
    `(%if (not &x) = 5)`, so write `%if not (%eval(&x) = 5) %then` (or `%eval(not
    (&x = 5))`) for the negation you meant. `NOT`'s `^` and `~` spellings now
    bind the same way.
  - The macro operator set is a *subset* of the DATA step's: there is no
    concatenation operator, and `&&` belongs to the word scanner (delayed
    macro-variable resolution), not to an expression. Both used to be read as
    OR and AND, so `%eval('a' || 'b')` was `1` and `%eval(a || b)` was a
    boolean. They are now refused with a message naming the real spellings
    (`&` for AND, `|` for OR). The documented symbols themselves, the single
    `&` and `|`, were not accepted at all: `%eval(1 | 0)` silently evaluated to
    the left operand, because the parser stopped at the bar and ignored it.

  `%SCAN` also used a narrower default delimiter set than the reference
  documents (` ,;.`) where the entry lists the same ASCII set the DATA step's
  `SCAN` uses, so `%scan(a!b, 2)` was the whole string; it now shares the
  documented set. `%SUBSTR` with a position below `1` is a null value, matching
  the `SUBSTR()` function whose semantics it follows, instead of Python's
  "one from the end" slice — `%substr(abc, 0, 3)` was `ab`. An iterative `%DO`
  with `%BY 0` is an error ("%BY specifies an integer (other than 0)") rather
  than a silent zero-iteration loop.

* **`%GLOBAL`/`%LOCAL` dropped every initial value and invented a symbol**
  (`sas_compiler/macro.py`): the list was split on blanks, so
  `%local hidden = yes;` declared `hidden` as *blank* and created a second
  macro variable named `yes` — and with `%GLOBAL` that stray name was published
  to the global table. The list is now parsed the documented way, blanks and
  commas both separating items, with an optional initial value per item
  (`%LOCAL first, second = 2, third;`), and a name that may come from a text
  expression (`%LOCAL &prefix._n;`). A value with blanks in it survives
  (`%LOCAL msg = hello world;`), and an existing value is still left alone by
  either statement, as both entries require.

* **`ROUND` rounded ties to even, in binary**
  (`sas_compiler/runtime.py`, `sas_compiler/macro.py`): the implementation was
  Python's `round(value / unit) * unit`, which answers two different questions
  from SAS's. A tie goes to the multiple with the larger absolute value — the
  Language Reference is explicit that `ROUND` "returns the multiple with the
  larger absolute value" and that `ROUNDE` is the even-multiple variant — so
  `round(2.5)` was `2` and `round(-0.5)` was `0` where SAS gives `3` and `-1`.
  And the rounding is done on the decimal value, not on the binary one: SAS
  "returns the value that is based on decimal arithmetic", so `round(0.33,0.1)`
  is `0.3` and not `3*0.1` (`0.30000000000000004`), and `round(2.675,0.01)` is
  `2.68`. Both paths now round in a `decimal` context built from the shortest
  decimal representation of the value, and a unit below one that is the
  reciprocal of an integer — which covers every power of ten — is applied as a
  division, so `round(pi, 1/7)` is exactly `22/7` as the entry's own example
  requires. A missing, zero, or negative unit now yields missing instead of
  raising `ValueError` from `round(nan)`. The one documented SAS behavior that
  is deliberately not reproduced is its "fuzzing": a value within roughly
  `value * 1e-12` of the halfway point counts as exactly halfway, so SAS rounds
  `0.5 - 10**-13` up to `1`. The environment-dependent table in the ROUND entry
  notes that even its own reproduction is approximate, so only an exact tie is
  treated as a tie here.

* **The default word delimiters were a guess**
  (`sas_compiler/runtime.py`, `sas_compiler/macro.py`): `SCAN`, `COUNTW`, and
  `FINDW` split words on blank, comma, semicolon, period, hyphen, and slash.
  SAS documents one fixed set for an ASCII machine — "the default delimiters
  are as follows: blank `!` `$` `%` `&` `(` `)` `*` `+` `,` `-` `.` `/` `;` `<`
  `^` `|`" — so `scan('2+2=4', 2)` was `'2+2=4'` where SAS splits it into `2`
  and `2=4`, and `scan('a!b', 2)` was the whole string. The set is now the
  shared constant `runtime.DEFAULT_DELIMITERS`, which the Language Reference's
  own `COUNTW` example table confirms: `2+2=4` is 2 words, `/unix/path/...` is
  5, and `\Windows\Path` stays 1 because a backslash is not a delimiter.

* **Three character functions did not follow their documented rule**
  (`sas_compiler/runtime.py`), all found by re-deriving the answer rather than
  by reading the code:
  - `CATX` neither trimmed its items nor suppressed the delimiter for a blank
    one, so `catx('-', '  a  ', '  ', '  b  ')` was `'  a  -  b  '`. The entry
    says an item is appended "omitting leading and trailing blanks", and that
    "blank items do not produce delimiters ... nor do blank items produce
    multiple consecutive delimiters", so it is now `'a-b'`.
  - `LENGTHN` was an alias for `LENGTH`. They differ on a blank value:
    "LENGTH returns a value of 1 for blank character strings, whereas LENGTHN
    returns a value of 0". `LENGTHN('  ')` is now `0`.
  - `COUNTC` ignored the `T` modifier, so the entry's own example
    (`countc('Baboons Eat Bananas ', 'abc', 'ivt')`) counted the trailing blank.
  `INDEX`, `INDEXC`, and `VERIFY` also gained the excerpt *list* their SAS
  signature has, so `indexc('ABC.DEP (X2=Y1)', '0123', ';()=.')` is now the
  documented `4` (it searched only the first excerpt and answered `11`), and a
  list is no longer a `TypeError` from the running program.

* **The macro `%SYSFUNC` copies of the function library had drifted**
  (`sas_compiler/macro.py`): the macro processor is a standalone first pass and
  deliberately does not import the runtime, so the two implementations are
  mirrored by hand — and had drifted. `%SYSFUNC(ROUND(2.5))` answered `2`,
  `%SYSFUNC(LENGTH('abc  '))` counted trailing blanks, `%SYSFUNC(REPEAT('x',2))`
  repeated twice where SAS repeats `n+1` times, `%SYSFUNC(COUNTC('abc','abc'))`
  counted substrings, `%SYSFUNC(SCAN(...))` used a narrower delimiter set and
  ignored a negative word index, `%SYSFUNC(SUBSTR('abc',0,2))` clamped the start
  to `1`, and `%SYSFUNC(DEQUOTE('"abc"'))` returned the quotes. All of them now
  match the runtime, and `PROPCASE`, `REVERSE`, `COMPBL`, and `COUNTW` are
  implemented there instead of being passed through as raw text. Two differences
  are properties of the macro language and stay: a macro value has no trailing
  blanks, and there is no missing value, so `LENGTH('')` is `0` under `%SYSFUNC`
  while the DATA step reports `1` for a blank.

* **A wrong argument count reached the runtime**
  (`sas_compiler/codegen.py`, `sas_compiler/parser.py`): the supported function
  surface had ad-hoc arity checks for seven functions, so everything else fell
  through to generated Python. `indexc('a', 'b', 'c')` raised `TypeError: ...
  takes 2 positional arguments but 3 were given` once per row, long after
  `sasc --check` had reported `OK`; `intck('day', 1, 2, 'same')` and
  `today(1)` did the same. There is now one `_FUNC_ARITY` table of the
  documented bounds, checked while generating code and reported with the line
  and the offending statement, in the same shape as the other compile-time
  errors. A wider SAS signature that this compiler does not implement (`SCAN`'s
  modifier argument, `COMPRESS`'s character-class modifiers, `INDEXW`'s
  modifiers) stops at the implemented arity rather than being mis-called.
  `PUT`/`INPUT` had the opposite failure: a third argument was silently
  dropped, so `put(1,'comma5.','extra')` compiled to a *different* question and
  answered it. The parser now collects the extra arguments, and both the count
  and a non-format second argument are rejected. `EXP(1000)` likewise returns
  missing instead of raising `OverflowError`, since SAS has no infinity.
  See `tests/test_function_oracles.py`, which sweeps every supported function
  from 0 to 5 arguments and requires an error rather than a run-time
  `TypeError`, and cross-checks the two implementations function by function.

* **PROC PRINT case-insensitivity** (`sas_compiler/codegen.py`):
  SAS variable names are case-insensitive; `proc print var=MyVar` must match
  a dataset column `MYVAR` or `myvar`. The codegen now builds a
  `lower() -> actual-name` map for `VAR` and `BY` filtering instead of
  exact-match `c in _df.columns`, so `VAR`, `BY`, and `ID` columns are
  resolved case-insensitively and the generated `*_miss` warnings use the
  same normalized lookup.

* **CLI error handling** (`sas_compiler/cli.py`): `sasc missing.sas --run`
  and unreadable inputs now fail gracefully. File reads use
  `open(..., encoding="utf-8", errors="strict")` wrapped in `OSError`
  handling that prints `"<input>: error: cannot read file: ..."` to stderr
  and returns exit 1, instead of raising an unhandled traceback. Macro,
  parse, and codegen errors continue to be reported as
  `"<input>: error: ..."` via the shared `MacroError`/`ParseError`/
  `CodegenError` path.

* **Backward `FIND`/`FINDW` returned a positive position**
  (`sas_compiler/runtime.py`): in SAS a negative `start` argument means
  "search right-to-left", which the function signals by returning a
  *negative* position. `FINDC` implemented that correctly, but `FIND` and
  both `FINDW` search paths returned the positive 1-based position, so
  `find("abc abc", "abc", "", -4)` reported `1` where SAS reports `-1` —
  which defeats the standard `abs(find(...))`-free sign test callers use to
  tell the two directions apart. All three paths now return a negative
  position for a backward search (and still `0` for no match), matching
  `FINDC` and SAS.

* **Character comparison ignored SAS blank-padding** (`sas_compiler/runtime.py`):
  the shared `_cmp` helper used raw Python string comparison, so trailing
  blanks changed the result: `'A' = 'A '` was false and `'A' < 'A '` was
  true, the reverse of SAS, which compares operands as if blank-padded to a
  common width. A character column read at a fixed width therefore failed to
  match the same literal written without its trailing blanks. `IN` had
  always applied the correct rule through a separate helper (with a comment
  noting that `eq` deliberately did not); `_cmp` now implements the padding
  itself, so `=`, `<`, `>`, `BETWEEN`, `IN`, and the colon comparisons all
  agree, and `IN`'s separate path is reduced to the one case where it still
  differs — coercing a numeric against a character list. Leading and embedded
  blanks stay significant, so `'A' = ' A'` and `'A B' = 'AB'` remain false.
  See "Comparison semantics" below and
  `tests/test_comparison_semantics.py`.

* **PROC FREQ counted a blank character value as a level**
  (`sas_compiler/runtime.py`): `_freq_is_missing` returned pandas'
  `pd.isna(value)` directly when it produced a boolean, and `pd.isna('')`
  is `False`. A blank therefore read as a real level, so
  `tables g;` listed an empty level without the `MISSING` option and the
  percentages counted a value SAS would have excluded. The two tests are now
  combined: pandas is consulted for the NA sentinels it knows (`None`, `NaN`,
  `pd.NA`), and a blank falls through to the runtime's own `is_missing`, which
  already treats a blank string as missing. A literal `.` in a character
  column remains a real level, as in SAS.

* **`LENGTH`, `SUBSTR`, and `COMPBL` did not follow their SAS rules**
  (`sas_compiler/runtime.py`), all three found by differential testing
  against a directly-written oracle rather than by reading the code:
  - `LENGTH` counted trailing blanks, so `length('abc  ')` was `5` where SAS
    gives `3`. SAS's `LENGTH` and `LENGTHN` both ignore trailing blanks;
    `LENGTHC` is the variant that counts them, and it is now implemented and
    registered as a function name.
  - `SUBSTR` clamped a start below 1 to position 1, so `substr('abc', 0, 2)`
    returned `'ab'` where SAS returns blank. A non-positive start is now blank.
  - `COMPBL` returned blank for an all-blank input, because this runtime
    treats a blank string as missing. A blank string is a real value, so
    `compbl(' ')` is `' '` and `compbl('  ')` is `' '`; only a genuinely
    absent value (a numeric missing, or an empty string) yields blank.
  `tests/test_semantic_oracles.py` recomputes each answer independently
  (blank-padded comparison, neighbour scans, a day-by-day Sunday count)
  rather than asserting recorded values, so a helper cannot be wrong and
  self-consistent at the same time.

* **An unsupported PROC was deferred to a runtime error**
  (`sas_compiler/codegen.py`): an unrecognized procedure compiled into a
  generated function whose body was `raise NotImplementedError(...)`, so
  `sasc --check` reported `OK` for a program it could never run and the
  failure only appeared partway through execution. It is now a `CodegenError`
  at compile time, which is what `--check` is documented to catch. This
  matters most for near-miss names — `proc printo` for `proc printto`,
  `proc mean` for `proc means` — which previously ran silently until the
  step executed. The README's fail-closed section now covers PROC steps
  alongside statements and `CALL` routines.

* **Unquoted file paths and URLs in PROC options were truncated**
  (`sas_compiler/parser.py`): a file-valued option may be written unquoted
  (`OUTFILE=/tmp/out.csv`, `URL=http://host/api`), but the lexer splits those
  on `/`, `:`, and `.` and discards the whitespace separating one option from
  the next, so a single-token read kept only the first fragment —
  `outfile=/tmp/x.csv` became the filename `/` and raised
  `IsADirectoryError`, and `url=http://host/p` became just `http`. The value
  is now read from the raw source between the `=` and the next whitespace,
  which is SAS's own rule for an unquoted option value. Quoted values are
  still taken as one STRING token, and non-path options are unaffected.
  This only affected the unquoted spelling; every test and example in the
  repo quoted its paths, which is why the suite did not catch it.

* **Complex and infinite values leaked into numeric columns**
  (`sas_compiler/runtime.py`, `sas_compiler/codegen.py`): SAS numerics are
  64-bit doubles with no complex type, but `**` returned Python's complex
  result for a negative base with a fractional exponent, so
  `(-8) ** (1/3)` put `1+1.732j` into a numeric column. `spow` now returns
  missing for any non-real result. Separately, Python arithmetic overflows
  where SAS yields missing (`1e308 + 1e308` produced `inf`), so
  `finalize_dataset` now converts infinities to missing in numeric columns —
  cleaning at that boundary covers the `+`/`-`/`*` operators codegen inlines
  as plain Python, without threading a check through each. A `DATALINES`
  value too large for a double (`1e400`) is likewise read as missing. The
  sweep skips character and boolean columns, so `True`/`False` is never
  coerced to `1`/`0`.

* **Character functions returned `'.'` for a missing argument**
  (`sas_compiler/runtime.py`): `sas_text` renders a numeric missing as `'.'`,
  which is correct when a number is being *formatted* (`PUT`), but wrong
  inside a character function. In SAS a missing is the absence of a value, so
  `upcase(missing)` is blank, not a one-character dot. The affected functions
  now use a dedicated character-argument helper: `SUBSTR`, `UPCASE`,
  `LOWCASE`, `PROPCASE`, `TRIM`, `STRIP`, `LEFT`, `COMPRESS`, `COMPBL`,
  `INDEX`, `SCAN`, `CAT`, `TRANWRD`, `REVERSE`, `QUOTE`, and `DEQUOTE`.
  `LENGTH`/`LENGTHN` of a missing is now `1`, matching SAS, where the missing
  renders as a single `.`. The formatting path still uses `sas_text` and is
  unchanged. `TRANWRD` with a missing target now returns the source unchanged
  rather than splicing the replacement between every character.

* **DATA-step variables were carried forward between rows**
  (`sas_compiler/codegen.py`): the PDV dictionary persisted across loop
  iterations, so a value assigned on one row leaked into every row after it.
  SAS re-initializes a program-created variable to missing at the top of each
  iteration, which made `if last.g then flag = 1;` set `flag` on *every*
  subsequent row instead of only the last of its group. Generated code now
  resets program-created variables per row, excluding the two mechanisms that
  exist to carry a value across rows (`RETAIN` and non-`_TEMPORARY_` arrays).
  A related bug had `_TEMPORARY_` array initializers double-quoted into
  strings, so `array c{3} _temporary_ (100, 200, 300)` yielded the text
  `'100.0'` instead of `100`; those arrays are now re-initialized per row as
  SAS does.
* **BY-group `first.`/`last.` flags were wrong**
  (`sas_compiler/runtime.py`): `last.<var>` was computed from the next *key*
  rather than the next *row*, so a non-final row of a multi-row group could
  report `last.` true. With `MERGE`, which is a Cartesian product within a BY
  group, *every* row of a multi-row group was flagged both first and last.
  Flags are now derived per emitted observation. A related crash — a final
  row passing a `None` neighbour to the key comparator — is fixed too, and the
  three iterators (`concat`, `merge`, `update`) share one implementation.
* **An unterminated `DATALINES` block silently dropped later steps**
  (`sas_compiler/parser.py`): the block terminator is a line holding only `;`.
  When no such line existed, the parser consumed the rest of the file as data
  records, so every following step vanished with no diagnostic. It now raises
  a `ParseError` naming the line and column, consistent with the fail-closed
  policy used elsewhere.

* **`INTNX`/`INTCK` used the wrong interval boundaries**
  (`sas_compiler/runtime.py`, `sas_compiler/macro.py`): `INTNX` discarded the
  day-of-month and returned the first day of the target period, so
  `intnx('month', '15JAN2010'd, 1)` gave `01FEB2010` where SAS gives
  `15FEB2010`, and `intnx('qtr', '15FEB2010'd, 1)` gave `01APR2010` instead
  of `15APR2010`. It also advanced weeks by seven days, landing on the same
  weekday rather than the Sunday that bounds a SAS week, and never clamped
  to the last valid day of the target month. `INTCK` computed weeks as
  `days // 7`, so `intck('week', '01JAN2010'd, '10JAN2010'd)` reported `1`
  instead of `2`. Both now share one interval-boundary implementation, and
  the previously duplicated macro `%SYSFUNC` copy was corrected to match.
  See "Date interval functions" below and `tests/test_date_intervals.py`.

See "Row initialization and BY groups" below and
`tests/test_row_initialization.py`.

Verify locally:

```
.venv/bin/python -m sas_compiler.cli examples/basics.sas --run
.venv/bin/python -m sas_compiler.cli no_such_file.sas --run; echo $?
.venv/bin/python -m pytest tests/test_semantic_oracles.py tests/test_statistics_oracles.py tests/test_function_oracles.py -q
```

## What's supported

**Macro language:** `%LET`, `%MACRO`/`%MEND` (positional and keyword
params with defaults, arbitrarily nested calls), `%IF`/`%THEN`/`%ELSE`,
iterative/`%WHILE`/`%UNTIL` `%DO` loops (nestable inside each other and
inside `%IF`/`%THEN`/`%ELSE` branches), `&var`/`&&var` resolution
(including indirect references), `%PUT`, `%GLOBAL`/`%LOCAL` (a list of names
separated by blanks or commas, each with an optional initial value:
`%LOCAL a, b = 2, c;`),
`%EVAL`/`%SYSEVALF` (`%EVAL`/`%IF` use SAS's integer, truncating-division
arithmetic; `%SYSEVALF` uses real division; the operator set and precedence
follow the Macro Language Reference, so `NOT` binds tighter than the
comparisons — write `not (a = b)` to negate a comparison — and the `&`/`|`
spellings of `AND`/`OR` work alongside the words. `||` and `&&` are *not*
macro expression operators and are rejected, the first because the macro
language has no concatenation operator and the second because `&&` is the word
scanner's delayed resolution), `%STR`/`%NRSTR`, and the
text functions `%UPCASE`/`%QUPCASE`/`%LOWCASE`/`%SUBSTR`/`%QSUBSTR`/
`%SCAN`/`%QSCAN`/`%INDEX`/`%LENGTH`/`%TRIM`/`%LEFT`/`%QLEFT`/`%RIGHT`/
`%QRIGHT`/`%CMPRES`/`%QCMPRES`/`%COMPBL` (the `Q`-prefixed
forms behave the same as their plain counterparts here, since this
implementation never re-scans a function's result for further macro
triggers — there's nothing extra for the "quoted" variant to suppress;
`%SCAN` defaults to the documented ASCII delimiter set, the same characters the
DATA step's `SCAN` uses, and `%SUBSTR` returns a null value for a position
below 1),
plus the string-building and symbol functions `%VERIFY(string, set)`
(0 when every character of `string` is in `set`, otherwise the 1-based
position of the first character that is not; case-sensitive, and the
argument is a literal value rather than a symbol reference, matching SAS),
`%TRANWRD(source, from, to)` (literal, case-sensitive replacement of every
occurrence of `from` with `to`; an empty `from` returns `source` unchanged),
`%REPEAT(string, n)` (the string repeated `n + 1` times, so `%REPEAT('ab',2)`
is `ababab`; a non-numeric `n` evaluates to 0, and `n` is
clamped to 0..10000 so a runaway value cannot exhaust memory),
`%SYMEXIST`/`%SYMGLOBL`/`%SYMLOCAL` (1/0 for defined-in-any-scope /
defined-globally / defined-in-a-non-global-scope), `%SYMGET(name)`
(the symbol's value, or an empty string when undefined), and `%SYMDEL`
(deletes the symbol in the global scope and in the current local scope),
and `%INCLUDE "file.sas"` to splice in another source file. `%SYSFUNC`
supports `TODAY`/`DATE`/`TIME`/`DATETIME` (each accepting a trailing outer
format argument, e.g. `%SYSFUNC(TODAY(), DATE9.)`), `TRIM`/`BTRIM`/`STRIP`/
`LEFT`/`RIGHT`/`UPCASE`/`LOWCASE`/`PROPCASE`/`REVERSE`/`COMPBL`/`DEQUOTE`/
`QUOTE`, `LENGTH`/`LEN`/`LENGTHN`/`LENGTHC`, `SUBSTR`/`SUBSTRN`,
`SCAN`/`QSCAN`, `INDEX`/`FIND`, `TRANWRD`, the
concatenation family `CAT`/`CATS`/`CATT`/`CATX` (`CATX` skips blank
arguments), `COMPRESS` (with an optional character list to remove),
`VERIFY`, `COUNT`/`COUNTC`/`COUNTW`, and `REPEAT` (SAS's `n + 1` copies);
the numeric helpers `ABS`, `CEIL`, `FLOOR`, `INT`, `SQRT`, `ROUND`
(including SAS's round-to-a-unit form `ROUND(value, unit)`, with the tie going
to the larger absolute value and the rounding done in decimal arithmetic, as in
the DATA step), `MOD` (SAS
remainder semantics, so `MOD(-10,3)` is `-1`), `SIGN`, `LOG`/`LOG10`/`EXP`,
`MIN`/`MAX`/`SUM`/`MEAN`; the date helpers `MDY`, `YEAR`/`MONTH`/`DAY`,
`INTCK`/`INTNX` (day/week/month/year units); the symbol helpers `SYMGET`/
`SYMEXIST`/`SYMGLBL`/`SYMLOCAL`; and a legacy macro-only numeric helper
for `PUTN`/`PUTC`/`INPUTN`/`INPUTC`/`INPUT` (the macro path's
`COMMAw.d`/`DOLLARw.d`/`PERCENTw.d`/`Zw.d` subset). The macro-path
`PUTN`/`INPUTN` names are not DATA-step expression functions and do not
provide a format/informat registry. An unrecognized `%SYSFUNC(...)` name
is passed through as literal text rather than raising — this long-standing
best-effort behavior differs from the fail-closed policy used for
unsupported top-level statements, and is preserved for compatibility.

`%INCLUDE` resolves a macro variable in the filename
(`%include "&prefix;_setup.sas";`), ignores trailing options up to the
terminating `;` (e.g. `%include "file.sas" / source2;` — the `source2`
option is accepted and ignored), and fails closed with a source
line/column for a missing terminating `;`, a missing filename, an
unreadable file, a circular include (the error names the full
`a.sas -> b.sas -> a.sas` chain), or an include nested deeper than 20
levels.

**DATA step:** `SET`/`MERGE` (with `BY`, including multi-level
`first.`/`last.` group processing), dataset options (`DROP=`, `KEEP=`,
`RENAME=`, `WHERE=`, `IN=`), `ARRAY` (including `array x{n} (v1, v2, ...)`
initializer lists, numeric or character, with or without explicit element
names, explicit bounds via `array x{2020:2023}`, multi-dimensional arrays
(`array grid{3,4} g1-g12;` / `array rev{1:2, 2023:2024} ...;`, subscripted
`grid{i,j}`, row-major flat storage, up to 3 dimensions tested) and
`_TEMPORARY_` lookup arrays) plus `DIM()`/`HBOUND()`/`LBOUND()` (with an
explicit dimension-number argument for multi-dim arrays, e.g. `DIM(grid,1)`)
and `DO OVER` (flat row-major iteration for multi-dim arrays),
`RETAIN`, the sum statement
(`var + expr;`), `DO`/`DO WHILE`/`DO UNTIL`/iterative `DO`, `IF`/`THEN`/
`ELSE` and subsetting `IF`, `SELECT (expr); WHEN (...) ...; OTHERWISE ...; END;`
(both value-list and bare-condition forms), `STOP`/`LEAVE`/`CONTINUE` (with
correct `CONTINUE` semantics inside iterative and `DO UNTIL` loops),
`UPDATE master trans; BY ...;` (non-missing transaction values overlay the
master, one output row per BY group), `OUTPUT` (single or multiple output datasets),
`DROP`/`KEEP`/`LENGTH`, `WHERE`, `PUT` values and expressions (including
numeric/string literals, comma separators, common numeric formats such as
`COMMAw.d`, `PERCENTw.d`, and `DOLLARw.d`, character formats such as `$w.`/
`$CHARw.`, and a trailing `@` to continue the current record), `CALL SYMPUT`/
`CALL SYMPUTX`/`CALL SYMGET`/`CALL MISSING`/`CALL EXECUTE` (one macro session
and WORK library are shared by the current program: runtime macro values and
macro definitions are available to later queued source, and queued SAS source
runs after the current step, before the next one -- the classic "generate one code
block per driver-dataset row" idiom),
`PUT` values and expressions (including numeric/string literals, comma
separators, common numeric formats such as `COMMAw.d`, `PERCENTw.d`, and
`DOLLARw.d`, character formats such as `$w.`/`$CHARw.`, and a trailing `@`
to continue the current record), `INPUT`/`DATALINES`/`CARDS`, `INFILE "path"
[DLM=..] [DSD] [FIRSTOBS=n] [OBS=n]` for external text files (short lines padded
MISSOVER-style), `FILE "path" [MOD]` redirecting `PUT` to a file (`FILE LOG`/
`PRINT` stay on stdout), `ABORT ["msg"]`, `DELETE`, `RETURN`, `LABEL` (shown as
`PROC PRINT` column headers), the `_N_` automatic row counter, a HASH
object for key-based lookups (`DECLARE HASH h(DATASET: "ds")`,
`.DEFINEKEY()`/`.DEFINEDATA()`/`.DEFINEDONE()`, `.FIND()`/`.ADD()`/
`.REMOVE()`/`.CHECK()`/`.OUTPUT(DATASET: "name")`, with `KEY: expr`
arguments or the current PDV's key-variable values when omitted), a
`SET dataset KEY=indexname;` keyed lookup for the same kind of
table-lookup pattern without a separate HASH object, date/time/datetime
literals (`'01JAN2010'd`, `'12:34't`, `'01JAN2010:12:34:56'dt`),
`TITLE`/`FOOTNOTE` (shown on `PROC PRINT` output), and a broad function
library (date-interval semantics are described under
"Date interval functions" below; string,
numeric, date, `LAG`, `DIF`, `IFN`/`IFC`, `COALESCE`,
`TRANSLATE`, `VERIFY`, `PRXMATCH`, `COMPBL`, `REVERSE`, `QUOTE`,
`DEQUOTE`, `FINDC`, `FINDW`, etc).

**Fail-closed validation:** unknown top-level statements such as
`ATTACH` are compile-time errors, as are unknown options on DATA outputs and
DATA-step `SET`/`MERGE`/`UPDATE`/`INFILE` statements, unknown `CALL`
routines, unsupported `PROC` steps (rather than becoming a silent
`pass` or a runtime `NotImplementedError`), and a call to a supported
function with the wrong number of arguments (`codegen._FUNC_ARITY` holds the
documented bounds, so `indexc('a','b','c')` is an error naming the line rather
than a `TypeError` once the program is already running, while a *wider* SAS
signature that is not implemented stops at the implemented arity);
`--check` runs that validation too and reports the source line and statement
context. The standalone
`RUN`/`QUIT` terminators and the documented no-op `OPTIONS CMPLIB=` global
remain accepted, and the unsupported ODS destinations/options listed below
remain safely ignored as documented.

### Focused expression-function and operator scope

The following common expression forms are supported end to end in DATA-step
code:

- `LPAD(source, length [, pad])` and `RPAD(source, length [, pad])` return a
  character value of the requested width. An overlong source is truncated
  from the right; an omitted pad is one blank; a non-empty multi-character pad
  is repeated and truncated to the needed width. The runtime supports dynamic
  lengths up to 32,767 characters, but does not model SAS character-column
  descriptor lengths.
- `LENGTH(value)` and `LENGTHN(value)` return the length ignoring trailing
  blanks, so `length('abc  ')` is `3`; `LENGTHC(value)` is the variant that
  counts them (`5`). A blank value is `1` under `LENGTH` and `0` under
  `LENGTHN`, as the Language Reference specifies. A missing value renders as
  the single `.` character, so its length is `1` under all three, while an
  empty string is `0` under `LENGTHN` and `LENGTHC`.
- `COMPBL(value)` reduces every run of two or more blanks to one. A blank
  string is a real value rather than an absence, so `compbl(' ')` is `' '`.
- `SCAN(string, count [, chars])` returns the `count`-th word, counting from
  the right when `count` is negative; a `count` beyond the last word returns
  blank. `COUNTW` counts those words and `FINDW` searches for one of them, and
  all three default to SAS's documented ASCII delimiter set
  (`runtime.DEFAULT_DELIMITERS`: blank, `!`, `$`, `%`, `&`, `(`, `)`, `*`, `+`,
  `,`, `-`, `.`, `/`, `;`, `<`, `^`, `|`), so `scan('2+2=4', 2)` is `'2=4'`
  and a backslash is an ordinary word character. The modifier arguments of
  these three functions (the `M`/`Q`/`K`/character-class modifiers) are not
  implemented and are rejected at compile time.
- `CATX(delimiter, item-1, ...)` joins its items, trimming leading and
  trailing blanks from each and dropping a blank or missing item entirely —
  a blank item contributes no delimiter, so `catx('-', 'a', '  ', 'b')` is
  `'a-b'`. `CATS` trims each item and concatenates without a delimiter, while
  `CAT` keeps the blanks.
- `INDEX(source, excerpt-1, ...)` returns the 1-based position of the first
  excerpt found, `INDEXC(source, excerpt-1, ...)` the position of the first
  character appearing in any of them, and `VERIFY(source, excerpt-1, ...)` the
  position of the first character appearing in *none* of them. The excerpts are
  a list, as in SAS, so `indexc('ABC.DEP (X2=Y1)', '0123', ';()=.')` is `4`.
- `SUBSTR(source, start [, length])` requires a 1-based start; a start below
  `1` returns blank rather than clamping to the first character.
- `INDEXW(source, word [, delimiters])` returns the 1-based position of a
  delimiter-bounded word, or `0` when it is absent. The delimiters default to
  the same ASCII set as `SCAN`/`COUNTW`, leading/trailing delimiters are
  removed from `word`, and matching is case-sensitive. It is not the broader
  `FINDW` modifier/start-position interface.
- `STRTOK(source [, delimiters [, part]])` returns a 1-based token. Every
  character in `delimiters` is a separator (the default is one blank),
  repeated separators are skipped, and an out-of-range part returns a blank
  character value. This is deliberately stateless; C-style `strtok(NULL, ...)`
  continuation is not part of the expression language.
- `IN` and `NOT IN` accept a non-empty parenthesized list separated by commas
  or whitespace. Character membership follows SAS comparison rules for this
  operator: trailing blanks are ignored, while leading/embedded blanks and
  character case remain significant. The unsupported SAS colon range/prefix
  forms (for example `1:5`) and nested `IN` predicates are rejected during
  parsing rather than silently truncated.
- `expr BETWEEN low AND high` (and the `NOT BETWEEN` / `NOT expr BETWEEN`
  spellings) is an inclusive range test that reuses the same `ge`/`le`
  comparison helpers as the `>=`/`<=` operators, so SAS's missing-value
  ordering applies and a missing `expr`/bound is never treated as in range.
  The `AND` keyword is required; omitting it is a parse error rather than a
  silently truncated expression. Because it is a first-class expression node
  (not a macro-level rewrite), it composes with the rest of the expression
  grammar and is preserved by `DO OVER` array-subscript rewriting.
  See `examples/between_colon.sas`.

### Comparison semantics

`=`, `^=`, `~=`, `<`, `>`, `<=`, `>=`, their colon-modified forms, `BETWEEN`,
and `IN` all share one comparison core, so they share one set of SAS rules:

- **Character values are blank-padded.** SAS compares two character operands
  as if the shorter one were padded with blanks out to the length of the
  longer, so `'A' = 'A '` is true, `'A' < 'A '` is false, and `'A' < 'AB'` is
  true. This matters in practice because a character column read at a fixed
  width keeps its trailing blanks, and a literal written without them still
  has to match. Only *trailing* blanks are insignificant: a leading or
  embedded blank is a real character, so `'A' = ' A'` is false and
  `'A B' = 'AB'` is false. Character comparison is case-sensitive, and a
  blank sorts before every letter.
- **Numeric missing sorts lowest.** A missing value compares less than every
  number (`missing < 0` is true) and greater than nothing, so `missing >= 0`
  is false. Two missings are equal to each other, and every comparison
  against a missing is false except `missing = missing`.
- Comparing a numeric value against a character one is a type error in real
  SAS. This runtime coerces instead, and the coercion differs by operator:
  `IN` renders the number as SAS text (`1.0` becomes `'1'`, so `1.0 IN ('1')`
  is true), while the ordinary comparison operators use Python's `str`
  (`1.0` becomes `'1.0'`). Prefer comparing like types.
- **A character value's missing is blank, not a dot.** A lone `.` read into
  a character `INPUT` field is a period — a real value — so `tables g;` on
  `A, A, .` correctly reports three observations and lists `.` as a level. A
  *blank* field is the missing value, and is excluded unless the `MISSING`
  option asks for it. Numeric missing still renders as `.` under a format,
  which is a separate rule.
- **A missing argument to a character function is blank, not `'.'`.** This is
  a different rule from formatting: `PUT(missing, ...)` renders a dot, but
  `upcase(missing)`, `substr(missing, 1, 3)`, and `cat('v=', missing)` all
  yield blanks, and `length(missing)` is `1` (the single `.` character SAS
  would show). A blank string is also treated as missing throughout this
  runtime, a documented simplification of SAS's distinction between a blank
  character value and a true missing; a real numeric `0` is never mistaken
  for either. See `tests/test_char_missing.py`.
- **A numeric column never holds a complex number or an infinity.** `**` with
  a negative base and a fractional exponent is missing rather than the
  `1+1.732j` Python computes, and arithmetic that overflows (`1e308 + 1e308`,
  `2 ** 1024`) is missing rather than `inf`, matching SAS. A `DATALINES` value
  too large for a double (`1e400`) is read as missing for the same reason.
  Boolean columns are exempt from the overflow sweep, so a comparison result
  stays `True`/`False` instead of being coerced to `1`/`0`.
  See `tests/test_numeric_overflow.py`.

### Row initialization and BY groups

Two DATA-step rules that are easy to get wrong, because getting them wrong
still produces plausible-looking output:

- **A program-created variable starts every row missing.** Assigning inside a
  conditional does not carry the value forward:

  ```sas
  set a; by g;
  if last.g then flag = 1;   /* flag is missing on the other rows */
  ```

  `RETAIN` and a plain (non-`_TEMPORARY_`) `ARRAY` are the mechanisms for
  deliberately carrying a value across rows, and both still do. A
  `_TEMPORARY_` array is the opposite case: SAS re-initializes it at the top
  of every iteration, to its init list when one is given and to missing
  otherwise, so `array c{3} _temporary_ (100, 200, 300);` yields the numbers
  `100`/`200`/`300` on *every* row rather than persisting writes.
  Variables supplied by an incoming `SET`/`MERGE`/`UPDATE`/`INPUT` row are
  never reset, since they are assigned each row anyway.
- **`first.<var>`/`last.<var>` describe observations, not keys.** `first.` is
  true on the first row where that variable (or any variable to its left in
  the `BY` list) differs from the previous row; `last.` is true on the last
  such row. For a multi-level `BY a b`, the last row of every `a` is also the
  last of its `a b` subgroup. Because `MERGE` is a Cartesian product within a
  BY group, a group with more than one row emits more than one observation, and
  only the first is `first.` while only the last is `last.` — a single-row
  group is both. See `tests/test_row_initialization.py`.

### Date interval functions

`INTNX` and `INTCK` follow SAS's two easily-confused rules:

- `INTNX(interval, start, n)` with the default alignment keeps the
  **day-of-month**, so `intnx('month', '15JAN2010'd, 1)` is `15FEB2010` and
  not `01FEB2010`. `week` is the exception — SAS weeks begin on Sunday, so
  the result is always a Sunday: advancing one week from Friday `15JAN2010`
  gives Sunday `17JAN2010`, and from Friday `01JAN2010` gives Sunday
  `03JAN2010`. `month` and `year`
  advance the same-named period keeping the day (and month, for `year`);
  `qtr` and `semiyear` land on the first month of the target period with the
  original day-of-month, matching the canonical SAS example
  `intnx('qtr', '15FEB2010'd, 1)` = `15APR2010`. The day is clamped to the
  last valid day of the target month, so `intnx('month', '31JAN2010'd, 1)` is
  `28FEB2010` (`29FEB` in a leap year) and `intnx('year', '29FEB2012'd, 1)`
  is `28FEB2013`.
- `INTCK(interval, start, end)` counts the interval **boundaries** inside
  `(start, end]` — not elapsed days divided by the interval length. Week
  boundaries are Sundays, so `intck('week', '01JAN2010'd, '10JAN2010'd)` is
  `2` (crossing 03JAN and 10JAN) rather than the `1` a `days // 7`
  calculation gives. `day` is the exception: it counts whole days and, as in
  SAS, is **signed** when `end` precedes `start`; the coarser intervals count
  boundaries and so return `0` for a reversed span.
- The two are consistent by construction: `intck(unit, a, b)` equals the
  number of `n > 0` for which `intnx(unit, a, n) <= b`.
- The macro `%SYSFUNC(INTCK(...))`/`%SYSFUNC(INTNX(...))` path implements
  the same rules. It is a mirrored standalone copy rather than a call into
  `runtime.py`, because the macro processor is the pipeline's first pass and
  deliberately avoids importing the pandas/duckdb runtime; the two are kept in
  step by `tests/test_date_intervals.py`, which asserts they agree.
  See `tests/test_date_intervals.py`.
- The colon/truncated-comparison operators `=:`, `^=:`/`~=:`, `<:`, `>:`,
  `<=:`, and `>=:` — plus their keyword spellings `EQ:`, `NE:`, `LT:`, `GT:`,
  `LE:`, `GE:` — compare only up to the length of the shorter operand, which
  is what makes a prefix test like `name =: "Al"` true for `"Alice"`. For
  numeric operands the modifier has no effect and falls back to an ordinary
  comparison. The modifier applies to comparison operators only: `CONTAINS`
  and the `?`/`LIKE` operators reject a trailing `:` with an explicit parse
  error instead of approximating a truncated substring test, since none of
  the real SAS `CONTAINS:`/`LIKE:` rewrites are implemented here.

### FIND / COUNT function family

The search functions support the common SAS optional `modifiers` and
`start` arguments:

- `FIND(string, substring [, modifiers [, start]])` and
  `FINDC(string, chars [, modifiers [, start]])` return the 1-based
  position of the match, or `0` when absent. `FINDC` matches any single
  character of `chars`; `FIND` matches the whole `substring`. Both accept
  the 3-argument numeric shorthand `FIND(string, substring, start)`, where
  a numeric third argument is read as a start position rather than as
  modifiers. A negative `start` searches right-to-left and returns a
  negative position, and `start = 0` means "search the whole string".
- `FINDW(string, word [, chars [, modifiers [, start]]])` returns the
  1-based position of a delimiter-bounded word, or `0`. Every character in
  `chars` is a separator; when `chars` is omitted the SAS default delimiter
  set (`DEFAULT_DELIMITERS`) is used.
- `COUNT(string, substring [, modifiers])` counts non-overlapping
  occurrences of `substring`, `COUNTC(string, chars [, modifiers])` counts
  characters that appear in `chars`, and `COUNTW(string [, chars [,
  modifiers]])` counts words. As in SAS, the `COUNTW` second argument is
  read as `chars` and not as `modifiers`, so callers wanting `COUNTW`
  modifiers must pass `chars` explicitly (use `""` for the default set).
- The supported modifiers are `I` (case-insensitive) and `T` (trim blanks
  from both arguments), and `COUNTC` additionally accepts `V` to count the
  complement — the characters *not* in `chars` — combinable as `VI`.
  `COUNTW` additionally accepts `T`. Numeric-missing string/char
  arguments are treated as blank (yielding `0`); a missing `modifiers` or
  `start` propagates as numeric missing, matching the `LPAD`/`STRTOK`
  convention elsewhere in this runtime.
- Calls with the wrong number of arguments (for example `COUNT(s)`, or a
  5-argument `FINDW`) are rejected during code generation rather than
  silently dropping the extra values. This is no longer special-cased per
  function: `codegen._FUNC_ARITY` records the bounds of the whole supported
  surface, so an unsupported count anywhere is a compile-time error carrying
  the line and the offending statement. `MOD` is worth singling out because it
  looks wrong to a Python reader and is not: "the result has the same sign as
  the first argument", so `mod(-10, 3)` is `-1` and `mod(10, -3)` is `1` — the C
  `fmod` convention, not Python's `%`.

`INPUTN()` and `PUTN()` are intentionally **not** supported as DATA-step
expression functions in this focused change. They require a persistent
informat/format registry, which this runtime does not have; calls to either
name are rejected during code generation instead of being approximated. The
existing `INPUT()`/`PUT()` functions and the separately implemented macro
`%SYSFUNC` path have their own documented subsets and do not imply registry
support for the `N` forms.

**PROC steps:** `PRINT` (with an `Obs` column (or `ID` values) and
`FORMAT`-aware display,
plus `VAR`, `WHERE`, `OBS=`/`FIRSTOBS=`, `NOOBS`, and a `SUM` totals row),
`CONTENTS` (NOBS plus variable names/types), `CATALOG` (listing the
current WORK datasets with `CONTENTS`/`CONTENTS OUT=`, plus safe `DELETE` and
`CHANGE`/`RENAME` operations on those datasets), `VAR` (a focused, read-only
variable-metadata report: `DATA=` is required; `NOPRINT` suppresses the
report; `LABEL` and `FORMAT` statements override the corresponding existing
metadata for the report without rewriting the source dataset; `OUTPUT OUT=`
(or the `OUT=` PROC-statement alias) writes one row per column with
`position`, `name`, `type` (`num`/`char`), `length`, `label`, and `format`).
Numeric lengths use the conventional 8-byte value, while character lengths
are the maximum observed nonmissing string width (minimum 1), because this
runtime does not retain SAS descriptor lengths. `LENGTH` and `INFORMAT`
statements are recognized but rejected explicitly rather than being silently
ignored, since the runtime has no persistent representation for them), `SORT` (`BY`, `OUT=`,
`NODUPKEY`, `NODUP`/`NODUPRECS`, `DUPOUT=`), `MEANS`/`SUMMARY` (`CLASS`, `VAR`,
`OUTPUT OUT=`, explicit stat keywords — `N MEAN STD MIN MAX SUM
MEDIAN VAR RANGE NMISS P1...P99 LCLM UCLM` (`LCLM`/`UCLM` are the lower/upper
bounds of a two-sided confidence interval for the mean; omitting `ALPHA=`
keeps the default 95% level, while a finite numeric `ALPHA=` strictly between
0 and 1 sets its significance level—for example, `ALPHA=0.10` produces a 90%
confidence interval and changes no other statistic) — in place of the
N/MEAN/STD/MIN/MAX default — plus `TYPES`/`WAYS` class-combination control), `FREQ` (one-,
two-, and n-way `TABLES` statements, including multiple `TABLES` statements
in one PROC step, with SAS-style frequency, cumulative, row-percent,
column-percent, and total tables; one-, two-, and n-way `TABLES ... / OUT=` and
`OUTPUT OUT=` datasets retain the same complete long-form statistics, and
`MISSING`, `NOPRINT`,
`NOCUM`, `NOROW`, `NOCOL`, `NOPERCENT`, `NOFREQ`, `CUMCOL`,
`EXPECTED`, `CELLCHI2`, `DEVIATION`, `RESIDUAL`, `NLEVELS=`, and
`ORDER=` table options are supported where noted below; `CHISQ` table
option on both one-way
`TABLES` — a Pearson chi-square goodness-of-fit test against equal
proportions across levels — and two-way `TABLES` — a Pearson chi-square
test of independence report. For a one-way table, `TESTP=(p1 p2 ...)`
(or comma-separated proportions) supplies the null expected proportions,
invokes the goodness-of-fit test even without `CHISQ`, and requires a
nonempty numeric list with one finite, nonnegative proportion for every
displayed level; the list must sum to 1 within an absolute tolerance of
`1e-8` and is interpreted in the table's deterministic displayed level
order. Malformed TESTP lists are rejected with a clear compile error, and
`TESTP=` is rejected for two-way tables; a `MEASURES` (or
`RELRISK`/`RISKDIFF`) two-way `TABLES` option reports the odds ratio and
relative risk (risk ratio), each with a 95% confidence interval, for a
strictly 2x2 table — any other table shape prints a warning instead of
computing them; an `AGREE` two-way `TABLES` option reports Cohen's Kappa
(Simple Kappa Coefficient) plus overall percent agreement, for a square
table where both variables share the same set of categories (e.g. two
raters/methods scoring the same items) — any other table shape prints a
warning instead of computing them; the Kappa asymptotic standard error
and confidence interval that real SAS also reports are out of scope), `APPEND`,
`COPY` (`IN=`/`OUT=` libraries, default `WORK`; `SELECT` names members to
copy and `EXCLUDE` names members to skip — mutually exclusive, missing
`SELECT` members warn and are skipped; copies are independent frames),
`PRINTTO` (`PRINT="file"` redirects the listing there until
`PRINTTO PRINT=PRINT` restores it, `LOG="file"` does the same for the LOG
via the compiler's log machinery, `NEW` truncates and `MOD` appends, and
a bare `PROC PRINTTO;` resets both),
`TRANSPOSE` (`BY`/`VAR`, with or without `ID`, `PREFIX=`/`SUFFIX=`/`DELIMITER=`), `IMPORT`/`EXPORT`
(CSV, via `DATAFILE=`/`OUTFILE=`; both the quoted and the unquoted
spelling work — `OUTFILE="a b.csv"` for a path containing spaces, or
`OUTFILE=/tmp/out.csv` as in SAS), `JSON` (`OUT="file.json"` required;
`EXPORT ds1 ds2 ...;` writes one object mapping each dataset name to its
row list, missing values as `null`, `PRETTY` indents), `HTTP`
(`URL=` required, `OUT=` takes the response body, `METHOD=` is
`GET`/`POST`/`PUT`/`DELETE`/`HEAD`/`PATCH`, `IN=` supplies a request-body
file, `CT=` the content type, `TIMEOUT=` seconds; `file:` URLs read
locally and failures raise naming the status/reason), `DATASETS` (`DELETE`, `CHANGE` —
including `libref.table` file/table renames and drops),
`UNIVARIATE` (moments, mode, quantiles, extreme observations, a Tests for
Normality section with Shapiro-Wilk, Kolmogorov-Smirnov, Cramer-von Mises
(`W-Sq`/`Pr > W-Sq` via `scipy.stats.cramervonmises`) and Anderson-Darling
(`A-Sq`/`Pr > A-Sq`, preferring statsmodels' `normal_ad` for the p-value and
falling back to `scipy.stats.anderson`'s critical-value table) statistics/
p-values; a variable with `N < 2` or zero variance reports
`not computed` for those statistics rather than dividing by zero — plus an
optional `OUTPUT OUT=` moments dataset and an optional `HISTOGRAM var
[/ NORMAL];` statement that renders a matplotlib density histogram to a
PNG (`univariate_N.png` by default, one file per statement, matching the
`SGPLOT` convention), where `NORMAL` overlays a Normal density curve fitted
from the same sample mean/`ddof=1` standard deviation. `NORMAL` is the only
supported distribution overlay — real SAS UNIVARIATE's other HISTOGRAM
distributions (WEIBULL, LOGNORMAL, ...) raise a clear compile error rather
than being approximated — and a `HISTOGRAM` with no variable is rejected),
`EXPAND` (numeric time-series
interpolation/expansion — explicit `DATA=`/`OUT=`, required numeric `ID`,
optional `BY` groups, `VAR`/`CONVERT` series, `METHOD=LINEAR|JOIN|SPLINE|STEP|NONE`,
numeric `DELTA=`, and bounded `EXTRAPOLATE`/`LIMIT=`), `VARMAX`
(vector ARMA via statsmodels `VARMAX` — `MODEL y1 y2 ... / P= Q= DIF=`
(defaults `P=1 Q=0 DIF=0`); prints estimates/standard errors and the
information criteria, with `OUTPUT OUT= P=/R=` for in-sample one-step-ahead
fitted values and residuals), `UCM` (unobserved-components structural time
series via statsmodels — `MODEL y;` plus `IRREGULAR`/`LEVEL`/`SLOPE`
stochastic components (all with estimated variances),
`SEASON(length)`, and `FORECAST LEAD=n OUTFOR=ds` for out-of-sample steps
with standard errors and 95% limits), `RANK` (`VAR`/`RANKS`/`BY`,
`DESCENDING`, average-rank ties, `GROUPS=` ntile buckets),
`STANDARD` (`VAR var1 var2 ...;` required; rescales each VAR column to a
target `MEAN=`/`STD=` — a z-score transform by default, `MEAN=0 STD=1` —
`REPLACE` fills missing input values with that column's own original
mean before rescaling, and a zero-variance/constant column comes back
entirely missing instead of dividing by zero; `OUT=` defaults to
overwriting `DATA=` in place, like `RANK`),
`STDIZE` (`VAR var1 var2 ...;` required; `METHOD=` selects the
location/scale — `STD` (default, z-score with the sample standard
deviation), `MEAN`/`MEDIAN` centering, `RANGE` to 0..1, `MAXABS`, or
`SUM`; `LOCATION=`/`SCALE=` override the method's own values;
`REPLACE` fills missing values with the location and `MISSING=value`
with a constant; a zero scale yields missing rather than dividing by
zero; `OUT=` defaults to overwriting `DATA=` in place),
`OPTEX` (a seeded Fedorov-exchange exact D-optimal subset for a numeric
main-effect `MODEL`; `GENERATE N=... OUT=...` is required, interaction and
response syntax is rejected, and the report prints D-efficiency relative to
the random starting subset), `TIMEID` (a sorted numeric/Python date or
datetime `ID` column with an optional `INTERVAL=DAY|WEEK|MONTH|QTR|YEAR`;
omitted intervals are inferred and the report prints calendar alignment and
gap counts), `TRANTAB` (the focused
`TRANSLATE [name] (from) TO (to)`/256-position table subset), and
`GINSIDE` (point-in-polygon classification using `matplotlib.path`, with
`MAP=`/`POLYGON=` polygon data, `ID`, `X`, `Y`, `OUT=`, and inclusion
counts). `PROC TRANTAB` definitions live in the runtime
`TRANSLATION_TABLES` registry for the remainder of the generated program;
a later DATA step consumes one with the documented two-argument extension
`TRANSLATE(source, table_name)` (or a later `PROC SORT SORTSEQ=table_name`),
while the established three-argument DATA step
`TRANSLATE(source, to, from)` behavior is unchanged. The registry is
cleared when a new generated program begins, so definitions do not leak
between independent programs. These four procedures reject grammar outside
their small documented subsets rather than approximating interactions,
unsupported time units, unknown translation statements, or unsupported
geometry options.
`HPBIN` (`VAR var1 var2 ...;` required; discretizes each VAR column into
`NUMBIN=` bins, default `NUMBIN=10` (real SAS HPBIN's own default);
`METHOD=BUCKET` — the default, matching real SAS HPBIN's own default —
computes `NUMBIN=` equal-width bins spanning each variable's own observed
min..max range, via `pandas.cut`; `METHOD=QUANTILE` computes equal-frequency
bins via `pandas.qcut` with `duplicates="drop"`, so a column with enough
tied values can legitimately collapse some quantile edges together and
come back with fewer than `NUMBIN=` distinct bins instead of raising; any
other `METHOD=` value real SAS HPBIN supports (`WINSORIZED`, `PSEUDO-Q`,
...) raises a clear compile error naming the unsupported method; prints a
"The HPBIN Procedure" header followed by a per-variable binning summary
(bin number, lower/upper edge, observation count); the transformed
dataset gets one 1-based bin-index column per VAR variable, named
`<var>_bin` — this compiler's own output-naming convention, since real
SAS HPBIN writes its bin-coded variables to a separate scored dataset,
typically reusing the original variable's own name rather than
suffixing it; a missing VAR value gets a missing (`pd.NA`) bin index, not
silently dropped or assigned to a bin; `OUT=` defaults to overwriting
`DATA=` in place, like `RANK`/`STANDARD`; real SAS HPBIN's `WINSORIZED`/
pseudo-quantile binning methods and its supervised WOE (Weight of
Evidence) / IV (Information Value) binning against a target variable are
out of scope),
`TABULATE` (`CLASS`/`VAR`/`TABLE row, col*var*stat` two-way pivots via `FORMAT` (see below), `GLM`, `FASTCLUS`
(see below), `REPORT` (`COLUMN`/`DEFINE ... / GROUP|ANALYSIS stat|DISPLAY|COMPUTED`
— grouped-and-summarized when a `GROUP` and an `ANALYSIS` variable are
both defined, else a plain listing of the `COLUMN` variables — plus
`COMPUTE`/`ENDCOMP` row blocks and
`BREAK`/`RBREAK ... / SUMMARIZE` subtotal/total rows),
`TABULATE` (`CLASS`/`VAR`/`TABLE row, col*var*stat` two-way pivots via
`SUM`/`MEAN`/`N`/`MIN`/`MAX`/`STD`/`VAR`/`MEDIAN`/`PCTSUM`/`PCTN`/
`NMISS`/`CV`/`STDERR`/`CLM` in either `var*stat` or `stat*var` order,
multi-stat `var*(sum mean min max std var median pctsum)` cells, with an
optional `OUT=` stacked with a `_stat_` column; `PCTSUM` is
percentage-of-grand-total only — each cell's sum divided by the overall
sum of the analysis variable, times 100 — the `PCTSUM<ROW>`/
`PCTSUM<COL>` row/column-scoped forms from real SAS TABULATE are not
implemented, nor are `RANGE`/percentile statistics; the `ALL` keyword on
a TABLE axis adds a grand-total row or column), `SGPLOT` (`SCATTER`,
`SERIES`, `VBAR`/`HBAR` with or without `RESPONSE=`, `HISTOGRAM`,
`DENSITY`, `VBOX`/`HBOX` (with optional `CATEGORY=` for one box per
group), `REFLINE` — multiple
plot statements overlay onto one figure; saved to a PNG via
`OUT="path.png"`, or a default `sgplot_N.png` if omitted, since there's
no interactive display here), `SGPANEL` (the same `SCATTER`/`SERIES`/
`VBAR`/`HBAR`/`HISTOGRAM`/`DENSITY`/`VBOX`/`HBOX`/`REFLINE` statements,
one faceted cell per `PANELBY` level combination — one or two variables —
with shared axes; `PANELBY a / ROWS= COLUMNS=` controls the grid and more
than 36 cells is rejected; same `OUT=` PNG convention as `SGPLOT`),
`SGSCATTER` (`MATRIX x y z;` for an all-pairs scatter matrix with
histograms on the diagonal, `PLOT y*x ...;` for explicit pairs, and
`COMPARE y=(x1 x2 ...);` for side-by-side comparisons — sections stack
vertically in one `OUT=` PNG), `PLOT` (character line-printer scatter
plots on the listing: `PLOT y*x='c' ...;` with a one-character symbol,
data ranges on the axes, pairwise-missing rows dropped), `GPLOT`
(legacy `PLOT y*x ...;` overlays rendered to an `OUT=` PNG, with
`SYMBOLn I=JOIN|NONE V=` markers aligned to pairs by position),
`GCHART` (legacy `VBAR`/`HBAR`/`PIE var [/ SUMVAR= TYPE=]` charts to an
`OUT=` PNG; `TYPE=` is `FREQ`/`SUM`/`MEAN`/`PERCENT`), `SHEWHART` (statistical process control
charts -- `XRCHART measurementvar*subgroupvar;` only: rows are grouped by
`subgroupvar` in first-appearance order into rational subgroups, each
subgroup's mean and range are plotted as paired X-bar/R charts with
classic Shewhart 3-sigma control limits computed from the data itself
(`UCL/LCL = Xbar-bar +/- A2*Rbar` and `D4*Rbar`/`D3*Rbar`, using the
standard textbook A2/D3/D4 constants table for subgroup sizes 2-10);
points beyond the control limits are marked in red on the chart and
listed in the printed report -- real SAS SHEWHART's many additional
Western Electric/Nelson zone-test rules (runs, trends, etc.) are not
checked, only this basic beyond-the-limits rule. All subgroups must be
the same size -- real SAS SHEWHART's more general varying-limits
calculation for unequal subgroup sizes is out of scope, and unequal
sizes raise a clear runtime error instead. `SCHART`/`PCHART`/`UCHART`/
`CCHART`/`IRCHART` (real SAS SHEWHART's other chart-type statements) are
not implemented and raise a clear compile error naming the unsupported
statement. Saved to a PNG via `OUT="path.png"`, or a default
`shewhart_N.png` if omitted, the same convention as `SGPLOT`),
`CUSUM` (`VAR var;` required, a single
numeric measurement column of individual — not subgrouped — observations;
computes the classic two-sided tabular CUSUM — `K=` reference value in
sigma units (default `0.5`) and `H=` decision interval (default `5`),
both real SAS CUSUM's own option names — iterating
`C+ = max(0, C+ + (x - Mu0)/Sigma0 - K)` and
`C- = max(0, C- - (x - Mu0)/Sigma0 - K)` from 0, flagging a point
out-of-control when `C+` or `C-` exceeds `H`; the target `MU0=`/`SIGMA0=`
default to the data's own sample mean/std (ddof=1) when not given — a
documented default of this compiler, since real SAS CUSUM more often
expects/encourages a known historical target; prints a short report
(N, target mean/sigma, K=/H=, and which observation indices are
out-of-control) and renders a `C+`/`C-` chart with `+-H` decision-interval
reference lines and out-of-control points marked, saved via `OUT="path.png"`
or a default `cusum_N.png`; scope cuts: only the classic two-sided
tabular chart is implemented — real SAS CUSUM's V-mask display,
standardized/non-standardized chart variants, subgrouped-data support,
and the FIR (fast initial response) head-start option are not), `COMPARE` (`BASE=`/`COMPARE=`, `ID`/`VAR`
statements — rows aligned by `ID` value or, without one, by position;
prints a per-variable mismatch summary and a capped differences table,
plus a `NOTE: No unequal values were found` message when the datasets
truly match; an optional `OUT=` gets the differences as a long-form
`_id_`/`_var_`/`_base_`/`_compare_` dataset; `BY` re-runs the whole
comparison, with its own printed report, per BY-group; `CRITERION=`
gives numeric comparisons a fuzzy-equality tolerance), `FCMP` (user-defined
functions — `FUNCTION name(args) [$]; ... RETURN(expr); ENDSUB;` —
callable from any later DATA step by name, using the same statement
grammar as the DATA step itself), and `SQL` — SQL statements are executed
almost verbatim against duckdb with all current datasets registered as
views, so most standard SQL (joins, GROUP BY/HAVING, window functions,
CTEs) works without any special-casing here. A `WHERE` statement and the
`OBS=`/`FIRSTOBS=` dataset options are honored by every PROC that reads
a `DATA=` dataset.

**Statistics / ML:** `CORR` (Pearson r and p-value matrix, `WITH`
rectangular form, plus an
optional `OUT=`/`OUTP=` correlation-matrix dataset), `REG` (OLS via
statsmodels — full summary with R², F-stat, coefficient table,
`OUTPUT OUT= P=/R=` for predicted values / residuals, and a
`MODEL ... / VIF;` option that prints a per-predictor Variance
Inflation Factor multicollinearity table, and a
`MODEL ... / SELECTION=BACKWARD|FORWARD;` option for greedy predictor
selection — `BACKWARD` starts with all predictors and repeatedly drops
the one with the highest p-value while it exceeds `SLSTAY=` (default
0.05); `FORWARD` starts with none and repeatedly adds whichever
candidate gives the lowest entry p-value while it is below `SLENTRY=`
(default 0.05); each elimination/addition step is logged, then the
final selected model is reported through the same summary/VIF/
`OUTPUT OUT=` machinery as the no-`SELECTION=` path; `SELECTION=STEPWISE`
(SAS's combined backward+forward algorithm) is a deliberate scope cut
and raises a compile error rather than being approximated), `SYSLIN`
(equation-by-equation two-stage least squares via `ENDOGENOUS` (required),
`INSTRUMENTS`, and one or more `MODEL lhs = rhs ...;` statements —
`METHOD=2SLS` only, equations without endogenous regressors collapse to
OLS; reports coefficients/standard errors/t/p, R-square, and the minimum
first-stage F, with `OUTPUT OUT= P=/R=`; underidentified equations raise
naming the equation), `SCORE` (a focused linear-scoring subset: `DATA=`, `SCORE=`, and `OUT=` are required, with a required numeric `VAR` list (each name must have a same-named numeric coefficient column in `SCORE=`) and optional `ID` list. `SCORE=` must use the standard `_TYPE_` plus `_NAME_`/`_MODEL_` metadata shape. With no `TYPE=`, only `_TYPE_=SCORE` and `_TYPE_=USCORE` rows become output scores; `MEAN`/`STD` rows center/scale the input, `USTD` scales `USCORE` rows, and `NOSTD` disables that preprocessing. `TYPE=PARMS` applies raw-scale regression coefficients and adds an `INTERCEPT` column when present (zero-intercept convention when it is absent). Missing input values produce missing scores unless their coefficient is zero/missing; missing coefficients are treated as zero, nonnumeric scoring values are errors, and input rows/order are retained. With no `ID`, all input variables are copied; with `ID`, only the listed IDs plus scores are emitted. `BY`, `PREDICT`/`RESIDUAL`, unsupported statistics/statements/options, and other SAS SCORE features raise clear compile errors rather than being approximated; see `examples/proc_score.sas`), `GAM` (a Gaussian/identity
additive regression-spline baseline: every plain numeric `MODEL y = x1 x2 ...;`
predictor is expanded into its own deterministic quantile-knot B-spline basis,
with default `DF=4` and cubic `DEGREE=3`; the native-style
`SPLINE(x, DF=n)` spelling and global/effect `DF=`/`DEGREE=` options are also
accepted. Fits the resulting additive design with statsmodels OLS and prints
basis/knot information, coefficient estimates/standard errors/p-values, and
fit statistics. `OUTPUT OUT= P=/PREDICTED=`, `RESIDUAL=`, and `R=` are supported
in the same complete-case/input-row-order style as `REG` (an `OUTPUT OUT=`
with no statistic writes the deterministic default fitted column `P_y`); rows
with missing or non-numeric model values are excluded. This is deliberately an unpenalized
fixed-basis baseline, not SAS's penalized backfitting/GCV GAM smoother.
Distribution/link syntax, categorical `CLASS` effects, interactions,
`LOESS`/`SPLINE2` effects, weights, `SCORE`, and smoothing-parameter selection
raise clear compile errors), `GLMSELECT`
(regularized linear model selection via scikit-learn's `LassoCV`/
`ElasticNetCV` — a natural sibling of `REG`'s own `SELECTION=` machinery,
but swapping REG's greedy p-value-threshold stepwise search for
regularization-based selection: an L1 penalty shrinks weak predictors'
coefficients to exactly zero, with the penalty strength (`alpha`) chosen
by cross-validation instead of a `SLSTAY=`/`SLENTRY=` threshold. Same
plain-numeric `MODEL y = x1 x2 ...;` baseline as `REG` (no `CLASS`).
Predictors are standardized with the sample (`ddof=1`) std — the same
convention `PRINCOMP`/`FACTOR`/`PLS`/`CANCORR` use — before fitting,
since LASSO/Elastic Net shrinkage is scale-sensitive; `y` is left on its
original scale. `MODEL ... / SELECTION=LASSO;` (the default, matching
real SAS GLMSELECT's own default) fits `LassoCV`;
`MODEL ... / SELECTION=ELASTICNET;` fits `ElasticNetCV` with a fixed
`l1_ratio=0.5` rather than sweeping scikit-learn's default `l1_ratio`
grid — a documented simplification. Both leave cross-validation at the
estimator's own default of 5-fold (`sklearn.model_selection.KFold(n_splits=5)`),
which is not exposed as a tunable option, unlike real SAS GLMSELECT's
`CVMETHOD=`/`CVDETAILS=`. Prints "The GLMSELECT Procedure", the
selection method and chosen `alpha` (plus `l1_ratio` for `ELASTICNET`),
a parameter table (one row per predictor with its standardized-space
coefficient and a Selected/Eliminated status — Eliminated meaning the
coefficient was shrunk to exactly `0.0`), and a training-data R-Square
(`sklearn.metrics.r2_score`), in the spirit of how `PLS` reports its own
R-Square. Same `OUTPUT OUT= P=/R=` support as `REG`. Scope cuts: only
`SELECTION=LASSO`/`ELASTICNET` are implemented — real SAS GLMSELECT also
supports `FORWARD`/`BACKWARD`/`STEPWISE`/`LAR`/`RIDGE`/etc., and any
other `SELECTION=` value raises a compile error rather than being
approximated, mirroring `REG`'s own `SELECTION=STEPWISE` scope cut; no
`CLASS` statement; no significance testing (no p-values on the surviving
coefficients, unlike `REG` — not how a regularized/CV-based selection
procedure like this naturally reports results)), `LOGISTIC`
(binary logistic regression via statsmodels — summary, odds ratios, an
"Association of Predicted Probabilities and Observed Responses" section
with the `c` statistic (concordance / ROC AUC, via scikit-learn) and
Somers' D, `OUTPUT OUT= P=` for predicted probabilities, and a
`CLASS var1 var2;` statement that dummy-encodes categorical predictors
— drop-first indicator columns — before fitting; scope cut:
the Percent Concordant/Discordant/Tied, Gamma, and Tau-a figures real
PROC LOGISTIC also prints there are not computed), `PROBIT` (binary
probit regression via statsmodels `discrete.discrete_model.Probit` for a
binary response with the normal/probit link. Plain numeric
`MODEL y = x1 x2 ...;` behavior is unchanged. A bare
`CLASS var1 var2;` statement declares character or numeric categorical
predictors: every declared variable must also appear as a bare additive
MODEL predictor, and the shared `GLM`/`LOGISTIC` class-design helper
creates deterministic drop-first indicators (the lexicographically first
observed level is omitted) before fitting. Prints "The PROBIT Procedure",
the statsmodels summary (coefficient/std err/z/p-value table, like
`REG`/`LOGISTIC`/`COUNTREG`), and the log-likelihood. `OUTPUT OUT= P=`
(matching real SAS PROBIT's own OUTPUT keyword, and PROC LOGISTIC's)
retains fitted probabilities Phi(X @ beta). Scope cuts: only bare
additive CLASS predictors are supported—CLASS options such as `ORDER=`
or `REF=`, effect/reference-level notation, and interactions are rejected
with clear compile errors. Only the default normal/probit link is
supported; real SAS PROBIT's `LINK=` option (`LOGISTIC`, `CLOGLOG` and
its variants) and other unsupported MODEL options are rejected rather
than silently fitting the default normal/probit model), `TOBIT`
(normal-latent censored regression via a
SciPy maximum-likelihood fit; the supported forms are summarized below).
`PROC TOBIT DATA=...;` requires a numeric response and at least
one plain numeric predictor. With no censoring declaration,
`MODEL y = x1 x2 ...;` is ordinary maximum-likelihood normal regression and
negative responses remain ordinary observations. Fixed finite bounds can be
written as `MODEL y = x1 x2 ... / LOWER=bound;`, `UPPER=bound`, or both
(the same values are accepted as PROC-level `LOWER=`/`UPPER=` options);
responses at or beyond a limit are treated as one-sided censored using the
configured limit as the likelihood bound, while responses strictly inside
are uncensored. `D=NORMAL`, `CONVERGE=`, and `MAXITER=` are the only
model/optimizer controls retained.

The response can also carry an explicit status variable:
`MODEL y*status(value) = x1 x2 ... / SIDE=RIGHT|LEFT;` (the default side is
`RIGHT`). Values equal to `value` are right- or left-censored according to
`SIDE=`; the status value is compared numerically for equality, must contain
both censored and uncensored rows, and missing status rows are dropped. The
compact legacy statement forms are also retained:
`CENSOR;`/`CENSORED;` (equivalent to a left bound of zero),
`CENSOR(0);` (a compact lower bound),
`CENSOR(lower=... upper=...);` or `CENSORED(lb=... ub=...);`, and
`CENSOR status(value) SIDE=...;` (or the equivalent
`CENSOR(censor=status value=value side=...);`; `CENSORED` is accepted as a
synonym). A bare status name defaults to censoring value 1. The old
`OUTCOME response; VAR x1 x2 ...;` spelling supplies the response and
predictor list and may be combined with these censoring statements.

`MODEL (lower_endpoint, response) = x1 x2 ... / D=NORMAL;` is the
interval/endpoint form. A missing lower endpoint is retained as a
left-censored row at the observed response; `lower_endpoint = response` is
an exact observation; and a lower endpoint below the response is an
interval-censored row with likelihood `Phi((y-mu)/sigma) -
Phi((lower-mu)/sigma)`. A lower endpoint above the response is rejected.
`ENDOGENOUS response ~ CENSORED(lb=... [ub=...]);` is also supported as a
fixed-bound declaration: its response is extracted and must agree with a
`MODEL`/`OUTCOME` response when one is present; with `VAR` alone it supplies
the response. Bare `CENSORED` in that statement defaults to lower bound
zero. Status variables, `SIDE=`, and `ENDOGENOUS` are not silently mixed with
fixed bounds, and conflicting/ambiguous declarations raise compile errors.

`OUTPUT OUT=ds` writes the complete rows in input order. `P=` (also
`PRED=`, `XBETA=`, and `ETA=`) is the unadjusted latent linear predictor
`X*beta`, matching the other regression PROCs in this compiler.
`PREDICTED=` is the censoring-adjusted median/display prediction and is
clipped to an active lower/upper support, so the two values intentionally
differ when a bound is active. `MEAN=`/`EXPECTED=` is the
probability-weighted expected observed response under the fitted censoring
mechanism, `PROB=`/`PROBABILITY=` is the corresponding observation or
interval probability, and `CENSORED=`/`CENSOR=` uses 0 (exact), 1 (right),
2 (left), and 3 (interval). `LOWER=`/`UPPER=` report effective censoring
endpoints, `SCALE=`/`SIGMA=` report the latent scale, and `RESIDUAL=`/`R=`
is observed `y - P`. Rows missing the response, a predictor, or (for status
forms) the status are dropped row-wise without reordering; a missing lower
endpoint is not dropped. Numeric model variables are checked before coercion,
and invalid bounds, endpoint ordering, non-finite values, rank deficiency,
and degenerate/all-censored samples produce clear runtime or compile errors.
Scope cuts are no `CLASS`/`STRATA`/`WEIGHT`, no alternative distributions or
`LINK=`, no interactions/transformations, no intercept-only or `NOINT` model,
and no variable-valued `LOWER=`/`UPPER=` options (the separate endpoint
variable form is supported); unsupported statements/options are rejected
rather than ignored), `LIFEREG` (a focused right-censored Weibull
accelerated-failure-time (AFT) regression: the supported model is
`log(T) = X beta + sigma * epsilon`, fit by a deterministic SciPy
maximum-likelihood optimizer with analytic likelihood scores, centered/scaled
predictors, and a numerical observed-information covariance). `DATA=` is
optional when a prior WORK dataset exists; `MODEL response = plain_numeric_predictors;`
is required exactly once, and an empty right-hand side fits an intercept-only
model. The SAS right-censoring spelling `MODEL response*censor(value) = ...;`
is supported, with one finite numeric marker; without it every complete row is
an exact event. `D=`, `DIST=`, and `DISTRIBUTION=` are aliases and accept only
`WEIBULL` (or are omitted). `WHERE=`, `OBS=`, and `FIRSTOBS=` are supported on
the statement and in `DATA=...(...)`, including the default-dataset
`DATA=(WHERE=...)` form. The report includes SAS-like model information,
observation/event/censored counts, log likelihood/AIC/AICC/BIC, parameter
estimates with standard errors, 95% confidence limits, chi-square/Pr > ChiSq,
`Scale=sigma`, `Weibull Shape=1/sigma`, and `exp(beta)` acceleration estimates
explicitly labeled as median-life factors. `OUTPUT OUT=...` requires `OUT=` and
supports `P=/PREDICTED=` (fitted median lifetime
`exp(XBETA)*log(2)**sigma`), `CDF=`, `XBETA=/ETA=`, `CENSORED=`, and
`STD=/STD_ERR=`; output retains complete-case rows in input order and all
original columns. Without `OUTPUT`, LIFEREG is print-only. This is deliberately
not the full SAS survival grammar: categorical effects, weights/strata/BY,
alternative distributions, model controls such as `NOINT`/`NOSCALE`, and the
other PROC/MODEL statements and options are rejected with explicit compile
errors), `CATMOD` (a focused multinomial-logit model for a numeric or character
response. `MODEL response = x1 x2 ...;` uses plain numeric main-effect
predictors and is fit with `statsmodels.discrete.discrete_model.MNLogit`.
A bare `CLASS predictor;` treatment-codes that predictor using the first sorted
observed level as reference; the documented
`CLASS predictor / REF=level;` form (or a positional `REF=(level1 level2)`
list for multiple CLASS variables) selects and validates explicit references.
Missing response, predictor, and CLASS values are dropped jointly *before*
categorical string conversion, so missing values never become a literal `nan`
level; non-finite numeric values, fewer than two response levels, insufficient
observations, rank-deficient designs, invalid references, and failed fits are
reported as errors. The report includes the response profile/reference,
complete-case counts, coding details, convergence, likelihood/AIC/BIC, and
parameter estimates. `OUTPUT OUT=ds P=base`, `PREDICTED=base`, or
`PROB=base` writes only complete-case rows in original order, followed by
`<base>_<response-level>` probability columns in response-level order (all
original columns are retained); `OUTPUT OUT=ds` with no statistic copies the
complete-case rows without adding columns; with no `OUTPUT` statement CATMOD is print-only.
`WEIGHT`, `DIRECT`, `RESPONSE`, `POPULATION`, repeated-measures/contrast/
estimate statements, unsupported MODEL syntax/options/statements, unsupported
CLASS coding, and unsupported PROC/OUTPUT options are rejected explicitly.
See `examples/proc_catmod.sas`), `GEE`
(repeated-measures generalized estimating equations via statsmodels `GEE` —
the focused core requires both a plain numeric `MODEL response = x1 x2 ...;`
and an explicit cluster identity in standard SAS form:
`CLASS subject; REPEATED SUBJECT=subject / TYPE=...;`. The response is either
numeric Normal/Identity or numeric 0/1 Binomial with `LINK=LOGIT`, `PROBIT`, or
`CLOGLOG`; intercept-only models are supported. `TYPE=`/`CORR=` working
correlation choices are `IND` (the SAS default), `EXCH` (compound symmetry), and
`AR`/`AR(1)`. Inference uses the empirical sandwich covariance estimator, and
the report includes parameter estimates, standard errors, one-degree-of-freedom
Wald chi-square statistics/p-values, the estimated working-correlation parameter
when applicable, the Pearson scale estimate, and observation/cluster counts.
Reliable empirical inference requires more complete subject clusters than
regression parameters (including the intercept); rank-deficient fits and
estimated working-correlation parameters outside `[-1,1]` are rejected rather
than reported as valid covariance structures. Rows missing the response, a
predictor, or the subject identity are deleted jointly; remaining input order
is preserved, and for AR(1) that retained order
within each subject is the measurement order. Nonnumeric model values and
non-finite numeric values are rejected rather than coerced to missing.
`OUTPUT OUT=ds P=fit RESIDUAL=resid` (also `PREDICTED=` and `R=`) is a documented
compiler extension following the other regression PROCs: it writes the
complete-case rows in input order, fitted values on the response scale (Binomial
probabilities for a binary model), and `y - fitted` residuals. See
`examples/proc_gee.sas`. Scope cuts: no categorical/character model effects,
interactions, character or event/trial responses, Poisson/Gamma/etc.,
`NOINT`/`OFFSET`/`SCALE`/confidence controls, `WITHIN=`, MDEP/unstructured/fixed
working correlations, model-based standard errors, `BY`/`FREQ`/`WEIGHT`, SAS's
weighted GEE for monotone dropout, or PROC/graphics options; each unsupported
form raises a clear compile error rather than being ignored), `GLIMMIX`
(a focused generalized-linear mixed model: `DATA=`, one `CLASS` subject,
a plain numeric `MODEL response = x1 x2 ...`, and exactly one
`RANDOM INTERCEPT / SUBJECT=subject` statement. `DIST=BINARY` uses
statsmodels `BinomialBayesMixedGLM` with `LINK=LOGIT`; `DIST=POISSON` uses
`PoissonBayesMixedGLM` with `LINK=LOG`. Complete rows are scored with
`OUTPUT OUT=ds P=fit` (also `PREDICTED=`), retaining input order. Normal
responses are intentionally rejected (use PROC MIXED), as are categorical
effects beyond the subject, random slopes, and R-side covariance structures;
see `examples/proc_glimmix.sas`), `PANEL` (and its `TSCSREG` alias: requires
`DATA=`, `ID entity time;`, and a plain numeric `MODEL`; the default is
pooled OLS, `FIXONE` performs the pandas/numpy entity within transformation,
and `RANONE` uses statsmodels `MixedLM`. Supplying `FIXONE RANONE` (or
`HAUSMAN`) fits both and reports a Hausman statistic. `OUTPUT OUT=ds P=fit`
writes complete-case fitted values. Time effects, dynamic panels, Parks
autocorrelation, and GMM options are rejected explicitly; see
`examples/proc_panel.sas`), and
`SURVEYLOGISTIC`
(survey-weighted binary logistic regression -- same `MODEL y = x1 x2
...;` parsing as `LOGISTIC`/`REG` (plain numeric predictors, no
`CLASS` support) plus an optional `WEIGHT wtvar;` statement; fit via
`statsmodels`' `GLM(..., family=sm.families.Binomial(), var_weights=...)`
rather than `sm.Logit`, so the `WEIGHT` column scales each row's
contribution to the variance (the right interpretation for a survey
sampling weight) instead of being treated as a replicated-observation
count (`freq_weights`, a different and wrong convention here); when
`WEIGHT` is omitted every row gets weight 1, equivalent to plain
unweighted logistic regression (matching the `SURVEYMEANS`/
`SURVEYFREQ`/`SURVEYSELECT`-style "weight omitted means weight 1"
convention elsewhere in this compiler). Prints a "The SURVEYLOGISTIC
Procedure" header, the fitted model's summary table, an "Odds Ratio
Estimates" section, and a Log Likelihood/Deviance line; supports
`OUTPUT OUT= P=` for predicted probabilities via the same machinery
`REG`/`LOGISTIC`/`GLM` use. Scope cut, documented explicitly because
it's a real statistical simplification: real PROC SURVEYLOGISTIC's
whole point is a complex survey design -- `STRATA`/`CLUSTER`
statements and Taylor-series linearization standard errors that
account for stratification/clustering -- none of which is implemented;
`STRATA`/`CLUSTER` raise a clear compile error rather than being
silently ignored, and the standard errors/p-values reported are the
weighted-GLM model's own model-based standard errors, not a
design-based variance estimate), `GLM` (OLS via
statsmodels like `REG`, plus a `CLASS var1 var2;` statement that
dummy-encodes categorical predictors — drop-first indicator columns —
before fitting; same `OUTPUT OUT= P=/R=` support), `RSREG` (response
surface regression — like `REG`, `MODEL y = x1 x2 ...;` is required with
a plain numeric predictor list (no `CLASS`), but the runtime
automatically expands the predictors into a full quadratic design
(every `xi` linear term, every `xi*xi` squared term, and every `xi*xj`
pairwise interaction, `i<j` — real SAS RSREG's own behavior, without
writing those terms out by hand) before fitting OLS via statsmodels;
prints a "The RSREG Procedure" header, a coefficient table (estimate,
std error, p-value per term) and R-Square, then RSREG's classic
canonical analysis: the symmetric matrix of quadratic-term coefficients
(diagonal = each `xi*xi` coefficient, off-diagonal = half the `xi*xj`
coefficient) and linear-term vector are used to solve for the fitted
surface's stationary point (`numpy.linalg.solve`, not an explicit
matrix inverse), which is then classified as "Minimum", "Maximum", or
"Saddle Point" from the sign of that matrix's eigenvalues
(`numpy.linalg.eigh`); same `OUTPUT OUT= P=/R=` support as `REG`/`GLM`.
Scope cuts: no `CLASS` statement; no ridge-analysis / eigenvector-
direction reporting beyond the simple Minimum/Maximum/Saddle Point
classification — real SAS RSREG's ridge analysis additionally
distinguishes a "ridge system" when an eigenvalue is near zero, which
is not implemented here (a singular/near-singular quadratic-term matrix
raises a clear error instead of a meaningless stationary point); no
`LACKFIT`/pure-error lack-of-fit test), and `FASTCLUS`
(k-means clustering via scikit-learn — `VAR var1 var2 ...;` for the
input columns, `MAXCLUSTERS=n` for k (default 2), and `OUTPUT OUT=`
for the input rows plus a 1-based `cluster` column, alongside a
printed cluster-frequency/cluster-means summary), `FMM` (finite mixture
models — `VAR var1 var2 ...;` for the input columns (at least one
required) and `K=n` for the number of mixture components (default 2,
this compiler's own choice, since real SAS FMM has no single universal
default); fits a Gaussian mixture via scikit-learn's
`mixture.GaussianMixture` on the standardized (sample, `ddof=1`, std)
`VAR` columns with a fixed `random_state` for determinism, printing a
per-component mixing-weight/mean summary (means un-standardized back to
original units) and the converged log-likelihood; `OUTPUT OUT=`/`OUT=`
(same dual-form handling as `FASTCLUS`/`PRINCOMP`) gets the input rows
plus a 1-based hard `Cluster` column (the most likely component, the
same discrete-assignment convention `FASTCLUS` uses) and per-component
posterior probability columns `Prob1..ProbK` — soft-clustering
information this compiler adds of its own accord, not a literal SAS FMM
`OUTPUT` convention. Scope cut, and a large one: real SAS FMM is a
general finite-mixture-of-*regression*-models procedure — a
`MODEL response = predictors / K=n DIST=...;` statement fitting a
mixture of regression models, each with its own coefficients and choice
of response distribution family — none of which is implemented here;
this PROC only fits a Gaussian mixture *density* model directly on
`VAR` columns, closer in spirit to `FASTCLUS` with soft assignments
than to real PROC FMM. Also scope-cut: no automatic component-count
selection via information criteria (real SAS FMM can compare models by
AIC/BIC), and component covariance structure uses scikit-learn's own
default (`covariance_type='full'`), not exposed as a tunable option),
`CLUSTER`
(agglomerative/hierarchical clustering via scipy —
`VAR var1 var2 ...;` for the input columns, `METHOD=` for the linkage
method — `AVERAGE` (default), `WARD`/`WARDS`, `SINGLE`, `COMPLETE`, or
`CENTROID`, mapped onto `scipy.cluster.hierarchy.linkage`'s `method=`
— and an optional `ID idvar;` to label observations by that
variable's values instead of row numbers; prints the classic Cluster
History table, one row per merge step counting down from N-1 to 1
clusters, showing which two clusters/observations joined and at what
distance. Scope cut: no `OUTTREE=` dataset — SAS's OUTTREE is a
fairly involved specialized tree-structure dataset, and real PROC
CLUSTER users mostly care about the printed Cluster History and/or a
dendrogram, neither of which needs it; no `OUT=` dataset either, this
PROC is print-only like `TTEST`/`ANOVA`/`NPAR1WAY`), `VARCLUS`
(variable clustering — unlike `CLUSTER`/`FASTCLUS`, which cluster
*observations* (rows), `VARCLUS` clusters *variables* (columns) based
on how correlated they are with each other. `VAR var1 var2 ...;` names
the numeric variables to cluster (required, at least 2 — clustering
needs at least a pair of variables to compute a correlation between).
The pairwise Pearson correlation matrix between the `VAR` variables is
computed, converted to a distance (`1 - abs(correlation)`), and
`scipy.cluster.hierarchy.linkage` (average linkage) plus `fcluster` cut
that variable-by-variable distance matrix into clusters — the same
scipy machinery `CLUSTER` already uses for rows, just transposed to
operate on columns instead. `MAXCLUSTERS=n` (PROC-statement option,
same name as `FASTCLUS`'s own) sets the number of clusters, defaulting
to 2 when omitted (matching `FASTCLUS`'s own `MAXCLUSTERS=` default).
Prints "The VARCLUS Procedure" and a Cluster Summary table listing each
`VAR` variable and its assigned 1-based cluster number; an optional
`OUTPUT OUT=`/`OUT=` (same dual-form handling as `FASTCLUS`) gets a
small dataset with one row per `VAR` variable holding its name and
assigned cluster number. Scope cut (a documented simplification): real
SAS `VARCLUS` defaults to an iterative, principal-component-based
*divisive* algorithm that automatically picks the number of clusters
via an eigenvalue-greater-than-1 stopping rule when `MAXCLUSTERS=` is
omitted — that automatic stopping rule is out of scope here; this is a
fixed-`k` agglomerative approximation using correlation distance, not
real SAS `VARCLUS`'s own divisive/eigenvalue algorithm), `MODECLUS`
(nonparametric density-based clustering — `VAR var1 var2 ...;` for the
input columns (one or more; unlike `CLUSTER`, a single variable is
still meaningful here since it's density-based, not a pairwise-distance
method), optional `R=` and `MIN_SAMPLES=` PROC-statement options, and
`OUTPUT OUT=`/`OUT=` (same dual-form handling as `FASTCLUS`) for the
input rows plus a `Cluster` column, alongside a printed cluster-
frequency summary. Scope cut — the core simplification for this PROC:
real SAS MODECLUS estimates clusters from a nonparametric kernel
density estimate of the data and seeks clusters around local density
modes, a fairly involved algorithm with its own tuning parameters
(`R=`, `METHOD=`, `K=`, ...); rather than reimplementing that, this
compiler substitutes scikit-learn's well-established `DBSCAN`
algorithm — same practical effect (density-based clustering that finds
arbitrarily-shaped clusters and flags low-density points as noise/
unclustered, unlike `FASTCLUS`'s k-means or `CLUSTER`'s hierarchical
linkage, which force every point into some cluster), different
underlying algorithm, so exact cluster assignments/counts will not
match real SAS MODECLUS bit-for-bit on the same data. `R=` (mapped
onto `DBSCAN`'s `eps=` neighborhood radius, default `0.5` on
standardized data — this compiler's own arbitrary default, not an
attempt to reproduce SAS's own default radius calculation) and
`MIN_SAMPLES=` (mapped onto `DBSCAN`'s `min_samples=`, default `5`,
scikit-learn's own default — an option name of this compiler's own
choosing, since real SAS MODECLUS has no option with exactly this
name/meaning) are this compiler's own tuning-option names, not literal
reproductions of SAS MODECLUS's own `R=`/`METHOD=`/`K=` options or
their exact statistical meaning. `VAR` columns are standardized (zero
mean, sample `ddof=1` unit variance, the same convention `PRINCOMP`/
`FACTOR`/`PLS`/`CANCORR`/`GLMSELECT` use) before fitting, since a
fixed-radius distance method is scale-sensitive. `DBSCAN`'s own noise
label (`-1`) is remapped to `0`, matching real SAS MODECLUS's
"Cluster 0" convention for unclustered points; real clusters are
numbered `1, 2, 3, ...` (1-based, like `FASTCLUS`'s `cluster` column).
No significance testing of cluster validity — real MODECLUS has some —
is performed here), `DISTANCE`
(pairwise row-to-row distance/dissimilarity matrix via
`scipy.spatial.distance.pdist`/`squareform` — `VAR var1 var2 ...;` names
2+ numeric columns (required) to compute distances between; `METHOD=`
selects the metric: `EUCLID` (default, matching real SAS DISTANCE's own
default), `CITYBLOCK` (Manhattan/L1 distance, real SAS DISTANCE's own
option name for it), or `CORR` (1 - Pearson correlation between each
pair of rows, treated as vectors across the `VAR` columns — exactly
scipy's `correlation` pdist metric); an optional `STD=STD` standardizes
each `VAR` column to zero mean / unit sample (ddof=1) variance before
computing distances — the same standardization convention
`PRINCOMP`/`FACTOR`/`PLS`/`CANCORR` already use in this compiler —
omitted, no standardization is applied, matching real SAS DISTANCE's
own default; an optional `ID idvar;` (same convention as `CLUSTER`'s
own `ID` statement) labels rows by that variable's values instead of
plain 1-based observation numbers in the printed matrix. Prints "The
DISTANCE Procedure" and the full NxN matrix, and an optional `OUT=`
gets it as a dataset, one row per observation, with columns
`Distance1..DistanceN` — this compiler's own `OUT=` column-naming
choice, not necessarily identical to real SAS DISTANCE's own
`_NAME_`/column-per-observation convention. Scope cuts: only
`METHOD=EUCLID`/`CITYBLOCK`/`CORR` are implemented — real SAS
DISTANCE's much richer set of similarity/dissimilarity measures for
nominal/ordinal/mixed data (`GOWER`, `DGOWER`, `L(p)`, `SIZE`, `SHAPE`,
`HAMMING`, `DICE`, `JACCARD`, ...) is out of scope, and any other
`METHOD=` raises a clear compile error naming it; only `STD=STD`
standardization is implemented (or none, when `STD=` is omitted) —
`RANGE`/`MAXABS`/`MEAN`/other standardization methods are out of scope
and any other `STD=` value raises a clear compile error naming it; no
configurable missing-value treatment beyond simple row-wise deletion of
incomplete `VAR` rows), and `TTEST` (via
scipy — one-sample against `H0=` (default 0, `VAR var1 var2 ...;`
alone), two-sample independent groups (`CLASS groupvar; VAR var1
var2 ...;`, reporting both pooled-variance and Satterthwaite/Welch
t-test results), or paired (`PAIRED var1*var2 ...;`, one paired
t-test per pair); prints N/Mean/StdDev/StdErr and the t/df/Pr>|t|
results, no `OUT=` dataset), `FTEST` (variance tests — with no `CLASS`
statement, each `VAR` is a one-sample test of `H0: variance = h0` using
the unbiased sample variance and a default `H0=1`; with one `CLASS`
statement, each `VAR` is an independent two-sample test of the variance
ratio between the first- and second-observed non-missing CLASS levels,
and the CLASS variable must have exactly two levels. `ALPHA=` defaults
to 0.05 and controls the reported confidence limits and reject decision;
`H0=` must be positive and `ALPHA=` must lie strictly between 0 and 1.
Missing response/CLASS values are omitted without reordering input rows;
insufficient or constant samples are rejected rather than producing a
misleading ratio. The report includes N/variance/F, numerator and
denominator degrees of freedom, upper-tail `Pr > F`, the two-sided
p-value for the equality-of-variances null, and exact chi-square/F
confidence limits. `OUTPUT OUT=` (or the `OUT=` alias) writes one
result row per VAR with the documented `Variable`, `Test`, `H0`, `Alpha`,
`N`, `NMissing`, `N1`, `N2`, `Level1`, `Level2`, `Variance1`,
`Variance2`, `VarianceRatio`, `FValue`, `DF1`, `DF2`, `PValue`,
`PValueUpper`, `LowerCL`, `UpperCL`, and `RejectH0` columns. Scope cuts:
no paired/BY/FREQ/WEIGHT/MODEL or other real statistical-PROC designs;
unsupported statements/options raise clear compile errors), and `ANOVA`
(one-way with exactly one
`CLASS` variable and `MODEL y = classvar;` — via scipy's `f_oneway`;
prints Class Level Information plus the classic Source/DF/Sum of
Squares/Mean Square/F Value/Pr > F table, R-Square, Coeff Var, and
Root MSE, no `OUT=` dataset; two-way and N-way with 2+ `CLASS`
variables and a `MODEL` naming main-effect terms (`a`) and/or
`*`-joined interaction terms (`a*b`, `a*b*c`, ...) — every MODEL term
must reference only declared `CLASS` variables — via a statsmodels
formula (`C(a) + C(b) + C(a):C(b)`, intercept included, matching real
PROC ANOVA's default parameterization) fit with
`statsmodels.formula.api.ols` and printed with
`statsmodels.stats.anova.anova_lm(..., typ=2)`; Type II sums of
squares is a documented simplification — real PROC ANOVA is itself
documented as requiring a *balanced* design, for which Type I/II/III
SS all agree, so Type II stands in without attempting to replicate
SAS's exact SS partitioning for unbalanced data; no `OUT=` dataset
here either), and `NPAR1WAY` (`CLASS groupvar; VAR
var1 var2 ...;`, one report block per `VAR`; always prints a
Wilcoxon-scores rank-sums-by-group table, then a Wilcoxon rank-sum
test — via scipy's `mannwhitneyu` — when `CLASS` has exactly 2
non-missing levels, or a Kruskal-Wallis test — via scipy's
`kruskal`, reported as Chi-Square/DF/Pr > Chi-Square — when it has
more than 2; no `OUT=` dataset. Scope cut: only this default
Wilcoxon/Kruskal-Wallis behavior is implemented — `EDF`, `MEDIAN`,
`SAVAGE`, and other NPAR1WAY test-selection options are not, and the
printed Wilcoxon two-sample statistic is scipy's Mann-Whitney U
rather than SAS's normalized S statistic), and `NPVAR` (one-sample
nonparametric location tests — `VAR var1 var2 ...;` is required and
names numeric response variables; `H0=` supplies a finite null location
and defaults to 0; `WILCOXON` computes the two-sided one-sample
Wilcoxon signed-rank test, discarding values equal to H0 and using
average ranks for tied absolute differences, with the printed `S`
following SAS's `W+ - n(n+1)/4` convention; `SIGN` computes the exact
two-sided binomial sign test; when neither test option is supplied,
both tests run in that order. Missing input values are omitted per VAR,
and input row order is retained for the analysis; a VAR with no non-missing
numeric observations, or with nonnumeric/non-finite values, raises a clear
runtime error. `WHERE` is honored,
and `OUTPUT OUT=ds;` (or the `OUT=` alias) writes one result row per
VAR/test pair with this compiler's documented `Variable`, `Test`, `H0`,
`N`, `NMissing`, `NZero`, `NNonzero`, `Positive`, `Negative`,
`Statistic`, `TPlus`, `TMinus`, and `PValue` columns. Scope cuts:
this is deliberately a one-sample location subset —
`CLASS`/paired/`BY`/`FREQ`/`WEIGHT`
designs, exact-test controls, confidence intervals, and other
NPVAR-specific options/statements raise a clear compile error rather
than being silently ignored; SciPy's two-sided signed-rank p-value
convention is reported instead of claiming every SAS approximation
and continuity-correction detail), and `NESTED` (variance components for
nested designs — `CLASS` lists nesting factors outer-to-inner and each
`VAR` response is analyzed by the EMS method; one- and two-level designs
allow unbalanced data, three or more levels require a balanced design;
raw EMS estimates may be negative, as in real SAS; print-only), and `PRINCOMP` (principal
component analysis via scikit-learn — `VAR var1 var2 ...;` for the
input columns, `N=n` for how many components to compute (default: all
of them), `COV` to fit PCA on the raw covariance matrix instead of the
default standardize-then-correlation-matrix behavior, and `OUTPUT
OUT=`/`OUT=` for the input rows plus 1-based `Prin1..PrinN` score
columns, alongside printed Eigenvalues (Eigenvalue/Difference/
Proportion/Cumulative) and Eigenvectors tables), `FACTOR` (exploratory
factor analysis via scikit-learn's `FactorAnalysis` — same `VAR
var1 var2 ...;` (required) and dual-form `OUTPUT OUT=`/`OUT=` shape as
`PRINCOMP`, fit on the same standardize-then-correlation-matrix data;
`N=n` picks the number of factors, and when it's omitted we reproduce
real SAS FACTOR's own default, the Kaiser criterion — a first pass
computes the correlation matrix's eigenvalues (`numpy.linalg.eigvalsh`)
and counts how many exceed 1.0 (clamped to at least 1), then that count
is used as `n_components` for a second, actual fitting pass. Prints "The
FACTOR Procedure" and a "Factor Pattern" loadings table (`VAR` variables
x retained factors), reusing `PRINCOMP`'s Eigenvectors print styling;
`OUT=` gets the fit-subset rows augmented with 1-based `Factor1..FactorN`
score columns, matching real SAS's own naming for these. Scope cut: no
variance-explained table — unlike PCA's components, `FactorAnalysis`
does not expose a clean per-factor proportion-of-variance figure, so only
the loadings are printed), `CANCORR` (canonical correlation analysis via
scikit-learn's `cross_decomposition.CCA` — `VAR var1 var2 ...;` and
`WITH var1 var2 ...;` name the two sets of numeric variables between which
canonical correlations are found (both required), fit on the same
standardize-then-fit data `PRINCOMP`/`FACTOR`/`PLS` use;
`n_components = min(len(VAR vars), len(WITH vars))`, real SAS CANCORR's own
default. Prints "The CANCORR Procedure" and a "Canonical Correlation" table
(one row per canonical variate pair, reusing `PRINCOMP`'s Eigenvalues table
print styling) — the coefficient for each component is computed as
`numpy.corrcoef` between that component's VAR-side and WITH-side canonical
variate scores (`CCA` doesn't expose canonical correlations directly).
`OUTPUT OUT=`/`OUT=` (same dual-form handling as `PRINCOMP`) gets the
fit-subset rows augmented with 1-based `Can1..CanN` VAR-side and
`With1..WithN` WITH-side canonical variate score columns — a documented
naming choice of ours, not an attempt to reproduce real SAS CANCORR's own
`OUT=` column names. Both score sets come from the same CCA fit, so
corresponding variates stay paired; canonical variate signs are inherently
arbitrary and are left as returned by the fit. Scope cuts: no significance
testing (no Wilks' Lambda / approximate F tests — only the canonical
correlation coefficients themselves are printed)), `MDS` (multidimensional
scaling via scikit-learn's `manifold.MDS` — `VAR var1 var2 ...;` names at
least 2
numeric columns (required) treated as raw coordinate data, from which
`sklearn.manifold.MDS`'s own default `metric='euclidean'` behavior derives
pairwise Euclidean dissimilarities internally — a deliberate scope cut
versus real SAS MDS's much richer input-data-type/`LEVEL=`/`CONDITION=`/
`SHAPE=` options for pre-supplied dissimilarity-matrix input, which aren't
implemented here. A `DIMENSION=k` PROC-statement option picks the number
of output dimensions, defaulting to `2`, matching real SAS MDS's own
default; it's the only tuning option supported. Fits with a fixed
`random_state` and `n_init=4` for deterministic output — MDS's SMACOF
algorithm is otherwise nondeterministic across runs, the same rationale
`FASTCLUS`'s `KMeans` fit fixes `random_state` for. Prints "The MDS
Procedure", the achieved stress value (`MDS.stress_`), and a rounded
preview of the embedded coordinates. `OUTPUT OUT=`/`OUT=` (same dual-form
handling as `PRINCOMP`/`FACTOR`/`CANCORR`) gets the fit-subset rows
(missing `VAR` values dropped) augmented with 1-based `Dim1..DimK`
embedding-coordinate columns, real SAS MDS's own naming convention for
these. Scope cuts: Euclidean-distance-from-raw-coordinates only, no
pre-supplied dissimilarity matrix input; no `INDIVIDUAL`/`MATRIX` output
beyond the coordinate table), `CORRESP` (simple correspondence
analysis via SVD — `TABLES rowvar, colvar;` (required) names exactly the
two categorical variables to cross into an observed-count contingency
table via `pandas.crosstab`, the same crosstab-construction approach PROC
FREQ's own two-way `TABLES a*b;` uses; naming anything other than exactly
two variables is a compile error, since multiple correspondence analysis
(MCA across 3+ variables/`VAR`/`SUPPLEMENTARY` sets) is out of scope here.
Standard textbook simple-CA algorithm: expected counts under independence
`E = outer(row_totals, col_totals) / n`, standardized residuals `S = (O -
E) / sqrt(E)`, a plain `numpy.linalg.svd` of `S`, and row/column masses
rescaling the singular vectors into coordinates — a "symmetric"/
"principal" normalization where both row and column coordinates carry the
singular-value scaling, the only row/column coordinate normalization
convention implemented (real SAS CORRESP's `PROFILE=`/`NORMALIZE=` tuning
options between row-principal/column-principal/symmetric normalizations
are not exposed). `DIMENSION=k` (PROC-statement option, default 2,
matching this compiler's other `DIMENSION=`-shaped PROCs) picks how many
dimensions to retain, clamped to the table's actual rank
(`min(nrows, ncols) - 1`). Prints "The CORRESP Procedure", an "Inertia and
Chi-Square Decomposition" table (Singular Value/Inertia/Percent/Cumulative
Percent per retained dimension, reusing `PRINCOMP`'s Eigenvalues table
print styling), then "Row Coordinates" and "Column Coordinates" tables
(one row per category, one column per retained dimension `Dim1..DimK`).
`OUT=` (PROC-statement option only, no `OUTPUT OUT=` form) gets a stacked
dataset with `_TYPE_` (`ROW`/`COLUMN`), `_NAME_` (the category label), and
`Dim1..DimK` coordinate columns — a documented column-naming choice of
ours, not literal SAS CORRESP's own `OUT=` dataset shape. Scope cuts: only
simple (two-variable) correspondence analysis, no MCA; no inertia/
chi-square significance testing beyond the plain decomposition table; and
the residual matrix `S` is built from raw counts rather than row/column
*proportions* the classic literature formulation uses — an overall
constant-factor (`sqrt(n)`) rescaling of every singular value/coordinate
relative to that convention, not a difference in the resulting row/column
configuration or clustering), `MI` (multiple imputation of missing
values — the generator counterpart to `MIANALYZE`: `VAR var1 var2 ...;`
(required) names the numeric columns to impute; for each such column with
missing values, fits a stochastic linear-regression imputation model —
an `sklearn.linear_model.LinearRegression` predicting this column from
the *other* `VAR` columns, trained on rows where this column and every
predictor are observed (a single-column `VAR` statement, or a column with
no usable predictor rows, falls back to drawing from that column's own
observed `Normal(mean, std)`; the same fallback also applies row-by-row
whenever a missing row's predictor values are themselves incomplete).
Each of `NIMPUTE=` (default `5`, real SAS MI's own default) imputed
copies fills every missing value with the fitted model's prediction plus
independent `Normal(0, residual std)` noise — the noise is what makes the
`NIMPUTE=` copies genuinely differ from each other, unlike plain
deterministic regression imputation; already-observed values are left
unchanged and identical across every copy. `SEED=` seeds the draws (same
reproducible-vs-random convention as `SURVEYSELECT`'s own `SEED=`,
omitted for a random seed each run). The `NIMPUTE=` copies are stacked
into one `OUT=` dataset (required, like `SURVEYSELECT`'s own `OUT=` —
without it there is no way to use the imputed data) with a leading
`_Imputation_` column numbered `1..NIMPUTE=`, real SAS MI's own naming
convention. Prints "The MI Procedure", a simple per-`VAR`-column "Missing
Data Patterns" summary (N observed/N missing/percent missing), and the
`NIMPUTE=`/`SEED=` used. Scope cuts: only this simple stochastic
linear-regression imputation is implemented — real SAS MI's `MCMC`/`FCS`/
monotone-pattern/propensity-score methods, and its support for imputing
categorical/classification variables, are all out of scope; no
missing-data-pattern diagnostics beyond the simple summary above; each
column's imputation model is fit independently in one pass, not via the
iterative chained-equations/Gibbs-sampling refinement real SAS MI's own
`MCMC`/`FCS` methods use), and `SURVEYSELECT`
(simple random sampling — `METHOD=SRS`, the only supported method and
real SAS's own default, so `METHOD=` can be omitted entirely; exactly
one of `N=n` (an exact sample size) or `SAMPRATE=rate` (a proportion,
sampling `round(rate * nrows)` rows) is required; optional `SEED=` for
reproducible sampling, omitted for a random seed each run; and an
optional `STRATA var1 var2 ...;` that samples independently within
each distinct combination of STRATA values, applying the same
`N=`/`SAMPRATE=` per stratum — a stratum with fewer rows than `N=`
requests contributes all of its rows rather than erroring; `OUT=` is
required, like real SAS. Scope cuts: only `METHOD=SRS` is implemented
— systematic, PPS, and SAS's other sampling methods are not — and
there is no `OUTALL=`/`SELECTALL` or other advanced option support),
`SURVEYMEANS` (survey-weighted descriptive statistics — one or more
numeric `VAR var1 var2 ...;` variables and an optional `WEIGHT wtvar;`
statement; omitting `WEIGHT` treats every row as weight 1, i.e. an
unweighted analysis. For each VAR variable, computes the survey-weighted
N, Mean (`sum(w*x)/sum(w)`), StdErr, and a 95% confidence interval
(`LowerCL`/`UpperCL`) for the mean, printed in a "The SURVEYMEANS
Procedure" statistics table and, with `OUTPUT OUT=ds;`, written to a
dataset with one row per VAR variable (columns `Variable`/`N`/`Mean`/
`StdErr`/`LowerCL`/`UpperCL`). Scope cuts: only a `WEIGHT` statement is
supported — no `STRATA`/`CLUSTER` statements and no `VARMETHOD=` choice
of variance estimator; the standard error is a simplified
simple-random-sampling approximation (weighted variance of the variable
divided by N, square-rooted, with a t-distribution 95% CI exactly like
PROC MEANS' own `LCLM`/`UCLM` — see `t_crit`), not real SURVEYMEANS'
default Taylor-series linearization variance estimator for
stratified/clustered designs), `SURVEYFREQ` (survey-weighted one-way frequency tables — a single
`TABLES var;` variable (required; two-way `TABLES a*b;` crosstabs are
out of scope) plus an optional `WEIGHT wtvar;` naming a numeric survey
weight column; omitting `WEIGHT` treats every row as weight 1, the same
unweighted-fallback convention used elsewhere in this compiler for an
optional `WEIGHT` statement. For each category, prints the weighted
Frequency (sum of weights in that category), Percent (of the total
weight), and Std Err of Percent under "The SURVEYFREQ Procedure"
header, and an optional `OUTPUT OUT=ds;` writes the same one row per
category with columns `<var>`/`Frequency`/`Percent`/`StdErr`. Scope
cuts: only a plain `WEIGHT` statement is supported — no `STRATA`/
`CLUSTER` design statements (both raise a clear error rather than being
silently ignored) and no `VARMETHOD=` — and the standard error is a
simplified simple-random-sample-with-replacement (SRSWR) Taylor-
linearization approximation of the weighted-proportion ratio estimator
(every row treated as one independent SRSWR draw carrying its own
weight, ignoring finite-population correction and any design
structure), not real SURVEYFREQ's own design-based Taylor-series
variance estimator; there is also no confidence-interval or
chi-square-test option support for two-way tables since two-way tables
themselves are out of scope here), `SURVEYREG` (survey-weighted linear regression via statsmodels
`WLS` — structurally identical to `REG`, swapping ordinary least
squares for weighted least squares with an optional `WEIGHT wtvar;`
statement supplying the survey weight; omitting `WEIGHT` treats every
row as weight 1, i.e. an unweighted (plain OLS) analysis, the same
unweighted-fallback convention `SURVEYMEANS`/`SURVEYFREQ` use. Prints
"The SURVEYREG Procedure" plus the full statsmodels summary (R²,
F-statistic, and coefficient table with estimate/std error/t-value/
p-value, exactly like `REG`'s own summary), and supports the same
`OUTPUT OUT= P=/R=` machinery as `REG`/`ROBUSTREG`/`QUANTREG` for
predicted values / residuals. Scope cuts: real SAS `SURVEYREG` supports
complex survey designs via `STRATA`/`CLUSTER` statements and reports
design-based Taylor-series linearization standard errors that account
for stratification and clustering — neither is implemented here;
`STRATA`/`CLUSTER` both raise a clear compile error rather than being
silently ignored, and the reported coefficient standard errors/p-values
are plain WLS model-based standard errors, not real `SURVEYREG`'s own
design-based variance estimator),
`PLAN` (randomization-plan generation, scoped to the single most common
case — a completely randomized design (CRD) with no `DATA=` input at
all, since it generates a dataset from scratch rather than reading one,
like `SURVEYSELECT`: `FACTORS unitsname=n trtname=k;` names exactly two
factors, an experimental-unit factor followed by a treatment factor;
`unitsname` (the `n` experimental units) is randomly permuted, and
`trtname` (`k` treatment levels, which must evenly divide `n`) has each
of `1..k` repeated `n/k` times and randomly shuffled, the two random
sequences then paired up positionally — the standard textbook CRD
treatment assignment. `SEED=` (a PROC-statement option, like
`SURVEYSELECT`'s) makes the randomization reproducible; omitted, a
random seed is used each run. Prints "The PLAN Procedure", a small
factor-name/level-count summary, and the resulting randomization table;
`OUTPUT OUT=ds;` is required (a generated plan otherwise can't be used
elsewhere in the compiled program) and returns one row per unit, with
columns named after `unitsname` and `trtname`. An `ORDERED` keyword
after a factor's level count (real SAS PLAN syntax) is accepted but
has no effect — both factors are always randomized. Scope cuts: only
this single-FACTORS-statement CRD case is supported — real SAS PLAN's
general nested/crossed multi-factor `FACTORS` syntax, and its
`TREATMENTS`/`BLOCKS` statements and multiple randomization-restriction
levels (randomized complete block designs, Latin squares, split-plot
structures), are not attempted; a treatment level count that doesn't
evenly divide the unit count is a compile error rather than an uneven
allocation, as is anything other than exactly two `FACTORS`),
`EXPAND` (numeric time-series interpolation/expansion — `DATA=` and an
explicit `OUT=` (PROC option or `OUTPUT OUT=`) are both required; `ID timevar;`
is required, and an optional `BY` statement processes each group independently;
`VAR var1 var2 ...;` and
`CONVERT source=target ...;` select one or more numeric series, with all
numeric columns used when neither is supplied. `METHOD=LINEAR` (the
compiler's default; real SAS's `JOIN` spelling is accepted as an alias),
`METHOD=STEP`, `METHOD=NONE`, and an unconstrained
natural `METHOD=SPLINE` are supported. A positive numeric `DELTA=` controls
the output grid; when omitted, the median positive input spacing is used.
`DELTA=`/`LIMIT=` are explicit compiler-level grid controls rather than a
claim to implement every real SAS frequency-conversion option. `EXTRAPOLATE`
extends the grid by one `DELTA` step on each side, while
`LIMIT=n` is a bounded-extrapolation shorthand that adds `n` steps on each
side. Missing source values are used as interpolation knots where a method
can estimate them, but remain missing at unsupported edges; generated rows
retain the ID/BY values and carry other input columns forward. IDs must be
finite and strictly increasing within each group. Scope cuts: real SAS's
`ID INTERVAL=`, `FROM=`, `TO=`, `FACTOR=`, `ALIGN=`, `OBSERVED=`,
`OUTEST=`, transformation statements/options, constrained spline forms, and
explicitly selected character/categorical series are rejected with a clear
compile-time or runtime error; this subset intentionally uses linear
interpolation as its default rather than real SAS's spline default), and
`ARIMA` (ARIMA time series modeling/forecasting via
statsmodels — scoped hard to a single batch-mode `IDENTIFY`/`ESTIMATE`/
`FORECAST` block: `IDENTIFY VAR=var;` names the series, `ESTIMATE
P=p D=d Q=q;` fits `ARIMA(p, d, q)` (any subset of `P=`/`D=`/`Q=`
defaults to 0) and prints the model summary (AIC/BIC/coefficient
table, via `model.summary()` like `REG`/`LOGISTIC`), and an optional
`FORECAST LEAD=n OUT=ds;` forecasts `n` steps ahead, printing a
Period/Forecast/Lower 95%/Upper 95% table and writing it to `OUT=` with
columns `period`/`FORECAST`/`L95`/`U95`. Both `IDENTIFY VAR=` and
`ESTIMATE` are required (a degenerate, unrequested `p=0,d=0,q=0` model
is refused rather than silently fit); `FORECAST` is optional — without
it, `ARIMA` is print-only like `TTEST`/`ANOVA`/`CLUSTER`. Scope cuts:
only one `IDENTIFY`/`ESTIMATE`/`FORECAST` block is supported (no
iterative re-`ESTIMATE`), no differencing-in-`VAR` syntax
(`VAR=y(1)`) — use `ESTIMATE D=` instead, no seasonal
`P=(...)(...)`/`SEASONAL=` multi-factor terms, no `INPUT=`
transfer-function (ARIMAX) terms, no `OUTLIER` statement, no `ESTIMATE
METHOD=`; `FORECAST ID=` is parsed (so it doesn't error) but real
date-arithmetic extrapolation of that variable is not implemented —
forecast periods in `OUT=` are always sequential integers `1..LEAD`),
`LIFETEST` (Kaplan-Meier survival curve estimation via
`statsmodels.duration.survfunc.SurvfuncRight` — `TIME
timevar*censorvar(censorvalue);` is required and names the
time-to-event variable, the censoring-status variable, and the single
value of that status variable meaning "censored" (any other value
means the event occurred); prints the KM table (Time/Surv prob/Surv
prob SE/num at risk/num events, via `.summary()`), a brief N/events/
censored line, and the median survival time (the first time the curve
drops to <= 50% survival, or `.` when never reached — its confidence
interval is not computed). An optional `STRATA groupvar;` prints one
KM table per distinct stratum value plus, when there are 2+ strata, an
overall log-rank test (`statsmodels.duration.survfunc.survdiff`,
Chi-Square and p-value) comparing survival across them. Scope cuts:
exactly one `CENSOR()` value is supported — real SAS's `CENSOR(0, 2)`-
style multi-value lists are not — and there is no `OUTSURV=` output
dataset; like `TTEST`/`ANOVA`/`CLUSTER`, `LIFETEST` is print-only),
and `PHREG` (Cox proportional hazards regression via statsmodels'
`PHReg` — `MODEL timevar*censorvar(censorvalue) = x1 x2 ...;` (note
this is a *different* MODEL shape from the shared `y = x1 x2 ...;`
form below: the left-hand side names the survival time variable and a
censoring indicator, with the single value in parentheses marking a
*censored* observation — any other observed value of `censorvar`
means the event occurred); prints the statsmodels summary
(coefficient/log-hazard-ratio table) plus a "Hazard Ratio Estimates"
section listing each predictor's `exp(coef)`. Scope cuts: only a
single censor value is supported (real SAS PHREG allows
`censor(v1, v2, ...)`), there is no `OUTPUT OUT=` for risk
scores/residuals, no `STRATA` statement, and no time-dependent
covariates; `STRATA` and other unsupported statements/options are rejected
with clear compile errors — print-only, like `TTEST`/`ANOVA`/`CLUSTER`),
`RELIABILITY` (parametric lifetime-distribution fitting by maximum
likelihood on possibly right-censored data — `VAR time;` names the single
numeric time-to-event column (required) and an optional
`CENSOR(censorvalue)=censorvar;` names a censoring-status column and the
single value of it meaning "censored" (every other observed value means
the failure time was actually observed) — the identical one-value
convention `LIFETEST`'s `TIME timevar*censorvar(censorvalue);` and
`PHREG`'s `MODEL timevar*censorvar(censorvalue) = ...;` already use above,
just spelled as its own statement since `RELIABILITY`'s `VAR` statement
only ever carries the time variable; without `CENSOR`, every observation
is treated as an observed failure time. `DISTRIBUTION=` is a
PROC-statement option (so it goes on the `PROC RELIABILITY ...;` line
itself, e.g. `PROC RELIABILITY DATA=ds DISTRIBUTION=WEIBULL;`, not its own
statement) selecting the fitted distribution: `WEIBULL` (default, matching
real SAS RELIABILITY's own default) via `scipy.stats.weibull_min`,
`EXPONENTIAL` via `scipy.stats.expon`, or `LOGNORMAL` via
`scipy.stats.lognorm` — any other value is a clear compile error naming
the unsupported distribution. Fitting is done directly via
`scipy.optimize.minimize` on the right-censored negative log-likelihood
(log-pdf for each observed failure time, log of the survival function for
each censored time) — deliberately not `scipy.stats.<dist>.fit`, which has
no support for censored data. Prints a "The RELIABILITY Procedure" header
naming the distribution, an observations/events/censored count line, a
parameter-estimate table (with an approximate standard error derived from
BFGS's own `hess_inv` via the delta method when available — an
approximation, not a rigorous asymptotic calculation, and simply omitted
when unavailable), and the fitted distribution's mean life and median
life (its 50th percentile). No `OUTPUT OUT=` dataset — this proc's result
is a single fitted distribution's parameters, not a per-observation
curve, so like `TTEST`/`ANOVA`/`CLUSTER`/`LIFETEST` it is print-only.
Scope cuts: only these three distributions (real SAS RELIABILITY also
offers `LOGLOGISTIC`/`GAMMA`/`NORMAL`/and more), only a single `CENSOR()`
value (no left- or interval-censoring), and no `PROBPLOT` or
goodness-of-fit test statistics), `SEVERITY` (maximum-likelihood fitting
of candidate loss distributions — `LOSS y;` names the response and `DIST`
lists from `EXPONENTIAL`/`LOGNORMAL`/`WEIBULL`/`GAMMA`/`NORMAL`/`PARETO`
(aliases `EXP`/`LOGN`/`NORM` accepted), fit with `scipy.stats` MLE;
reports N/log-likelihood/AIC/BIC/parameters per distribution and flags the
smallest-AIC best, with an optional `OUTEST=` result dataset; strictly
positive families reject non-positive data), and
`GENMOD` (generalized linear models via statsmodels `GLM` — generalizes
`REG` (Gaussian/identity) and `LOGISTIC` (Binomial/logit) to other
exponential-family distributions with a configurable link: `MODEL y =
x1 x2 ... / DIST=dist LINK=link;`, where `DIST=` is `NORMAL`/`GAUSSIAN`
(the default when `DIST=` is omitted, matching real GENMOD),
`POISSON`, `GAMMA`, or `BINOMIAL`/`BIN`, and `LINK=` is `IDENTITY`,
`LOG`, or `LOGIT` — omitting `LINK=` uses each family's own canonical
default link, matching both SAS's and statsmodels' default behavior;
prints the fitted model summary via `model.summary()` like
`REG`/`LOGISTIC`/`ARIMA`. Scope cuts: no `CLASS` statement (predictors
are always coerced to numeric, unlike `GLM`/`LOGISTIC`'s dummy-encoding
path), no `LINK=POWER(exponent)` (raises a compile error rather than
guessing the exponent — `IDENTITY`/`LOG`/`LOGIT` are the only supported
links), and no `OUTPUT OUT=` (GENMOD's `OUTPUT` statement has many
`DIST=`-specific statistic keywords that are out of scope here;
`GENMOD` is print-only, like `TTEST`/`ANOVA`/`CLUSTER`/`ARIMA` without
`FORECAST`), `DISCRIM` (linear discriminant analysis / classification
via scikit-learn's `LinearDiscriminantAnalysis` — `CLASS groupvar;`
names the single grouping/response variable (required; real SAS DISCRIM
itself only ever accepts one CLASS variable, so this isn't a scope cut)
and `VAR var1 var2 ...;` lists the numeric predictors (also required);
`OUTPUT OUT=`/`OUT=` (handled the same dual-form way as `FASTCLUS`/
`PRINCOMP`) returns the fit-subset rows augmented with a predicted-class
column named `_INTO_` (matching real SAS's own name for it) and one
posterior-probability column per distinct class level, named
`prob_<level>` — a documented naming convention of ours, not an attempt
to reproduce SAS's own column-naming scheme for these. Always prints
"The DISCRIM Procedure" with a resubstitution classification summary — a
confusion matrix (actual vs. predicted class on the training data itself)
plus the overall resubstitution accuracy/error rate — real SAS DISCRIM's
own default output shape, whether or not `OUT=` is given. Scope cuts: no
cross-validated error rate (resubstitution/apparent error rate only), no
`PRIORS=` (equal priors, scikit-learn's default), no `POOL=` (LDA always
pools covariance across classes), and no quadratic discriminant analysis
(real SAS's `METHOD=` option)), `CANDISC` (a focused pooled-covariance
  linear discriminant classifier modeled on the existing `DISCRIM` runtime:
  `DATA=` may name a WORK or registered-LIBNAME table (or default to the
  prior WORK dataset), exactly one `CLASS group;` variable is required, and
  `VAR x1 x2 ...;` accepts plain numeric predictors (including simple
  `x1-x3` ranges). `OUT=` and `OUTPUT OUT=` return the complete-case rows in
  original input order, augmented with the predicted class `_INTO_` and
  posterior columns `prob_<class>`. The report prints observation counts, a
  class frequency/prior/mean/standard-deviation summary, the pooled covariance
  matrix, and a resubstitution confusion matrix/accuracy report. A
  `PRIORS EQUAL;` statement or explicit `PRIORS class=value ...;` assignments
  (and a documented positional numeric-prior form) are validated and actually
  passed to the fitted model; supplied values must be positive and sum to one,
  while unsupported forms such as `PROPORTIONAL` are rejected. Default priors
  are equal. Missing class/predictor values are removed jointly before labels
  are normalized, invalid/non-finite numeric predictors and insufficient data
  fail clearly, and the retained row order is deterministic. The common
  `WHERE`, `OBS=`, and `FIRSTOBS=` filters are supported before the analysis.
  Unsupported CANDISC statements (`BY`, `FREQ`, `WEIGHT`, `TESTCLASS`, ...),
  PROC options such as `METHOD=`, `POOL=`,
  `ANOVA`, or `DISTANCE`, and OUTPUT statistic selections are rejected with
  explicit compile errors rather than ignored. This focused implementation
  does not add canonical-variate score columns or SAS hypothesis-test tables;
  see `examples/proc_candisc.sas`),
`STEPDISC` (stepwise discriminant variable selection via Wilks' Lambda,
computed directly from the data with numpy/pandas -- `CLASS groupvar;`
names the single grouping variable (required, mirroring `DISCRIM`'s own
`CLASS` requirement) and `VAR var1 var2 ...;` lists the candidate
numeric predictors to select among (required, at least 2 candidates).
At each step, for every not-yet-selected candidate, Wilks' Lambda —
`det(W) / det(T)`, where `W` is the pooled within-group scatter matrix
and `T` is the total scatter matrix of the currently-considered
variable set — is computed for {already-selected variables + that
candidate}; whichever candidate *minimizes* the resulting Lambda is
entered. Selection stops once the best remaining candidate would not
decrease Lambda by more than a fixed absolute improvement threshold
(0.0001) versus the previous step, or once there are no candidates
left. Always prints "The STEPDISC Procedure" with a step-by-step entry
log (variable entered and the resulting Wilks' Lambda at each step)
and a final "Selected Variables" summary. Scope cuts: only
`METHOD=FORWARD` (the default) is implemented — real SAS STEPDISC's
`METHOD=BACKWARD` and the default `METHOD=STEPWISE` also consider
*removing* already-entered variables, which isn't implemented here, so
an explicit `METHOD=BACKWARD`/`METHOD=STEPWISE` raises a compile error
naming the unsupported method rather than being approximated; no
`SLENTRY=`/`SLSTAY=` significance-level-based stopping rule (real SAS
STEPDISC converts Lambda to an approximate F statistic and tests it
against a significance level — a simple fixed absolute
Lambda-improvement threshold is used instead); no partial/pooled/
average R-square statistics; no `PRIORS=`; and no `OUT=` — real SAS
STEPDISC has no canonical "scored dataset" the way `DISCRIM` does,
since STEPDISC's job is variable *selection*, not classification, so
the selected variables are reported only through the printed report),
`HPSPLIT` (decision tree classification via scikit-learn's
`DecisionTreeClassifier` — `CLASS target;` names the single categorical
response variable (required, mirroring `DISCRIM`'s `CLASS groupvar;`
requirement) and the shared `MODEL target = x1 x2 ...;` syntax (like
`REG`/`GLM`/`PLS`, not a bare `VAR` list — real SAS `HPSPLIT` uses
`MODEL`) names the response again on its left-hand side, which must
match the `CLASS` variable, plus the plain-numeric predictors on its
right-hand side (no `CLASS`-driven dummy-encoding of predictors,
matching `REG`'s plain-numeric baseline — trees split numeric thresholds
natively so this isn't a real limitation). A `MAXDEPTH=n`
PROC-statement option sets the fitted tree's max depth (real SAS
`HPSPLIT`'s own most commonly used tuning option); omitted, it defaults
to scikit-learn's own unlimited depth, matching real SAS `HPSPLIT`'s own
default. Always prints "The HPSPLIT Procedure" with the same
resubstitution classification summary shape as `DISCRIM` (confusion
matrix plus resubstitution accuracy/error rate) plus a Variable
Importance table (`feature_importances_`, one row per predictor).
`OUTPUT OUT=`/`OUT=` (same dual-form handling as `DISCRIM`) returns the
fit-subset rows augmented with a predicted-class column named `_INTO_`
— mirroring `DISCRIM`'s own naming choice for the same kind of column,
not necessarily real SAS `HPSPLIT`'s own output variable naming. Scope
cuts: classification only (a `CLASS` statement is required — real SAS
`HPSPLIT` also supports regression trees when the target isn't a
`CLASS` variable, out of scope here; omitting `CLASS` raises a clear
compile error rather than silently doing something else);
resubstitution error rate only, no cross-validated pruning / `PRUNE=`
(matching `DISCRIM`'s own scope cut); `MAXDEPTH=` is the only supported
tuning option (no `MAXBRANCH=`, `MINLEAFSIZE=`, `SPLITCRIT=`, ...); no
`CODE=`/`RULES=` scoring-code export; no tree-plot/ODS graphics output
(this compiler's `SGPLOT`-based plotting infrastructure is a separate
feature, out of scope for this integration)),
`HPFOREST` (random forest classification via scikit-learn's
`RandomForestClassifier` — structurally almost identical to `HPSPLIT`
above, its direct template, but fitting an ensemble of trees instead of
a single tree. `CLASS target;` and the shared `MODEL target = x1 x2
...;` syntax work exactly as in `HPSPLIT` (response on the CLASS
statement and again on `MODEL`'s left-hand side, which must match;
plain-numeric predictors on the right-hand side, no dummy-encoding). An
`NTREES=n` PROC-statement option sets the number of trees in the
forest; omitted, it defaults to scikit-learn's own default (100 trees).
A `MAXDEPTH=n` PROC-statement option sets each tree's max depth, same
meaning as `HPSPLIT`'s own `MAXDEPTH=`; omitted, it defaults to
scikit-learn's own unlimited depth. Always prints "The HPFOREST
Procedure" with the same resubstitution classification summary shape as
`HPSPLIT` (confusion matrix plus resubstitution accuracy/error rate)
plus a Variable Importance table (`feature_importances_`, scikit-
learn's own average across all trees in the forest, one row per
predictor). `OUTPUT OUT=`/`OUT=` (same dual-form handling as `HPSPLIT`)
returns the fit-subset rows augmented with a predicted-class column
named `_INTO_`. A fixed `random_state` is used internally so that
compiled output is deterministic across runs — a random forest is
otherwise nondeterministic (bootstrap sampling plus random feature
subsets per split), unlike `HPSPLIT`'s single tree. Scope cuts:
classification only (a `CLASS` statement is required, same as
`HPSPLIT` — real SAS `HPFOREST` also supports regression forests, out
of scope here); resubstitution error rate only, no out-of-bag (OOB)
error estimate and no cross-validation (matching `HPSPLIT`'s own scope
cut); `MAXDEPTH=`/`NTREES=` are the only supported tuning options (no
`MTRY=`, `VOTE=`, `LEAFSIZE=`, ...); no `CODE=` scoring-code export; no
tree-plot/ODS graphics output), `HPNEURAL` (feedforward
neural network classification via scikit-learn's `MLPClassifier` —
structurally close to `HPSPLIT`: `CLASS target;` names the single
required categorical response variable (required, mirroring `DISCRIM`'s
own `CLASS groupvar;` requirement) and the shared `MODEL target = x1 x2
...;` syntax names the response again on its left-hand side, which must
match the `CLASS` variable, plus the numeric predictors on its
right-hand side. A `HIDDEN=n` PROC-statement option sets the single
hidden layer's unit count (`hidden_layer_sizes=(n,)`), defaulting to
`10` — this compiler's own default, not a reproduction of any real SAS
HPNEURAL default (real SAS HPNEURAL's own `HIDDEN` statement supports
several layers with rich per-layer `ACT=`/`COMBINE=` options; only a
single layer sized by one option is implemented here). The numeric
predictors are standardized with the sample (`ddof=1`) std before
fitting, the same convention `PRINCOMP`/`FACTOR`/`PLS`/`CANCORR` already
use — neural network training is scale-sensitive. Fits with a fixed
`random_state` (like `FASTCLUS`/`MDS`/`FMM`'s own documented rationale
for fixing theirs, since weight initialization is otherwise
nondeterministic) and a generous `max_iter=2000` so training reliably
converges on small datasets. Always prints "The HPNEURAL Procedure"
with a network architecture summary (number of predictors, hidden layer
size, number of output classes) plus the same resubstitution
classification summary shape as `DISCRIM`/`HPSPLIT` (confusion matrix
plus resubstitution accuracy/error rate). `OUTPUT OUT=`/`OUT=` (same
dual-form handling as `DISCRIM`/`HPSPLIT`) returns the fit-subset rows
augmented with a predicted-class column named `_INTO_`, mirroring
`DISCRIM`/`HPSPLIT`'s own naming choice. Scope cuts: classification
only (a `CLASS` statement is required, matching `HPSPLIT`'s own scope
cut — real SAS HPNEURAL also supports regression, out of scope here);
only a single hidden layer via `HIDDEN=n` is supported; no
`TRAIN`/`SCORE`-statement-driven separate train/score datasets — like
`DISCRIM`/`HPSPLIT`, this PROC fits and reports resubstitution
performance on the same `DATA=` dataset; activation function and solver
are scikit-learn's own `MLPClassifier` defaults (`relu` activation,
`adam` solver), not exposed as tunable options; no early stopping /
validation-set-based training control), and
`ROBUSTREG` (robust linear regression via statsmodels
`RLM` — structurally identical to `REG`, swapping ordinary least
squares for M-estimation with Huber's T norm, so a handful of gross
outliers in `y` get down-weighted instead of dominating the fit; same
`OUTPUT OUT= P=/R=` support as `REG`/`GLM`. Scope cut: real SAS
`ROBUSTREG` supports several `METHOD=` estimators (`M`, `MM`, `LTS`,
`S`, ...) — only `METHOD=M` (also real SAS's own default) is
implemented, and an explicit `MODEL ... / METHOD=other;` raises a
compile error rather than being approximated; no `VIF`/`SELECTION=`
like `REG`'s newer options), and
`QUANTREG` (quantile regression via statsmodels
`QuantReg` — structurally identical to `REG`/`ROBUSTREG`, swapping
ordinary least squares for `QuantReg.fit(q=quantile)` so the fitted
line tracks a conditional quantile of `y` instead of its mean; same
plain-numeric `MODEL y = x1 x2 ...;` baseline (no `CLASS`) and the same
`OUTPUT OUT= P=/R=` support as `REG`/`ROBUSTREG`. A `QUANTILE=` PROC-
statement option (real SAS QUANTREG instead has a separate `QUANTILE`
statement) picks the quantile to fit, a float strictly between 0 and 1,
defaulting to `0.5` (the median) — matching real SAS QUANTREG's own
default. Prints "The QUANTREG Procedure" plus the fitted quantile
before the statsmodels summary, mirroring `REG`/`ROBUSTREG`. Scope cut:
real SAS QUANTREG can fit several quantiles in one run via a
space-/paren-separated `QUANTILE=0.25 0.5 0.75` list — only a single
quantile value is supported here, and giving more than one raises a
clear compile error rather than silently keeping only the first),
`COUNTREG` (count-data regression via statsmodels
`discrete.discrete_model.Poisson`/`NegativeBinomial` — structurally
identical to `REG`/`ROBUSTREG`/`QUANTREG` (plain-numeric `MODEL y = x1
x2 ...;` predictors only, no `CLASS`), for a count-valued response. A
`DIST=` MODEL `/`-option (detected the same way `GENMOD`'s `DIST=`/
`LINK=` are) picks `POISSON` (the default when `DIST=` is omitted,
matching real SAS COUNTREG's own default) or `NEGBIN` (Negative
Binomial, NB2 parameterization — estimates a single dispersion
parameter `alpha` alongside the regression coefficients; statsmodels'
own default overdispersion model). Prints "The COUNTREG Procedure"
with the fitted `DIST=`, the statsmodels summary (coefficient/std
err/z/p-value table, like `REG`/`LOGISTIC`/`GENMOD`), and the
log-likelihood. `OUTPUT OUT= PRED=` (real SAS COUNTREG's own keyword
for the fitted mean count) mirrors `REG`/`QUANTREG`'s `OUTPUT OUT=
P=/R=` handling exactly, just with `PRED=` as the recognized
statistic. Scope cuts: no `CLASS` statement; no zero-inflated/hurdle
model variants (real SAS COUNTREG's `ZEROMODEL` statement); no
`OFFSET=`/exposure support; only the NB2 Negative Binomial
parameterization is fit (no NB1/NB-P)), and
`MIXED` (linear mixed-effects models via statsmodels
`MixedLM` — scoped down hard to a single random-intercept model: the
shared `MODEL y = x1 x2 ...;` syntax for the fixed effects (plain
numeric predictors, no `CLASS`-driven dummy-encoding — matching `REG`'s
plain-numeric baseline rather than `GLM`/`LOGISTIC`'s `CLASS` support)
plus exactly one `RANDOM INTERCEPT / SUBJECT=subjectvar;` statement
naming the random-intercept grouping variable; prints the statsmodels
summary (fixed-effect coefficient table plus the `Group Var` random-
intercept variance component) via `model.summary()` like
`REG`/`LOGISTIC`/`GENMOD`. Scope cuts: no random slopes, no multiple
`RANDOM` statements (a `RANDOM` naming anything other than bare
`INTERCEPT` is rejected with a compile error rather than being
mishandled), no `REPEATED` statement/covariance structures, no `CLASS`,
and no `OUTPUT OUT=`/`LSMEANS` — `MIXED` is print-only, like
`TTEST`/`ANOVA`/`CLUSTER`/`GENMOD`), `HPMIXED` (a focused
single-random-intercept linear mixed model built on the same statsmodels
`MixedLM` core as `MIXED`. `DATA=` is required; `CLASS subject;` declares
exactly one subject identity; `MODEL y = x1 x2 ...;` accepts only plain
numeric main effects (an empty right-hand side fits an intercept-only
model); and exactly one `RANDOM INTERCEPT / SUBJECT=subject;` statement is
required. The subject named by `RANDOM` must match the sole `CLASS`
variable. `METHOD=REML` (the default) and `METHOD=ML` are the only
supported estimation methods. `WHERE`, `OBS=`, and `FIRSTOBS=` are
supported both as PROC options and through `DATA=...(...)`. The report
explicitly shows convergence, fixed-effect estimates, subject and residual
variance components, observation/subject counts, and a fitted-value
listing. Missing response/predictor/subject rows are deleted jointly and
reported as excluded; nonnumeric or non-finite model values,
rank-deficient fixed-effects designs, fewer than two subjects, and
insufficient complete data raise clear runtime errors. `OUTPUT OUT=`
supports `PREDICTED=`/`P=`, `RESIDUAL=`/`R=`, and `BLUP=` (including
multiple requested column names); fitted values include the estimated
random-intercept BLUP, residuals are `y - fitted`, and BLUP is the
subject-specific random deviation. `OUTPUT OUT=ds;` with no statistic
copies complete-case rows. Multiple random statements, random slopes,
interactions, CLASS effects, `DDFM`, `LSMEANS`, covariance/standard-error
output options, and other PROC/MODEL/OUTPUT options are rejected with
compile errors rather than ignored. See `examples/proc_hpmixed.sas`),
`VARCOMP` (variance components
estimation, scoped to the simplest, most common case: a one-way
random-effects model with a single `CLASS groupvar;` grouping variable
and `MODEL y = groupvar;` naming that same variable on the right-hand
side — a compile error otherwise, mirroring `ANOVA`'s own one-way
scope cut; real SAS VARCOMP's multi-factor nested/crossed models, e.g.
`MODEL y = a b(a);`, are out of scope here. Only `METHOD=TYPE1` (the
classic ANOVA method-of-moments estimator, real SAS VARCOMP's own
default) is implemented — `METHOD=REML`/`ML`/`MIVQUE0`/`GRR` raise a
clear compile error naming the unsupported method. The Mean Square
Between/Mean Square Error decomposition is computed the same way
`ANOVA`'s own one-way path computes it, then the classic unbiased
method-of-moments variance component estimates are derived from it:
`sigma2_error = MSE` and `sigma2_group = (MSA - MSE) / n0`, where
`n0 = (N - sum(n_i**2)/N) / (a - 1)` is the standard "average group
size" adjustment for unbalanced designs (real SAS VARCOMP's own TYPE1
formula). A negative raw `sigma2_group` estimate — which can happen
with this method-of-moments estimator when there is little true
between-group variance — is clamped to 0 in the printed table (with a
note that the raw estimate was negative), matching how real SAS
VARCOMP itself handles and reports negative variance component
estimates from this method. Prints "The VARCOMP Procedure" and a
"Variance Components Estimates" table (one row per component — the
`CLASS` variable and `Error` — with its estimate and percent of total
variance). Print-only, like `TTEST`/`ANOVA`/`CLUSTER`/`NLIN` — no
`OUTPUT OUT=`), and
`TIMESERIES` (seasonal/trend decomposition via statsmodels
`seasonal_decompose` — scoped down hard to decomposing an already
regularly-spaced series, one row per period in row order: `VAR y;`
(exactly one variable — real SAS can decompose several `VAR` variables
per run, each in its own section; this compiler requires exactly one)
plus a required `DECOMP;` statement (mirroring real SAS's requirement
that decomposition be explicitly requested); a `PERIOD=` PROC-statement
option gives the seasonal period length, defaulting to `12` (our own
default — real SAS instead derives the natural period from `INTERVAL=`,
which isn't implemented here). Prints "The TIMESERIES Procedure" with
the head of each recovered trend/seasonal/residual component, and an
optional `OUT=`/`OUTPUT OUT=` dataset gets `observed`/`trend`/
`seasonal`/`residual` columns (this compiler's own names, not real SAS
`OUTDECOMP=`'s precise per-component column layout) aligned to the
input rows, with `trend`/`residual` `NaN` at the series' edges (expected
`seasonal_decompose` behavior). Scope cuts: no `ID`/`INTERVAL=`
accumulation of irregular transaction-level data (real SAS TIMESERIES'
primary purpose) — only an already-regular series is supported; no
`CORR`/`SPECTRA`/`SEASON`/`TREND` statements inside PROC TIMESERIES (the
standalone `PROC SPECTRA` procedure is documented above); no `OUTDECOMP=`-precise
column layout (see above). Decomposition defaults to additive (the
simpler, more broadly-applicable choice), with a `MODEL=multiplicative`
PROC-statement option to switch to multiplicative decomposition),
`SPECTRA` (a focused, deterministic unwindowed periodogram for already
equally-spaced series: `DATA=` is optional and defaults to the most recently
created dataset; `OUT=` is optional and, when omitted, the procedure is
print-only; `P` adds `P_01`, `P_02`, ... periodogram columns and `COEF` adds
`COS_01`/`SIN_01`, ... Fourier coefficient columns; `ADJMEAN` and its alias
`CENTER` subtract each series mean before the transform and set the DC
periodogram to zero; `OBS=`/`FIRSTOBS=` and `DATA=(WHERE=...)` are applied
before the `VAR` series are transformed). `VAR` is required and must name
2..99 numeric series; `BY` (one or more grouping variables, in first-
appearance order) and `WHERE` are supported. Each group receives its own
`FREQ`/`PERIOD` grid and grids are concatenated, so groups may have
different lengths. `FREQ` is `2*pi*k/n` in radians per observation and
`PERIOD=2*pi/FREQ`, with the zero-frequency period missing. The estimator
is the direct SAS-style unwindowed `numpy.fft.rfft` calculation
`P=(n/2)*(a_k**2+b_k**2)`, with `a_k=2*real(rfft)/n` and
`b_k=-2*imag(rfft)/n`; no automatic smoothing or detrending is performed.
Constant series are valid, while missing, non-finite, non-numeric, or
too-short (fewer than two observations per group) series fail clearly.
The concise `The SPECTRA Procedure` report includes the observation count,
centering choice, and a bounded spectral preview; `OUT=` stores the full
deterministic grid. The v1 scope deliberately rejects `OUTPUT` statements,
`WEIGHTS`, `S`, `CROSS`, `A`, `K`, `PH`, `ALTW`, `WHITETEST`, unknown
options/statements, and `BY DESCENDING` instead of silently ignoring them.
See `examples/proc_spectra.sas` for a complete two-series example),
`ESM` (exponential smoothing forecasting via statsmodels
`ExponentialSmoothing` — a deliberate simplification of real SAS ESM's
richer `ID timevar INTERVAL=...;` / `FORECAST var / MODEL=...;` syntax
down to `VAR var;` naming exactly one already-regularly-spaced series to
forecast (required, same simplifying assumption `TIMESERIES` makes about
row-ordered, regularly-spaced input), a PROC-statement `LEAD=n` option
giving the forecast horizon (defaulting to `1` when omitted, real SAS
ESM's own default), and a PROC-statement `TREND=ADDITIVE` flag switching
from plain/simple exponential smoothing (the default — no trend, no
seasonality) to Holt's linear method (additive trend, still no
seasonality). Prints "The ESM Procedure" with the fitted smoothing
parameter(s) (`alpha`, plus `beta` when `TREND=ADDITIVE`) and the
in-sample SSE, then a Period/Forecast table for the `LEAD=` periods;
`OUT=` (a PROC-statement option, matching real SAS ESM's own `OUT=` name
— not a separate `OUTPUT OUT=` statement) gets those forecast rows with
columns `_TIMEID_` (sequential integers `1..LEAD`, mirroring `ARIMA`'s
own forecast-period convention — no real date extrapolation from an ID=
variable) and `Forecast` — this compiler's own column names, not real
SAS ESM's own `ACTUAL`/`PREDICT`/`ERROR`/`LOWER`/`UPPER` `OUT=` layout.
Scope cuts: no `ID`/`INTERVAL=` time-index statement, no `FORECAST`
statement (`VAR`/`LEAD=`/`TREND=` PROC-statement options stand in for
it, one series per run), and only 2 of real ESM's ~10 `MODEL=` types are
implemented (`SIMPLE` and, via `TREND=ADDITIVE`, something close to
`LINEAR`/`DOUBLE`) — no damped trend (`DAMPTREND`), no seasonal Holt-
Winters methods (`ADDWINTERS`/`MULTWINTERS`), no multiplicative trend,
and no confidence intervals on the forecast),
`PLS` (partial least squares regression via scikit-learn's
`PLSRegression` — structurally a regression method like `REG`, so the
shared `MODEL y = x1 x2 ...;` syntax is required, but its report/`OUT=`
shape mirrors `PRINCOMP`: `X`/`y` are standardized the same
sample-std (`ddof=1`) way `PRINCOMP`/`FACTOR` do before fitting — PLS is
sensitive to variable scaling, same rationale — and a `NFAC=n`
PROC-statement option picks the number of PLS components/factors,
defaulting to `min(2, len(x variables))` (our own simple default; real
SAS PLS instead defaults to a cross-validation-selected number of
factors, which is out of scope here). Prints "The PLS Procedure" with
an "X Loadings" table (`PLSRegression.x_weights_`, one row per predictor,
one column per component, reusing `PRINCOMP`'s Eigenvectors print
styling) and the training-data R-Square of predicted vs. actual `y`
(`sklearn.metrics.r2_score`), in the spirit of how `REG` reports R².
`OUTPUT OUT=`/`OUT=` (same dual-form handling as `PRINCOMP`) gets the
fit-subset rows (missing `y`/`x` values dropped) augmented with a
`Predicted` column (the fitted response) and 1-based `Factor1..FactorN`
score columns — documented naming choices of ours, not an attempt to
reproduce SAS PLS's own `OUTPUT` statement column names), and
`NLIN` (nonlinear least-squares regression against an arbitrary
user-specified expression — unlike every other `MODEL`-using PROC here,
`NLIN`'s `MODEL y = <expr>;` right-hand side is a genuine algebraic
expression, not a flat predictor list, e.g. `model y = b0 * exp(b1 *
x);` or `model y = b0 / (1 + exp(-b1 * (x - b2)));`; it's parsed with
this codebase's own DATA-step expression parser/codegen and reuses the
exact same operator/function-call support (`EXP`, `LOG`, `**`, ...)
every other SAS expression already gets, rather than a second
hand-rolled expression evaluator. `PARMS name1=start1 name2=start2
...;` is required and declares the parameters to estimate with their
starting values; every other variable name found in the `MODEL`
expression is treated as an x-variable pulled from the data. Fits via
`scipy.optimize.curve_fit` and prints a parameter-estimate table
(estimate + approximate standard error) plus a residual-sum-of-squares/
R-square summary line. Scope cut: no `OUTPUT OUT=` (real NLIN's OUTPUT
statement has many derivative-/confidence-interval-related keywords out
of scope here) — `NLIN` is print-only, like `TTEST`/`ANOVA`/`CLUSTER`),
and `MULTTEST` (multiple-testing p-value adjustment via statsmodels
`multipletests` — a large scope cut from real SAS MULTTEST, whose
primary design *computes* raw p-values itself from a `TEST`/`CLASS`
design via permutation/bootstrap resampling, bump-hunting, bio-assay-
specific tests, and the like; none of that is implemented. Instead this
implements MULTTEST's own other common practical use in real SAS:
adjusting raw p-values that were already computed elsewhere. `PDATA=`
(real SAS MULTTEST's own option name for a p-value input dataset) and
this compiler's usual `DATA=` are accepted as synonyms — whichever is
given resolves the input dataset the normal `DATA=`/last-dataset way.
`VAR var1 var2 ...;` is required and names one or more numeric columns
of raw p-values; each named column is treated as its own independent
family of tests (its non-missing values, in row order, are that
family's raw p-values), adjusted and reported in its own "Variable:"
section — real SAS MULTTEST likewise treats each `VAR` p-value variable
separately. Bare PROC-statement option keywords `BONFERRONI`, `SIDAK`,
`HOLM`, `HOCHBERG`, and `FDR` (matching real SAS MULTTEST's own option
names, where `FDR` is Benjamini-Hochberg) select which adjustment
method(s) to compute and print. They map to statsmodels'
`multipletests` methods `bonferroni`, `sidak`, `holm`,
`simes-hochberg` (the standard Hochberg step-up procedure), and
`fdr_bh`, respectively. Giving no method keyword preserves the original
compiler default and reports only `BONFERRONI`, `HOLM`, and `FDR`; the
new methods are opt-in. When several methods are requested, both the
printed columns and `OUT=` columns use the fixed canonical order
`bonferroni`, `sidak`, `holm`, `hochberg`, `fdr`, independent of the
order in which options appeared in source. Scope cuts: SAS's other
adjustment, combination, adaptive, and resampling methods (including
`STEPSID`, `HOMMEL`, `BOOTSTRAP`, and `PERMUTATION`) are not implemented;
unsupported methods/options and raw-test `TEST`/`CLASS`/`STRATA` statements
raise clear compile errors instead of being silently ignored. Prints "The
MULTTEST Procedure" with a Raw p-value column plus one column per requested
method for each `VAR` variable's section; an optional `OUT=` dataset holds
the same information long-form — one row per (variable, test) pair, with
columns `_VAR_`, `_TEST_` (1-based position within its own `VAR` column),
`raw_p`, and one column per requested method
(`bonferroni`/`sidak`/`holm`/`hochberg`/`fdr`) — this compiler's own OUT=
column layout, not an attempt to reproduce real SAS MULTTEST's own OUT=
dataset columns), and `POWER` (statistical power / sample-size analysis, with no `DATA=`
input at all -- it takes a single analysis statement whose options are
literal numbers, exactly one of which is given as SAS's own missing-value
`.` marking the quantity to solve for. Only two of real SAS POWER's
dozen-plus analysis statements are implemented: `TWOSAMPLEMEANS` (two-
sample t-test power/sample-size via `statsmodels.stats.power.TTestIndPower`
-- `MEANDIFF=`, `STDDEV=`, `NPERGROUP=`, `POWER=`, optional `ALPHA=`
(default 0.05) and `SIDES=` (1 or 2, default 2), with exactly one of
`NPERGROUP=`/`POWER=` given as `.`) and `ONESAMPLEMEANS` (one-sample
t-test power/sample-size via `statsmodels.stats.power.TTestPower`, same
option shape with `NTOTAL=` in place of `NPERGROUP=`; `MEANDIFF=` here is
the difference between the hypothesized mean and the null value -- real
SAS's own ONESAMPLEMEANS instead accepts a `MEAN=`/`NULLMEAN=` pair, not
supported here). `SIDES=1`/`SIDES=2` map to a one-sided
(`alternative='larger'`) vs. two-sided t-test. Solving for a sample size
rounds up to the next whole subject, matching real SAS's own rounding.
Prints "The POWER Procedure" naming which analysis ran and a small table
of every given input plus the solved value; `OUT=` (read as a PROC POWER
*statement*-level option here, unlike real SAS which allows it on the
analysis statement itself) writes a one-row dataset with the same inputs
and solved value as columns. Scope cuts: only `TWOSAMPLEMEANS`/
`ONESAMPLEMEANS` are implemented -- real SAS POWER's `ONESAMPLEFREQ`/
`TWOSAMPLEFREQ`/`PAIREDMEANS`/`ONEWAYANOVA`/`MULTREG`/`LOGISTIC`/survival-
analysis statements all raise a clear compile error naming the
unsupported statement; no `PLOT` statement (power curves); no
multiple-scenario grids -- real POWER lets several of an option's values
be given at once to produce a power-curve table, only single scalar
values per option are supported here).
`LOESS` (local regression smoothing via statsmodels'
`smoothers_lowess.lowess` — structurally closest to `REG` (`MODEL y = x;`
is required and parsed via the same `_parse_model_stmt` machinery, and
`OUTPUT OUT= P=/R=` reuses `REG`'s own `OUTPUT OUT=` support), but scoped
to exactly one numeric predictor — real SAS LOESS does support
multivariate local regression via more than one `MODEL` predictor, but
that's a deliberate scope cut here, and naming more than one predictor
raises a clear compile error. A `SMOOTH=` PROC-statement option (real SAS
LOESS's own name for its local smoothing-window-fraction tuning
parameter) maps directly onto `lowess`'s own `frac` parameter — a float
strictly between 0 and 1; omitted, it defaults to `0.3`, statsmodels' own
`lowess` default — real SAS LOESS instead defaults to an automatic
AICC-/GCV-selected smoothing parameter, which is out of scope here.
Prints "The LOESS Procedure", the smoothing parameter used, and a
training-data R-Square of the fitted (smoothed) values against the
actual `y` values (`sklearn.metrics.r2_score`), in the spirit of how
`PLS` reports its own R-Square — this compiler's own simple fit-quality
summary, not an attempt to reproduce real SAS LOESS's own richer
ANOVA-style lack-of-fit table. `OUTPUT OUT= P=` (fitted/smoothed values)
and `R=` (`y` minus fitted, computed directly — real SAS LOESS's own
OUTPUT statement doesn't actually have an `R=` keyword; its keywords are
`P=`/`L95=`/`U95=`/etc., but a residual is a residual) mirror `REG`'s own
`OUTPUT OUT=` support. Scope cuts: a single numeric predictor only (no
multivariate local regression); `SMOOTH=` is a fixed, user-supplied
fraction — no automatic AICC-/GCV-based smoothing-parameter selection; no
confidence bands / `CLM`/`CLI` interval output; and no `DEGREE=`
local-polynomial-degree option — `lowess` always fits a local linear
(degree 1) regression, matching real SAS LOESS's own default `DEGREE=1`
but not exposing the `DEGREE=2` local-quadratic alternative), and
`FACTEX` (two-level factorial experimental design generation — like
`SURVEYSELECT`, it has no `DATA=` input at all; it *generates* a dataset
from scratch rather than reading one. `FACTORS f1 f2 ...;` (required)
names two or more factor variables; `NLEV=2` — the only level count
supported, real SAS FACTEX's arbitrary-level-count `NLEV=` is out of
scope — may be given after a `/` on the `FACTORS` statement, or omitted
entirely since 2 is also its default; any other `NLEV=` value is a
compile error naming it. `SIZE DESIGN=n;` is optional; omitted (or `n`
equal to `2**k` for `k` factors) requests the full factorial — every
`+1`/`-1` combination across all factors, via
`itertools.product([-1, 1], repeat=k)`, `2**k` runs. The only supported
fractional design is the classic half-fraction (`n == 2**(k-1)`): the
full factorial written in the first `k-1` factors, with the last
factor's levels set to the elementwise product of all the others (e.g.
for three factors A/B/C, the full `2**2` design in A and B with
`C = A*B`) — the standard textbook Resolution-max half-fraction
generator, not something specific to SAS. Any other requested `SIZE
DESIGN=n` is a compile error naming both the requested size and what's
supported, since it's a purely syntactic, data-independent mismatch.
Prints "The FACTEX Procedure", the factor count, the number of design
points, and the `+1`/`-1` coded design matrix itself; a half-fraction
also prints "Half-fraction (generator: last factor = product of all
others)" in place of a computed Resolution number — an explicit scope
cut, since claiming a specific Resolution would require the full
generalized aliasing-structure analysis real SAS FACTEX does, which
isn't implemented. `OUTPUT OUT=ds;` returns the design as a dataset (one
row per run, one `+1`/`-1` coded column per factor); like `NLIN`/`TTEST`/
`ANOVA`, it's optional and `FACTEX` is print-only without it, though in
practice it's needed for the generated design to be usable anywhere else
in the compiled program. Scope cuts: only two-level (`NLEV=2`) designs;
only the full factorial or the single half-fraction are supported — real
SAS FACTEX's much richer fractional-factorial catalog (quarter-fractions,
arbitrary confounding schemes, Plackett-Burman designs, `BLOCKS=`,
`CONFOUND=`, `ALIASING`/`EXAMINE` statements for design diagnostics) is
out of scope; and coded `+1`/`-1` levels only — no `EXAMINE` statement to
map coded levels back to actual factor values), and
`ANOM` (Analysis of Means: a one-way `CLASS groupvar; VAR var;`
comparison — both required, exactly one variable each, at least 2
non-missing groups — of each group's mean against the grand mean. Real
SAS ANOM's default decision limits are based on the exact critical value
of the studentized maximum modulus distribution, keyed on the number of
groups, the error degrees of freedom, and `ALPHA=` — reproducing that
exact table/algorithm is out of scope here. Instead a well-known,
clearly-documented **conservative approximation** is used: a
Bonferroni-corrected t-based decision limit, reusing the same one-way
ANOVA SS/DF/MS decomposition `ANOVA`/`VARCOMP` already use for the pooled
within-group standard deviation `s_pooled = sqrt(MSE)`, then for each
group `i` with `n_i` observations, `UDL_i`/`LDL_i` = grand mean ±
`t_crit(ALPHA/(2k), df_error) * s_pooled * sqrt((k-1)/(k*n_i))` — the
`ALPHA/(2k)` term is the Bonferroni correction across the `k`
simultaneous group-mean comparisons, a standard, legitimate, but
conservative (slightly wider-than-exact) substitute for the true ANOM
studentized-maximum-modulus critical value. `ALPHA=` defaults to `0.05`
(real SAS ANOM's own default). Because `n_i` can vary by group,
`UDL_i`/`LDL_i` are computed and drawn per group rather than as one
constant band. Prints "The ANOM Procedure" (group count, grand mean,
pooled standard deviation, `ALPHA=`, and a per-group N/Mean/LDL/UDL/flag
table, with an explicit NOTE calling out the Bonferroni-t approximation)
and renders a single PNG chart — each group's mean plotted by group in
first-appearance order, a grand-mean centerline, per-group UDL/LDL step
lines, out-of-limits group means marked in red — via an `OUT="path.png"`
PROC-statement option (same convention `SGPLOT` uses), defaulting to an
auto-numbered `anom_N.png` when omitted. Scope cuts: only this single
CLASS/single VAR one-way means comparison is supported — real SAS ANOM's
other chart types, e.g. for proportions/counts, are out of scope; no
`OUT=` dataset of per-group statistics (`OUT=` here names the PNG file,
like `SGPLOT`, not a data table) — `ANOM` is chart-/print-only, like
`TTEST`/`ANOVA`/`CLUSTER`).
`MODEL y = x1 x2
...;` is the shared syntax for `REG`, `LOGISTIC`, `GLM`, `ANOVA`,
`GENMOD`, `GEE`, `GLIMMIX`, `PANEL`/`TSCSREG`, `ROBUSTREG`, `QUANTREG`, `COUNTREG`, `TOBIT`, `LIFEREG`, `CATMOD`, `MIXED`, `HPMIXED`, `PLS`,
`GLMSELECT`, `GAM`, `RSREG`, `HPSPLIT`, `HPNEURAL`, and `LOESS` (scoped to a
single predictor for `LOESS` only; `NLIN`
uses its own `MODEL y = <expr>;` shape, described above, not this shared
one; `FACTEX` uses neither, described above), and
`KDE` (univariate kernel density estimation via scipy's `gaussian_kde` —
`VAR var;` names exactly one numeric variable; real SAS KDE's `BIVAR`
statement for two-variable joint density estimation is out of scope
here, so a VAR statement naming anything other than exactly one variable
raises a clear compile error. Bandwidth uses scipy's own default
(Scott's rule) only — real SAS KDE's `METHOD=`/`BWM=`/`SJPI`
bandwidth-tuning options are not implemented, there are no tuning knobs
here. The fitted density is evaluated over an evenly spaced 401-point
grid spanning the variable's observed min..max, matching roughly real
SAS KDE's own default `GRIDSIZE=401`. Prints "The KDE Procedure" with a
short summary — N observations used, the bandwidth scipy chose, and the
min/max/mean of the fitted density grid — rather than dumping all 401
rows to the console; the full `Value`/`Density` grid (this compiler's own
column names) is available via a PROC-statement `OUT=result` option,
real SAS KDE's own `OUT=` option shape — unlike `PRINCOMP`/`PLS`, real
KDE has no `OUTPUT OUT=` statement, so there's no dual form to support
here). `MIANALYZE` (combining multiple-imputation analysis results via
Rubin's rules) is a genuinely different shape of PROC from everything
above: `DATA=` does not hold individual observations to fit a model on
-- each row is one imputation's already-fit results (e.g. one row per
`PROC REG` fit on each of `m` multiply-imputed copies of a dataset),
wide-format: `MODELEFFECTS var1 var2 ...;` names the point-estimate
columns and a parallel `STDERR se1 se2 ...;` names the corresponding
standard-error columns, in the same order (an unequal count between the
two statements is a compile error). For each named parameter, the `m`
rows are pooled via Rubin's rules -- pooled estimate `Q-bar =
mean(estimates)`, within-imputation variance `U-bar = mean(stderr **
2)`, between-imputation variance `B = var(estimates, ddof=1)`, total
variance `T = U-bar + (1 + 1/m) * B`, pooled standard error `sqrt(T)`,
degrees of freedom `(m - 1) * (1 + U-bar / ((1 + 1/m) * B)) ** 2`, a
t-based 95% confidence interval (via this codebase's own `t_crit`
helper, the same one `MEANS`'/`SURVEYMEANS`'s `LCLM`/`UCLM` use), and
the Fraction of Missing Information `(1 + 1/m) * B / T` -- and prints
"The MIANALYZE Procedure" with a "Parameter Estimates" table (one row
per parameter: Estimate, Std Error, DF, 95% LCLMean/UCLMean, FMI).
`OUT=` gets that same per-parameter table. Scope cuts: only this
wide-format `MODELEFFECTS`/`STDERR` column-pair input form is supported
-- real SAS MIANALYZE's `COVB` (covariance-matrix) input and direct
combination of raw multiply-imputed datasets are out of scope, and there
are no missing-data-pattern diagnostics; the degrees-of-freedom formula
above is the classic ("old") Rubin's rules formula, not SAS MIANALYZE's
own default small-sample-adjusted degrees of freedom.

**PROC CAPABILITY** (process capability analysis — a quality-control
sibling to `UNIVARIATE`, like `SHEWHART` but without subgroup charting):
`VAR var;` names the single numeric variable to analyze (required), and
`SPEC LSL=lo USL=hi;` gives its lower/upper specification (tolerance)
limits — at least one of `LSL=`/`USL=` is required, but a one-sided spec
(only one of the two) is valid, matching real SAS CAPABILITY. Prints
"The CAPABILITY Procedure" with a Basic Statistics section (N/Mean/Std
Dev, sample std with `ddof=1`), a Specification Limits section (whichever
of LSL/USL were given), and a Capability Indices section reporting the
classic Normal-distribution capability indices — `Cp = (USL - LSL) / (6 *
sigma)` (both limits required; printed as `.`/"not applicable" otherwise,
matching real SAS CAPABILITY's own convention of printing a missing
value rather than erroring) and `Cpk = min((USL - mean) / (3 * sigma),
(mean - LSL) / (3 * sigma))` using whichever limit(s) are given — plus an
estimated Normal-distribution percent-out-of-spec figure (via
`scipy.stats.norm.cdf`, one-sided when only one limit is given). An
optional `OUTPUT OUT=` (same statement shape as `UNIVARIATE`'s own)
gets a one-row dataset with `n`/`mean`/`std`/`lsl`/`usl`/`cp`/`cpk`/`pp`/
`ppk`/`pct_out_of_spec` columns (this compiler's own column names, not
an attempt to reproduce real SAS CAPABILITY's own OUTPUT-statement
keyword=name mapping). Scope cuts: Normal-distribution capability only
— real SAS CAPABILITY can also fit and report capability against other
distributions via `HISTOGRAM / WEIBULL(...)` etc., out of scope here;
**`Pp`/`Ppk` are numerically identical to `Cp`/`Cpk` here** — real SAS
CAPABILITY reports `Pp`/`Ppk` ("overall" capability, from the overall
sample std) as numerically distinct from `Cp`/`Cpk` ("potential"
capability, from a short-term/within-subgroup sigma estimate) when
subgrouped data is available; this implementation has no subgrouping
input (unlike `SHEWHART`'s own `XRCHART var*subgroup;`), so both pairs
are computed from the same overall sample standard deviation — a
documented, honest scope cut rather than a silently-wrong distinct
calculation; and no `HISTOGRAM`/`PPPLOT`/`QQPLOT`/`CDFPLOT` output, no
goodness-of-fit tests.

**Real databases:** `LIBNAME libref "path/to/file.db";` connects a
libref to an actual SQLite database file, `LIBNAME libref
"path/to/dir/";` to a directory (where `libref.table` resolves to
`table.sas7bdat` or `table.csv` inside it), or `LIBNAME libref
"postgresql://user:pass@host/db";` (any SQLAlchemy URL) to a real
server. `SET libref.table;` / `MERGE libref.table ...;` reads real rows
from it; `DATA libref.table; ... run;` writes the result back to a real
table (`if_exists="replace"`); and `PROC SQL` transparently `ATTACH`es
any SQLite libref into its duckdb session, so `SELECT ... FROM
libref.table` in a query — including one that joins a real database
table against an in-memory SAS dataset — works natively without any
extra sync step. Non-SQLite URLs (Postgres/MySQL/etc) can't be
`ATTACH`ed directly, so `PROC SQL` instead scans the query text for
`libref.table` references and stages each one as a duckdb view (via
SQLAlchemy through `db_read_table`) before running the query — this
works the same as the SQLite case from the query author's point of
view, just via a different mechanism under the hood. `LIBNAME libref
CLEAR;` unassigns it.

**Formats:** a `FORMAT` statement's assignments are tracked per dataset
(and propagate through `PROC SORT`), and `PROC PRINT` renders formatted
columns accordingly; `PUT(value, format.)` applies a format inline, with the
format written either quoted (`'comma9.2'`) or bare (`comma9.2`, or `9.2` for
a width-only format). A third argument is an error rather than being dropped.
The
built-in format families are `COMMAw.d`, `DOLLARw.d`, `PERCENTw.d`,
`Zw.d`, `BESTw.d`, `$w.`/`$CHARw.`, and the date formats `DATE9.`,
`MMDDYYw.`, `YYMMDDw.`, `DDMMYYw.`, `WORDDATE.`. On top of those,
`PROC FORMAT` user-defined value lists are supported — numeric ranges
(`low-17`, `65-high`, `OTHER`) and character value maps
(`value $gender "M"="Male" ... other="Unknown";`) — referenced the same
way via `FORMAT var fmtname.` or `PUT(var, fmtname.)`.

**ODS:** `ODS HTML FILE="report.html"; ... ODS HTML CLOSE;`,
`ODS RTF FILE="report.rtf"; ... ODS RTF CLOSE;`, and
`ODS PDF FILE="report.pdf"; ... ODS PDF CLOSE;` redirect everything any
PROC step would otherwise print (between the open/close pair) into a
report file instead of the console — this works for every PROC
automatically, via stdout redirection, not by special-casing each one.
HTML, RTF and PDF each track their own open/closed state independently,
so any combination can be open at once (each capturing the same
printed output into its own file); closing one leaves the others open.
HTML output detects blocks of `to_string()`-style whitespace-aligned
tabular text and renders them as real `<table>`/`<tr>`/`<td>` markup
with light CSS borders/padding, falling back to a plain `<pre>` block
for narrow output or anything that doesn't parse as a table. RTF and
PDF output use the same table-detection heuristic as HTML: table-shaped
chunks render as real structured tables — `\trowd`/`\cellx`/`\intbl`/
`\row` markup with a bold header row for RTF, a `reportlab` `Table`
flowable with a light grid and shaded header row for PDF — and
everything else falls back to monospace text (`\par`-separated
paragraphs for RTF, preformatted text for PDF, built into a PDF via
`SimpleDocTemplate`). Other ODS destinations/statements (`LISTING`,
`SELECT`/`EXCLUDE`, `_ALL_`, ...) are parsed and safely ignored rather
than raising an error.

## Known limitations

These are deliberate scope cuts, not oversights — real SAS is enormous:

- **PDV typing**: a `SET`/`MERGE`/`UPDATE` source column's real dtype
  (checked live against the actual source DataFrame at run time, not
  guessed) now decides whether that name defaults to blank instead of
  numeric-missing before it's ever assigned — closing the common case
  where a `MERGE`/`UPDATE` source is absent for the first BY-group
  processed. An explicit static declaration (`LENGTH`/`ARRAY` numeric)
  still wins if it conflicts with the dtype guess. What's left
  heuristic-only: a variable with **no** SET/MERGE/UPDATE source and
  **no** static evidence either way (only ever produced by computation
  inside the step) still relies on finding a string-literal or
  char-returning-function assignment somewhere in the step; one that's
  read before being set on every code path it could reach can still
  come back missing-numeric instead of blank.
- **MERGE** handles one-to-one and one-to-many BY-merges correctly.
  When *more than one* input dataset has multiple rows for the same BY
  value (many-to-many merges, which SAS itself discourages as
  order-dependent), an exhausted dataset's last row is held rather than
  cleared for the remaining iterations — matching SAS's actual
  "unrefreshed variables keep their prior value" behavior for the common
  case, though it is not a guarantee for every many-to-many pairing.
- **`CALL SYMPUT`/`CALL SYMPUTX`** write into the current generated
  program's runtime macro session, which is shared with `CALL EXECUTE`
  and `CALL SYMGET`.  A later queued snippet is macro-expanded only when
  it is drained, so it can use a value set by an earlier runtime call and
  can define/use macros for subsequent queued snippets.  The main source
  is still macro-expanded as one complete pass before its DATA steps run;
  this bounded runtime session does **not** make a source-level `%IF` or
  `%DO` react to a value that an earlier DATA step sets at runtime.
- **`CALL EXECUTE`** re-runs the full macro-expand + parse + codegen
  pipeline on every queued snippet at runtime, so it is not free the way
  real SAS's more integrated execution is -- fine for the typical
  "one small block per driver-dataset row" idiom, but not meant for
  queuing thousands of snippets in a tight loop. Queued text is compiled
  as plain SAS source in the program's session and may establish macro
  definitions for later queued text, but the session is bounded to one
  independently compiled program execution; separately compiled programs
  do not share macro variables, macro definitions, or pending execute
  text.
- The **HASH object** covers single- or multi-key lookups built from a
  `DATASET:` or grown via `.ADD()`, `MULTIDATA:'Y'` (multiple data rows
  per key), sequential `.FIRST()`/`.NEXT()`/`.PREV()`/`.LAST()` walks,
  a companion hash iterator object (`DECLARE HITER hi("h")`), and
  `.OUTPUT(DATASET: "name")` (must be a standalone statement, not
  assigned to a variable).
- `SET` nested inside `IF`/`DO` supports a single dataset with sequential
  cursor reads, `POINT=` random access, or `KEY=` keyed lookup, plus
  `NOBS=`/`END=`; other statements (`MERGE`/`UPDATE`/`WHERE`/`INPUT`/
  `INFILE`/`DATALINES`) stay top-level-only (`FILE` is the exception --
  see below, it's a real per-statement effect and may appear nested inside
  `IF`/`DO`). `SET ... KEY=` doesn't
  use a real SAS index (there's no persistent index infrastructure here):
  the lookup key is inferred as whichever columns of the KEY= dataset are
  also present in the DATA step's own current source row (the `/UNIQUE`
  modifier is accepted and ignored, since a plain lookup is already
  single-match). A miss sets `_IORC_` to a fixed nonzero sentinel (`1`;
  this doesn't match any particular real SAS return-code constant — only
  the zero/nonzero found/not-found distinction is meaningful here) and
  leaves the KEY= dataset's variables at their prior PDV values, matching
  SAS's "unrefreshed variables keep their prior value" behavior.
- **INFILE** supports list input as well as column/pointer-controlled
  ("formatted") input: absolute (`@n`) and relative (`+n`) column pointers,
  `/` to hold the record across the next physical line, `#n` to jump the
  line pointer directly to the nth physical line of the current record,
  `var start-end` (numeric) / `var $ start-end` (character) column ranges,
  and width informats (`var w.` / `var $w.`, with an accepted `.d` decimal
  suffix that applies implied-decimal scaling when the field text has no
  literal `.`), plus a small set of named informats: `DATE9.` (and other
  `DATEw.` widths -- the day/MMM/year text is parsed regardless of the
  declared width), `MMDDYYw.`, `YYMMDDw.`, `COMMAw.d`, and `DOLLARw.d`
  (`COMMA`/`DOLLAR` strip `,`/`$`/whitespace before converting to a
  number). `DATE9.`/`MMDDYYw.`/`YYMMDDw.` tolerate `-`/`/` separators
  between date parts as well as none (`01JAN2020`, `01-JAN-2020`,
  `01/15/2020`, `20200115`) and convert into the same SAS date serial a
  `'ddMONyyyy'd` date literal would produce. A 2-digit year is windowed
  with a pivot at 26 (`00`-`25` -> `20xx`, `26`-`99` -> `19xx`), matching
  the date-literal parser's convention elsewhere in this codebase. Any
  other named informat (e.g. `TIME8.`, `DATETIMEw.`, custom informats)
  falls back to plain numeric parsing (`float(text)`, else missing) rather
  than being recognized -- an explicit scope cut. A bare `#n` leaves the
  column pointer wherever it was (matching real SAS -- only `/` and a
  fresh INPUT statement reset it to column 1). One file per DATA step;
  short lines are padded MISSOVER-style (no FLOWOVER); no `@`
  trailing-column-pointer line hold. **FILE** is a real
  runtime statement, matching SAS: it switches the current `PUT`
  destination at the point it executes, so a DATA step can write to
  several output files -- every `PUT` after a `FILE` statement (until the
  next one executes, following normal `IF`/`DO` control flow) writes to
  that fileref, and `PUT` before any `FILE` has run (or after `FILE
  LOG`/`PRINT`) writes to stdout. A path is opened lazily on first use and
  kept open even if its `FILE` statement re-executes (e.g. inside a loop),
  so re-running the same `FILE "x"` does not truncate or reopen it; `MOD`
  only controls that first open (append vs. truncate). Not supported: a
  dynamic fileref computed at runtime (e.g. a `FILE` target read from a
  variable) -- the path in a `FILE` statement must be a literal string.
- A `LIBNAME`-backed table can be read via `SET`/`MERGE`/a
  DATA step's own output list, any PROC's `DATA=`/`OUT=`, `PROC APPEND`,
  `PROC IMPORT`, `PROC EXPORT`, and `PROC SQL` (SQLite files are `ATTACH`ed
  into duckdb; directories are exposed as `libref.table` views; server-URL
  libraries have their referenced `libref.table`s staged as views).
- Formats affect display (`PROC PRINT`, `PUT()`) but not the underlying
  stored value.
- **ODS** table detection is heuristic (whitespace-aligned columns with
  a consistent field count across the first couple of lines); output
  that doesn't match that shape renders as `<pre>`/monospace narrative
  text (RTF/PDF: preformatted text) instead of a table even if a human
  would call it tabular. Re-opening the *same* destination while it's
  already open closes and writes the
  previous one first rather than erroring or interleaving (HTML, RTF
  and PDF are independent destinations and can all be open at the same
  time).
- The following PROC names are not implemented and raise a clear
  `NotImplementedError` naming the missing PROC, rather than silently doing
  nothing: `CALIS`, `SGMAP`, `TEMPLATE`,
  `DOCUMENT`, `METADATA`, `DS2`, `LUA`, `GROOVY`, `MCMC`, `BCHOICE`,
  `ICPHREG`, `ADAPTIVEREG`, `TRANSREG`, `PRINQUAL`, `SIMLIN`,
  `SIMSYSTEM`, `SSM`, `X12`, `X13`, `GEOCODE`, `MAPIMPORT`, `TREE`,
  `GANNO`, and the `G*` legacy graphics family
  members beyond `GPLOT`/`GCHART`/`PLOT` (`GCONTOUR`, `GMAP`, `G3D`, ...),
  plus windowing/interactive (`DISPLAY`, `PMENU`, `FSVIEW`, ...) and
  server-backed (`METADATA`, `INFOMAPS`, ...) procedures. The procedures
  listed earlier in this section have focused implementations with explicit
  scope cuts documented beside them.
- **PROC VAR** is a deliberately small metadata viewer rather than a full
  SAS descriptor database. For example:

  ```sas
  proc var data=work.people noprint;
    label age = "Age in years";
    format age comma8.1;
    output out=work.people_meta;
  run;
  ```

  `OUTPUT OUT=` produces exactly one row per input column, in the stored
  column order, with `position`, `name`, `type`, `length`, `label`, and
  `format`. Existing `_FMT`/`_LBL` metadata is retained when a statement is
  omitted; `LABEL`/`FORMAT` statements are report-local overrides. The runtime
  has no persistent SAS variable-length or informat registry, so `LENGTH` and
  `INFORMAT` are rejected explicitly. Character `length` is an observed-width
  estimate, not a claim to recover a declared descriptor length. Unknown
  statements/options, duplicate metadata names, missing `DATA=`, and malformed
  statements fail with a PROC VAR diagnostic instead of being ignored.
- **PROC FTEST** is intentionally limited to one-sample variance tests and
  independent two-sample tests with exactly one CLASS variable and two
  observed levels. It uses the unbiased (`ddof=1`) sample variance,
  reports both the upper-tail and two-sided F p-values, and supports only
  `VAR`, one optional `CLASS`, `WHERE`/`OBS=`/`FIRSTOBS=`, `H0=`, `ALPHA=`,
  and result `OUTPUT OUT=`/`OUT=`. Paired/BY/FREQ/WEIGHT/MODEL designs,
  one-sided alternatives, robust variance estimators, and other real SAS
  F-test options are rejected explicitly rather than approximated.
- **PROC GEE** is intentionally limited to a single explicit
  `REPEATED SUBJECT=` identity declared in `CLASS`, plain numeric model
  variables, Normal/Identity or 0/1 Binomial/Logit-Probit-CLogLog responses,
  and Independent/Exchangeable/AR(1) working correlations. The default is
  Independent, matching SAS. Complete-case deletion is joint across response,
  predictors, and subject; `WITHIN=` profile reordering, categorical effects,
  event/trial data, alternative families, offsets, scale/link controls, weights,
  BY/FREQ, additional correlation structures, and SAS's model-based-standard-
  error/report-table options are rejected explicitly. `OUTPUT OUT=` is this
  compiler's documented fitted-value/residual extension, not a claim that the
  SAS GEE statement grammar itself universally supports it.
- **PROC CATALOG** is intentionally scoped to the compiler's live WORK
  dataset registry: `CATALOG=WORK`/`WORK.FORMATS` (and the `CAT=`/`C=`
  aliases) lists entries with `CONTENTS`; the PROC-level (and
  `DELETE`/`CHANGE`) `ENTRYTYPE=`/`ET=` option accepts only `DATASET`.
  It can write that listing with `CONTENTS OUT=` and supports `DELETE` and
  `CHANGE` (with `RENAME` as a spelling alias) for current WORK datasets,
  including their per-dataset format and label metadata. Missing names and
  rename collisions fail clearly. This is not a persistent SAS catalog
  implementation: catalogs other than WORK, non-dataset entries such as
  formats/macros/modules,
  `COPY`/`EXCHANGE`/`MODIFY`/`SELECT`/`SAVE`, `KILL`/`FORCE`, and
  `CONTENTS FILE=` are rejected explicitly rather than ignored.
- **PROC COMPARE** supports `BY` (a separate report per BY-group),
  `CRITERION=` (a numeric fuzzy-equality tolerance), and `TRANSFORM`
  (applies `LOG`/`SQRT`/`EXP`/`ABS` to named variables in both BASE and
  COMPARE before comparing — no argument forms like `LOG(var+1)` and no
  per-variable functions within one `TRANSFORM` statement). `ID`
  alignment matches repeated key values pairwise in encounter order
  (1st BASE row for a key vs. 1st COMPARE row for that key, 2nd vs.
  2nd, ...), with any extra occurrences on one side reported as
  unmatched.
- **PROC FCMP** functions support scalar numeric/character parameters,
  assignment, `IF`/`THEN`/`ELSE`, and `RETURN(expr)` in their bodies (the
  same DATA-step statement grammar, minus anything dataset-shaped like
  `SET`); there's no `OUTLIB=`-backed persistent package dataset (a
  defined function is simply callable from any later step in the same
  compiled program, `OPTIONS CMPLIB=` is accepted but not required), and
  no `PROC PROTO`/external C-function calls. **`ARRAY` parameters** are
  supported for the common 1-D numeric case only -- declare them
  `FUNCTION name(arr[*], ...)` (or `{*}`), index with `arr{i}`/`arr[i]`,
  and `DIM(arr)` returns the element count; there's no `$` character
  array parameter, no fixed-size (`arr[10]`) or multi-dimensional array
  parameter, and no `HBOUND`/`LBOUND` on one (bounds aren't tracked for
  a plain parameter). At the call site the argument must be a bare
  name of an `ARRAY` currently declared in the calling DATA step. The
  array is passed **by value**: its current element values are copied
  into a fresh list when the function is called, so assignments to
  `arr{i}` inside the function body do not propagate back to the
  caller's SAS array once the call returns. `CALL` to any `PROC FCMP`
  routine (`FUNCTION` or `SUBROUTINE`) now actually runs it -- this is
  a bug fix: it used to be a silent no-op, generating a `pass` and
  discarding the call entirely, regardless of whether the routine had
  side effects. **`OUTARGS`** gives scalar (non-`ARRAY`) parameters
  pass-by-reference, real-SAS style: `OUTARGS name1, name2, ...;` must
  be the routine body's first statement, naming one or more of the
  routine's own scalar parameters; at the call site the corresponding
  argument must be a bare variable name (mirroring the `ARRAY`
  call-site requirement above), which is updated with the routine's
  value for that parameter after the call returns. A routine with
  `OUTARGS` can only be invoked via `CALL name(...)`, not used as a
  value-returning expression (matching real SAS). There's no general
  pass-by-reference support beyond this -- `ARRAY` parameters stay
  by-value as described above, and `OUTARGS` itself is scalar-only.
- **Multi-dimensional ARRAYs** are stored flat in row-major order and
  tested through 3 dimensions (`array c{2,2,2} ...;`); there is no
  declared cap, but going much higher than that is unverified. Both a
  single flat, comma/space-separated initializer list
  (`array g{2,3} g1-g6 (1 2 3 4 5 6)`) and real SAS's nested
  per-row `(1,2,3) (4,5,6)` initializer grouping are supported and
  flatten to the same row-major values.
  `HBOUND`/`LBOUND` on a multi-dim array require an explicit dimension
  number (`HBOUND(grid, 1)`); calling them with just the array name
  raises a clear error instead of guessing which dimension was meant.

## Tests

```
pip install -e ".[dev]"
pytest tests/
```

The suite is mostly written as differential "oracle" tests: rather than
asserting recorded output, a second implementation of the same rule is written
in the test and the two answers are compared, so a helper cannot be wrong and
self-consistent at the same time.

- `tests/test_semantic_oracles.py` — shared runtime semantics: blank-padded
  character comparison, missing-value ordering, `BY` first/last, the date
  interval functions, and the character functions' contract for a missing.
- `tests/test_statistics_oracles.py` — the statistics layer, against
  numpy/scipy and the textbook formulas, concentrating on where SAS departs
  from numpy's defaults (the sample `STD`/`VAR` denominator, the percentile
  interpolation, `NMISS`, and the `PROC SORT` ordering with missing last).
- `tests/test_function_oracles.py` — the DATA-step function library: `ROUND`
  against a `decimal` re-derivation plus the Language Reference's own example
  tables, the default word delimiters against a hand-written word splitter,
  `CATX`/`CATS` against an accumulating re-derivation, the `LENGTH` family, the
  `INDEX`/`INDEXC`/`VERIFY` excerpt lists, and a cross-check that the DATA-step
  and `%SYSFUNC` copies of every shared function agree. It ends with a
  fail-closed sweep: every supported function is called with 0 to 5 arguments
  and must either work or be rejected while generating code.
- `tests/test_macro_oracles.py` — the macro processor. Expansion is checked for
  *transparency* (a program built with `%LET`/`%SCAN`/`%IF`/`%DO` must produce
  the same dataset as the same program with the values written out), `%EVAL` is
  checked over a generated operand space against arithmetic written in plain
  Python with the documented rules, the text functions and the iterative `%DO`
  are checked against the Macro Language Reference's own worked examples and
  against Python's `range`, and the operators the macro language does *not* have
  are required to be refused.
