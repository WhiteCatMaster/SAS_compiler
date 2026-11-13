"""SAS IDE — local web server wrapping the sas-compiler.

Start:  .venv/bin/python ide_server.py
Open:   http://localhost:5050
"""
from __future__ import annotations

import contextlib
import html as _html_mod
import io
import math
import os
import re
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

_HERE = Path(__file__).parent
_EXAMPLES_DIR = _HERE / "examples"

app = Flask(__name__, static_folder=None)


# ── log post-processing ───────────────────────────────────────────────────

def _build_sas_log(source: str, log: str) -> str:
    """Replace step markers with the actual source lines (SAS log style)."""
    src = source.split("\n")

    def fmt(n: int, line: str) -> str:
        return f"{n:<10} {line}"

    # Find DATA/PROC…RUN step ranges in source
    step_re = re.compile(r"^\s*(data|proc)\b", re.IGNORECASE)
    end_re  = re.compile(r"^\s*(run|quit)\s*;", re.IGNORECASE)
    ranges: list[tuple[int, int, int]] = []
    s_start = s_num = None

    for i, ln in enumerate(src):
        if step_re.match(ln) and s_start is None:
            s_start = i
            s_num = len(ranges) + 1
        if end_re.match(ln) and s_start is not None:
            ranges.append((s_num, s_start, i))
            s_start = None

    by_num = {n: (s, e) for n, s, e in ranges}

    def echo(start: int, end: int) -> str:
        return "\n".join(fmt(i + 1, src[i]) for i in range(start, end + 1))

    # Walk log, replacing "N: DATA/PROC …" markers with source echo
    marker = re.compile(r"^(\d+):\s+", re.IGNORECASE)
    result: list[str] = []
    for line in log.split("\n"):
        m = marker.match(line)
        if m:
            sn = int(m.group(1))
            if sn in by_num:
                result.append("")
                result.append(echo(*by_num[sn]))
                result.append("")
                continue
        result.append(line)
    return "\n".join(result)


# ── dataset serialiser ────────────────────────────────────────────────────

def _df_to_json(df: pd.DataFrame, max_rows: int = 2000) -> dict:
    def safe(v):
        if v is None:
            return None
        try:
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                return None
        except (TypeError, ValueError):
            pass
        if hasattr(v, "item"):
            try:
                return v.item()
            except (ValueError, TypeError):
                pass
        return v

    truncated = len(df) > max_rows
    sub = df.head(max_rows) if truncated else df
    return {
        "columns": list(df.columns),
        "rows": [[safe(c) for c in r] for r in sub.itertuples(index=False, name=None)],
        "nobs": len(df),
        "truncated": truncated,
    }


# ── run ───────────────────────────────────────────────────────────────────

def _run_sas(source: str) -> dict:
    import sas_compiler
    from sas_compiler import runtime as _rt

    _rt._LOG_STATE.update(
        {"enabled": True, "echo": False, "path": None, "handle": None, "step": 0}
    )

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".log", delete=False, encoding="utf-8"
    ) as lf:
        log_path = lf.name

    # ── monkey-patch pd.DataFrame.to_string to capture HTML siblings ──
    _html_cache: dict[int, str] = {}
    _orig_to_str = pd.DataFrame.to_string

    def _patched_to_str(self, *a, **kw):
        result = _orig_to_str(self, *a, **kw)
        try:
            idx = kw.get("index", True)
            h = self.to_html(
                classes="sas-table",
                border=0,
                index=idx,
                index_names=False,   # suppress the extra "Obs" header row
                na_rep=".",
                justify="right",
                float_format=lambda x: (
                    f"{x:.0f}" if isinstance(x, float) and x == int(x) and abs(x) < 1e12
                    else f"{x:g}"
                ),
            )
            _html_cache[id(result)] = h
        except Exception:
            pass
        return result

    pd.DataFrame.to_string = _patched_to_str

    text_parts: list[str] = []
    html_parts: list[str] = []

    class _CaptureBuf:
        def write(self, s: str) -> int:
            text_parts.append(s)
            html = _html_cache.pop(id(s), None)
            if html is not None:
                html_parts.append(html)
            elif s.strip():
                html_parts.append(
                    f'<pre class="sas-pre-out">{_html_mod.escape(s)}</pre>'
                )
            return len(s)

        def flush(self):
            pass

    error_text = ""
    datasets: dict = {}
    generated_code = ""

    try:
        _rt.configure_log(log_path, echo=False)
        # Also capture %put output from macro expansion phase
        with contextlib.redirect_stdout(_CaptureBuf()):
            generated_code = sas_compiler.compile_source(source)
            g = {"__name__": "__main__", "__file__": "<ide>"}
            exec(compile(generated_code, "<ide>", "exec"), g)  # noqa: S102
        ds_map = g.get("_DS", {})
        for key, obj in ds_map.items():
            if isinstance(obj, pd.DataFrame):
                datasets[str(key).upper()] = _df_to_json(obj)
    except Exception:
        error_text = traceback.format_exc()
    finally:
        pd.DataFrame.to_string = _orig_to_str
        _rt.close_log()

    log_text = ""
    try:
        with open(log_path, encoding="utf-8") as f:
            log_text = f.read()
    except OSError:
        pass
    try:
        os.unlink(log_path)
    except OSError:
        pass

    try:
        log_text = _build_sas_log(source, log_text)
    except Exception:
        pass

    if error_text:
        log_text = (log_text + "\n" if log_text else "") + "ERROR: " + error_text

    return {
        "log": log_text,
        "output_text": "".join(text_parts),
        "output_html": "".join(html_parts),
        "error": error_text,
        "datasets": datasets,
        "generated_code": generated_code,
    }


# ── routes ────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory(_HERE, "ide.html")


@app.route("/api/run", methods=["POST"])
def api_run():
    data = request.get_json(force=True)
    return jsonify(_run_sas(data.get("source", "")))


@app.route("/api/examples")
def api_examples():
    return jsonify(sorted(p.name for p in _EXAMPLES_DIR.glob("*.sas")))


@app.route("/api/examples/<name>")
def api_example(name: str):
    if "/" in name or "\\" in name or not name.endswith(".sas"):
        return jsonify({"error": "bad name"}), 400
    path = _EXAMPLES_DIR / name
    if not path.is_file():
        return jsonify({"error": "not found"}), 404
    return jsonify({"source": path.read_text(encoding="utf-8")})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5050))
    print(f"\n  SAS Studio IDE  →  http://localhost:{port}\n", flush=True)
    app.run(host="0.0.0.0", port=port, debug=False)
