import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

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


def check_sas(source: str):
    """Parse + validate code generation without executing."""
    expanded = MacroProcessor().expand(source)
    prog = parse(expanded)
    return generate(prog)


class _EchoHandler(BaseHTTPRequestHandler):
    def _reply(self, body: bytes):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"echo":' + body + b"}")

    def do_GET(self):
        self._reply(b'"get"')

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        self._reply(self.rfile.read(length))

    def log_message(self, *args):
        pass


@pytest.fixture()
def local_server():
    server = HTTPServer(("127.0.0.1", 0), _EchoHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_http_get(tmp_path, local_server):
    out = tmp_path / "get.json"
    run_sas(f'proc http url="{local_server}/e" out="{out}"; run;\n')
    assert out.read_bytes() == b'{"echo":"get"}'


def test_http_post_with_body(tmp_path, local_server):
    body = tmp_path / "body.json"
    body.write_text('{"a":1}')
    out = tmp_path / "post.json"
    run_sas(
        f'proc http url="{local_server}/e" method="post" ct="application/json" '
        f'in="{body}" out="{out}"; run;\n'
    )
    assert out.read_bytes() == b'{"echo":{"a":1}}'


def test_http_file_url(tmp_path):
    src = tmp_path / "src.txt"
    src.write_text("hello")
    out = tmp_path / "dst.txt"
    run_sas(f'proc http url="file://{src}" out="{out}"; run;\n')
    assert out.read_text() == "hello"


def test_http_requires_url(tmp_path):
    with pytest.raises(CodegenError):
        check_sas(f'proc http out="{tmp_path}/x"; run;\n')


def test_http_requires_out(local_server):
    with pytest.raises(CodegenError):
        check_sas(f'proc http url="{local_server}/e"; run;\n')


def test_http_bad_method_rejected(local_server):
    with pytest.raises(CodegenError):
        check_sas(f'proc http url="{local_server}/e" method="brew" out="x"; run;\n')


def test_http_connection_failure(tmp_path):
    import sas_compiler.runtime as _rt
    with pytest.raises(RuntimeError):
        _rt.proc_http_fetch("http://127.0.0.1:1/nope", str(tmp_path / "x"), timeout=2.0)
