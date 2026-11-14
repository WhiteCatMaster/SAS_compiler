from .macro import MacroProcessor, MacroSession, _prescan_runtime_macro_vars
from .parser import parse
from .codegen import generate

__version__ = "0.1.0"


def compile_source(source: str, nested: bool = False, macro_session=None) -> str:
    """Compile SAS source to Python source.

    A top-level compilation creates a fresh :class:`MacroSession` and embeds
    its initial macro state in the generated program.  Runtime code therefore
    gets a fresh session for every independently compiled program, while
    ``CALL EXECUTE`` can pass the same session to nested compilations.
    ``nested=True`` is used by CALL EXECUTE's runtime drain: it skips the
    _DS/_FMT/_LBL/_TITLES/_FOOTNOTES initializer lines, since the caller
    injects those objects (shared with the outer program) directly into the
    exec() namespace.
    """
    if macro_session is None:
        runtime_vars = _prescan_runtime_macro_vars(source)
        processor = MacroProcessor(runtime_macro_vars=runtime_vars)
        macro_session = MacroSession(processor=processor)

    expanded = macro_session.expand(source)
    prog = parse(expanded)
    # A nested snippet runs in the caller's namespace and must use the
    # caller's live session.  A top-level snippet gets a copied snapshot so
    # its generated Python can be saved and run independently later.
    state = None if nested else macro_session.export_state()
    return generate(prog, nested=nested, macro_state=state)


__all__ = [
    "MacroProcessor", "MacroSession", "parse", "generate", "compile_source", "__version__"
]
