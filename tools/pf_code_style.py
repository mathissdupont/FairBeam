"""VS Code-like presentation styling for editable source excerpts."""
from pathlib import Path
import re
from pygments import lex
from pygments.lexers import PythonLexer, MatlabLexer
from pygments.token import Keyword, Name, Number, String, Comment


def normalized(line):
    return re.sub(r"\s+", "", line.split("#", 1)[0].split("%", 1)[0])


def editor_rows(sections, root):
    rows = []
    for index, section in enumerate(sections):
        if index:
            rows.append(dict(text="", number=None, source=section["source"]))
        raw = (root / section["source"]).read_text(encoding="utf-8").splitlines()
        source_lines = [normalized(line) for line in raw]
        for line in section["lines"]:
            number = source_lines.index(normalized(line)) + 1
            rows.append(dict(text=line, number=number, source=section["source"]))
    return rows


def colored_runs(text, source):
    lexer = PythonLexer() if Path(source).suffix == ".py" else MatlabLexer()
    runs = []
    for token, value in lex(text, lexer):
        value = value.replace("\n", "")
        if not value:
            continue
        if token in Comment:
            color = "#6a9955"
        elif token in String:
            color = "#ce9178"
        elif token in Number:
            color = "#b5cea8"
        elif token in Keyword:
            color = "#c586c0" if value in {"if", "for", "in", "return", "else", "end"} else "#569cd6"
        elif token in Name.Function:
            color = "#dcdcaa"
        elif token in Name.Class or token in Name.Builtin:
            color = "#4ec9b0"
        elif token in Name:
            color = "#9cdcfe"
        else:
            color = "#d4d4d4"
        runs.append((color, value))
    return runs
