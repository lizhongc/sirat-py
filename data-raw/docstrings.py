"""Write the docstrings of the exported functions from the R help pages (data-raw/docstrings.json,
made by data-raw/docstrings.R). Run from SIRAT-py/ with the sirat environment's python; re-running
replaces the docstrings it wrote."""

import importlib
import inspect
import json
import re
import sys
import textwrap

sys.path[:] = [p for p in sys.path if p not in ("", ".")]
import sirat

pages = json.load(open("data-raw/docstrings.json"))
NOTE = ("Text of the R help page. In Python, arguments and list elements have \"_\" for R's \".\"; "
        "R's x$y is x.y (or x[\"y\"]) for lists and x[\"y\"] for data frames, which keep R's column "
        "names; NULL, TRUE and FALSE are None, True and False; matrices with row and column names "
        "are pandas DataFrames.")
ARGS = sorted({a["name"] for p in pages.values() for a in p["arguments"] if "." in a["name"] and a["name"] != "..."}, key=len, reverse=True)


def py(text):
    for a in ARGS:
        text = re.sub(r"(?<![\w.$])" + re.escape(a) + r"(?!\w|\.\w)", a.replace(".", "_"), text)
    for r, p in (("NULL", "None"), ("TRUE", "True"), ("FALSE", "False")):
        text = re.sub(r"\b%s\b" % r, p, text)
    return text


def wrap(text, indent=""):
    out = []
    for para in text.split("\n\n"):
        lines = para.split("\n")
        if any(l.lstrip().startswith("* ") for l in lines) or any(l.startswith("  ") for l in lines):
            out.append("\n".join(indent + l if l else l for l in lines))
        else:
            out.append(textwrap.fill(" ".join(l.strip() for l in lines), 96, initial_indent=indent, subsequent_indent=indent))
    return "\n\n".join(out)


def section(title, text):
    return f"{title}\n{'-' * len(title)}\n{wrap(py(text))}"


def docstring(page, fun):
    sig = inspect.signature(fun)
    var = [p.name for p in sig.parameters.values() if p.kind == p.VAR_KEYWORD]
    parts = [page["title"] + ".", wrap(py(page["description"] or ""))]
    params = []
    for a in page["arguments"]:
        for nm in [n.strip() for n in a["name"].split(",")]:
            pn = ("**" + var[0]) if nm == "..." and var else nm.replace(".", "_")
            if nm == "..." and not var:
                continue
            params.append(f"{pn}\n{wrap(py(a['text']), '    ')}")
    have = {p.split("\n")[0].lstrip("*") for p in params}
    missing = [p for p in sig.parameters if p not in have]
    if missing:
        print(f"  {fun.__name__}: no R text for {missing}")
    if params:
        parts.append("Parameters\n----------\n" + "\n".join(params))
    if page["value"]:
        parts.append(section("Returns", page["value"]))
    if page["details"]:
        parts.append(section("Details", page["details"]))
    for s in page["sections"]:
        parts.append(section(s["title"], s["text"]))
    if page["seealso"]:
        parts.append(section("See Also", page["seealso"]))
    parts.append("Notes\n-----\n" + wrap(NOTE))
    return "\n\n".join(p for p in parts if p)


def install(modname, name, doc):
    path = f"sirat/{modname}.py"
    src = open(path).read().split("\n")
    k = next(i for i, l in enumerate(src) if l.startswith(f"def {name}("))
    j = k + 1
    if src[j].lstrip().startswith(('"""', 'r"""')):
        e = j if src[j].count('"""') == 2 else next(i for i in range(j + 1, len(src)) if '"""' in src[i])
        del src[j:e + 1]
    q = 'r"""' if "\\" in doc else '"""'
    body = textwrap.indent(doc, "    ").split("\n")
    body = [l.rstrip() for l in body]
    body[0] = "    " + q + body[0].lstrip()
    body.append('    """')
    src[j:j] = body
    open(path, "w").write("\n".join(src))


for page in pages.values():
    for alias in page["aliases"] if isinstance(page["aliases"], list) else [page["aliases"]]:
        if alias.startswith("print.") or alias.startswith("SIRAT") or alias not in sirat.__all__:
            continue
        fun = getattr(sirat, alias)
        modname = fun.__module__.split(".")[-1]
        print(alias, "->", modname)
        install(modname, alias, docstring(page, fun))
