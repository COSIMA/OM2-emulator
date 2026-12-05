# Sphinx configuration for the ACCESS-OEm documentation.
import dataclasses
import re
import sys
from pathlib import Path

from pybtex.plugin import register_plugin as register_pybtex_plugin
from pybtex.style.formatting.plain import Style as PlainStyle
from pybtex.style.labels import BaseLabelStyle
from sphinx.util import logging
from sphinxcontrib.bibtex.plugin import register_plugin
from sphinxcontrib.bibtex.style.referencing import BracketStyle
from sphinxcontrib.bibtex.style.referencing.author_year import AuthorYearReferenceStyle

SRC = Path(__file__).resolve().parents[2] / "src"
sys.path.insert(0, str(SRC))

# The example notebooks are rendered as they are committed (no outputs: running them needs a GPU, the data and hours),
# copied into the docs at build time. The docs workflow takes them, like src/, from the setonix branch.
NOTEBOOKS = Path(__file__).resolve().parents[2] / "notebooks"
EXAMPLES = ["Ocean_Emulator_UNet", "Ocean_Emulator_UNet_CRPS", "Ocean_Emulator_Daily", "Extract_om2_data"]
_rendered = Path(__file__).resolve().parent / "notebooks"
_rendered.mkdir(exist_ok=True)
for _old in _rendered.glob("*.ipynb"):
    _old.unlink()
for _name in EXAMPLES:
    if (NOTEBOOKS / f"{_name}.ipynb").exists():
        (_rendered / f"{_name}.ipynb").write_bytes((NOTEBOOKS / f"{_name}.ipynb").read_bytes())

project = "ACCESS-OEm"
author = "ACCESS-OEm developers"
copyright = "2026, ACCESS-OEm developers"

extensions = [
    "myst_nb",                    # MyST Markdown (myst_parser) and notebooks
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinxcontrib.bibtex",       # {cite:t}`key` / {cite:p}`key` -> references.bib, listed on appendix/references
]
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist"]
myst_heading_anchors = 3          # links to sections (page.md#a-heading) resolve
source_suffix = {".md": "myst-nb", ".ipynb": "myst-nb", ".rst": "restructuredtext"}
nb_execution_mode = "off"         # shown as committed, never run
bibtex_bibfiles = ["references.bib"]
bibtex_default_style = "author_year"   # the References page: sorted by author, labelled (Kiss et al., 2020)


class _AuthorYearLabels(BaseLabelStyle):
    """Labels on the References page in the same form as the citations: "Ferro, 2014", "Kiss et al., 2020"."""

    def format_labels(self, sorted_entries):
        for entry in sorted_entries:
            last = [" ".join(person.last_names) for person in entry.persons.get("author", [])]
            who = last[0] if len(last) == 1 else " and ".join(last) if len(last) == 2 else f"{last[0]} et al."
            yield f"{who}, {entry.fields['year']}"


class _AuthorYearStyle(PlainStyle):
    default_label_style = "author_year"


register_pybtex_plugin("pybtex.style.labels", "author_year", _AuthorYearLabels)
register_pybtex_plugin("pybtex.style.formatting", "author_year", _AuthorYearStyle)


# Citations as in the ocean and climate literature: {cite:p} -> (Kiss et al., 2020), {cite:t} -> Kiss et al. (2020).
# sphinxcontrib-bibtex's author_year style uses square brackets; this is the same style with round ones.
def _round_brackets():
    return BracketStyle(left="(", right=")")


@dataclasses.dataclass
class _RoundAuthorYear(AuthorYearReferenceStyle):
    bracket_parenthetical: BracketStyle = dataclasses.field(default_factory=_round_brackets)
    bracket_textual: BracketStyle = dataclasses.field(default_factory=_round_brackets)
    bracket_author: BracketStyle = dataclasses.field(default_factory=_round_brackets)
    bracket_label: BracketStyle = dataclasses.field(default_factory=_round_brackets)
    bracket_year: BracketStyle = dataclasses.field(default_factory=_round_brackets)


register_plugin("sphinxcontrib.bibtex.style.referencing", "author_year_round", _RoundAuthorYear)
bibtex_reference_style = "author_year_round"

# Pages kept in the repo but out of the docs until what they describe works.
# running_with_payu.md: the emulator does not run through payu yet (issue #70).
exclude_patterns = ["running_with_payu.md"]

# The API pages import the package without its heavy dependencies (no GPU or data needed to build the docs).
autodoc_mock_imports = ["torch", "numpy", "pandas", "xarray", "netCDF4", "lightning", "matplotlib", "scipy", "dask",
                        "pyearthtools"]
# Annotations such as xr.Dataset | xr.DataArray are evaluated on import: let the mocked classes take |.
from sphinx.ext.autodoc.mock import _MockObject
_MockObject.__or__ = _MockObject.__ror__ = lambda self, other: self
autodoc_member_order = "bysource"
autodoc_preserve_defaults = True  # signatures show defaults as written (NATIVE_CACHE), not their values (scratch paths)
autodoc_typehints = "none"      # resolving hints through the mocked torch classes loops forever
autodoc_default_options = {"members": True, "undoc-members": False, "show-inheritance": True}

html_theme = "furo"
html_title = "ACCESS-OEm"
html_static_path = []
html_theme_options = {
    "source_repository": "https://github.com/COSIMA/OM2-emulator/",
    "source_branch": "main",
    "source_directory": "docs/src/",
}


# The docstrings in src/ are plain text laid out for an editor, not reStructuredText. Paragraphs at the docstring's
# own indentation are shown as prose (reflowed, `name` as inline code); lines indented further (aligned tables of
# arguments, formulas) are shown as written, in a preformatted block. Every other character reStructuredText would
# read as markup is escaped, so nothing in a docstring is interpreted. In prose, powers are shown as superscripts:
# m^-2 -> m⁻², R^2 -> R², and units written kg/m2, m/s2 -> kg/m², m/s².
_INLINE_CODE = re.compile(r"`([^`\s](?:[^`]*[^`\s])?)`")
_OPEN_BEFORE = set(" \t-:/'\"<([{")       # may precede inline code without an escaped space
_CLOSE_AFTER = set(" \t-.,:;!?\\/'\")]}>`")  # may follow it
_SUPERSCRIPT = str.maketrans("0123456789+-.", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻·")
_POWER = re.compile(r"(?<=[A-Za-z0-9)])\^([-+]?\d+(?:\.\d+)?)(?!\w)(?!\.\d)")
_UNIT_POWER = re.compile(r"(?<=/)(m|km|s)([23])\b")


def _escape(text):
    text = _POWER.sub(lambda m: m.group(1).translate(_SUPERSCRIPT), text)
    text = _UNIT_POWER.sub(lambda m: m.group(1) + m.group(2).translate(_SUPERSCRIPT), text)
    return re.sub(r"([^A-Za-z0-9\s])", r"\\\1", text)


def _prose(text):
    out, pos = [], 0
    for m in _INLINE_CODE.finditer(text):
        out.append(_escape(text[pos:m.start()]))
        before = text[m.start() - 1] if m.start() else " "
        after = text[m.end()] if m.end() < len(text) else " "
        out.append(("" if before in _OPEN_BEFORE else "\\ ") + "``" + m.group(1) + "``"
                   + ("" if after in _CLOSE_AFTER else "\\ "))
        pos = m.end()
    out.append(_escape(text[pos:]))
    return "".join(out)


def _docstring_to_rst(lines):
    blocks, kind, current = [], None, []

    def close():
        nonlocal kind, current
        if current:
            blocks.append((kind, current))
        kind, current = None, []

    for i, line in enumerate(lines):
        if not line.strip():
            # A blank line inside an indented block keeps it going if the block continues after it.
            following = next((rest for rest in lines[i + 1:] if rest.strip()), "")
            if kind == "literal" and following[:1].isspace():
                current.append("")
                continue
            close()
        elif line[:1].isspace():
            if kind != "literal":
                close()
                kind = "literal"
            current.append(line)
        else:
            if kind != "prose":
                close()
                kind = "prose"
            current.append(line.strip())
    close()

    out = []
    for kind, block in blocks:
        if kind == "prose":
            out += [_prose(" ".join(block)), ""]
        else:
            out += ["::", ""] + [("    " + line) if line else "" for line in block] + [""]
    return out


def _render_docstring(app, what, name, obj, options, lines):
    if any(line.strip() for line in lines):
        lines[:] = _docstring_to_rst(lines)


# Every module of src/ must be on an API page (an automodule directive), and every
# automodule must name a module that exists. A miss is a warning, which -W (docs/Makefile) makes the build fail on.
def _check_modules(app):
    log = logging.getLogger(__name__)
    modules = {".".join(p.relative_to(SRC).with_suffix("").parts) for p in SRC.rglob("*.py") if p.name != "__init__.py"}
    documented = set()
    for page in Path(app.srcdir).rglob("*.md"):
        documented |= set(re.findall(r"^\.\. automodule:: (\S+)", page.read_text(), re.M))
    for name in sorted(modules - documented):
        log.warning(f"module {name} (src/) is on no API page: add it to appendix/library.md")
    for name in sorted(documented - modules):
        log.warning(f"automodule {name}: no such module in src/")


def setup(app):
    app.connect("autodoc-process-docstring", _render_docstring)
    app.connect("builder-inited", _check_modules)
