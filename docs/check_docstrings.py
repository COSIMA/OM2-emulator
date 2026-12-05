"""
Check the formatting of the docstrings in a source tree (default: src/). The docs' API pages show every docstring
exactly as written, so these show up on the site:

    long line           a line over MAX_LINE characters (it scrolls sideways on the page)
    split name          a line ending in the middle of a name (`fit_` then `normalisation` on the next line)
    double backticks    reStructuredText ``name``: write `name`
    tab                 a tab character

Any of these fails the check (exit status 1). Public modules, classes, functions and methods with no docstring are
listed too, but do not fail it.

    python docs/check_docstrings.py [src]
"""
import ast
import re
import sys
from pathlib import Path

MAX_LINE = 120


def docstring_nodes(tree):
    """(qualified name, node) of the module and of every public class, function and method (not those nested in a
    function)."""
    yield "<module>", tree

    def walk(node, prefix):
        for child in ast.iter_child_nodes(node):
            public = not getattr(child, "name", "_").startswith("_")
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and public:
                yield prefix + child.name, child
                if isinstance(child, ast.ClassDef):
                    yield from walk(child, prefix + child.name + ".")

    yield from walk(tree, "")


def problems(line):
    """The formatting problems of one docstring line."""
    found = []
    if len(line) > MAX_LINE:
        found.append(f"long line ({len(line)} characters)")
    if re.search(r"[A-Za-z0-9]_$", line):
        found.append("split name")
    if "``" in line:
        found.append("double backticks")
    if "\t" in line:
        found.append("tab")
    return found


def main(root):
    errors, missing = [], []
    for path in sorted(Path(root).rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for name, node in docstring_nodes(tree):
            doc = ast.get_docstring(node, clean=True)
            if doc is None:
                if not (name == "<module>" and path.name == "__init__.py"):
                    missing.append(f"{path}: {name}")
                continue
            for i, line in enumerate(doc.splitlines()):
                for problem in problems(line):
                    errors.append(f"{path}: {name}, docstring line {i + 1}: {problem}\n    {line[:100]}")
    if missing:
        print(f"{len(missing)} public names have no docstring:")
        print("\n".join("    " + m for m in missing))
    if errors:
        print(f"\n{len(errors)} docstring formatting problems:")
        print("\n".join(errors))
        return 1
    print("\nDocstring formatting: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "src"))
