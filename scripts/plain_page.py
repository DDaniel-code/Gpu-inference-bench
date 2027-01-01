"""What the pages in the plain layout share: bars, switches and tables made of HTML, and the filling of a page's words.

A page is scripts/<name>_page.html, its words with {{key}} where a number or a figure goes, filled
by scripts/build_<name>.py from the records. The pages need no script in the browser: a switch
is a group of radio buttons, and docs/assets/explain.css shows the view that belongs to the
checked one.
"""
from __future__ import annotations

import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def listed(items: list) -> str:
    """a, b and c"""
    items = [str(i) for i in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def lines(ref, top: float) -> str:
    """A dashed line across a bar at each of these values (one value, several, or none)."""
    at = [] if ref is None else list(ref) if isinstance(ref, (list, tuple)) else [ref]
    return "".join(f'<i class="ref" style="left:{100 * x / top:.1f}%"></i>' for x in at)


def bar_rows(rows: list[tuple[str, float | None, str, bool]], top: float | None = None, ref=None) -> str:
    """Horizontal bars: name, length, printed value, and whether this is the one to look at.

    `ref` draws a line across every bar at that value (or at each of several). A row whose
    length is None was not measured: it gets a dashed track and no bar.
    """
    top = top or max(r[1] for r in rows if r[1] is not None)
    line = lines(ref, top)
    out = []
    for name, value, text, look in rows:
        track = ('<span class="bar-track none"></span>' if value is None else
                 f'<span class="bar-track"><i class="bar{" look" if look else ""}" style="width:{100 * value / top:.1f}%"></i>{line}</span>')
        out.append(f'<div class="bar-row"><span class="bar-name">{esc(name)}</span>{track}<span class="bar-val">{esc(text)}</span></div>')
    return "".join(out)


def stack_row(name: str, parts: list[tuple[float, str]], total: float, text: str, ref=None) -> str:
    """One bar in several parts: (length, kind) with kind one of main, look, light."""
    segs = "".join(f'<i class="seg {kind}" style="width:{100 * v / total:.2f}%"></i>' for v, kind in parts if v > 0)
    return f'<div class="bar-row"><span class="bar-name">{esc(name)}</span><span class="bar-track stack">{lines(ref, total)}{segs}</span><span class="bar-val">{esc(text)}</span></div>'


def switch(name: str, label: str, options: list[tuple[str, str]], legend: str = "", first: int = 0) -> str:
    """Views to choose from with radio buttons; `first` is the one shown when the page opens."""
    radios = "".join(f'<input type="radio" name="{name}" id="{name}-{i}"{" checked" if i == first else ""}><label for="{name}-{i}">{esc(text)}</label>' for i, (text, _) in enumerate(options))
    views = "".join(f'<div class="view">{view}</div>' for _, view in options)
    return f'<div class="switch" role="group" aria-label="{esc(label)}">{radios}{legend}<div class="views">{views}</div></div>'


def table(head: list[str], rows: list[list[str]], text: int = 1) -> str:
    """A table whose first `text` columns are words (set left) and whose other columns are numbers."""
    return f'<table class="loose t{text}{" wide" if len(head) > 4 else ""}"><tr>' + "".join(f"<th>{esc(h)}</th>" for h in head) + "</tr>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>"


def legend(*keys: tuple[str, str]) -> str:
    """(kind, words) for each part of a bar: kind is main, look or light, or dash for the dashed line."""
    return '<div class="legend">' + "".join(f'<span class="key"><i class="{"dash" if kind == "dash" else "box " + kind}"></i>{esc(words)}</span>' for kind, words in keys) + "</div>"


def title(words: str) -> str:
    """A small heading inside one set of bars."""
    return f'<p class="bars-title">{esc(words)}</p>'


def fill(template: Path, values: dict, made_by: str) -> str:
    """The template with every {{key}} replaced; a key that is given and not used is a mistake."""
    used = set()

    def put(m: re.Match) -> str:
        used.add(m.group(1))
        return str(values[m.group(1)])

    text = re.sub(r"\{\{([a-z0-9_]+)\}\}", put, template.read_text())
    assert used == set(values), sorted(set(values) - used)
    first, rest = text.split("\n", 1)
    return first + f"\n<!-- {made_by} Do not edit. -->\n" + rest


def write_or_check(out: Path, wanted: str, check: bool, script: str) -> int:
    if check:
        if not out.exists() or out.read_text() != wanted:
            print(f"{out.relative_to(ROOT)} is not what the records give: run {script}", file=sys.stderr)
            return 1
        return 0
    out.write_text(wanted)
    print(f"wrote {out.relative_to(ROOT)} ({len(wanted):,} characters)")
    return 0
