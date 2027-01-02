"""What several pages say about the same thing is said the same way.

Two things so far: how much memory a card has, and why no page gives a price in money.

A card's memory, as a quantity, is the total its driver reports, in GB of 10^9 bytes with one
decimal. The number in a card's name (A40 48 GB, H200 141 GB) is part of the name: the front
page shows it as a label under the name, and no page counts with it.
"""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

import pytest

from gpubench.gpus import GPUS

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
CARDS = ("a40", "a100", "h200")
# every set of records that has these cards, and the file in it that states what the driver reported
ENVS = {"raw_size/16bit": "env.json", "raw_compress": "env.json", "raw_train": "env.json"}
PLAIN = ("train.html", "tune.html", "compress.html", "size.html", "capacity.html")          # the pages in the plain layout that speak of these cards' memory or price


def plain(text: str) -> str:
    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text[text.index("<body>"):])))


def measured() -> dict[str, set[str]]:
    """card -> the totals the records give, as the pages print them"""
    got: dict[str, set[str]] = {c: set() for c in CARDS}
    for root, name in ENVS.items():
        for c in CARDS:
            file = ROOT / "results" / root / c / name
            if file.exists():
                got[c].add(f"{json.loads(file.read_text())['gpu']['memory_total_mib'] * 2**20 / 1e9:.1f}")
    return got


def test_every_set_of_records_gives_a_card_the_same_memory():
    got = measured()
    assert {c: len(v) for c, v in got.items()} == {c: 1 for c in CARDS}, got
    assert {c: v.pop() for c, v in got.items()} == {"a40": "48.3", "a100": "42.9", "h200": "150.8"}
    # the front page's data states the same totals, and keeps the number of the name apart from them
    text = (DOCS / "data" / "site-data.js").read_text()
    site = {g["id"]: g for g in json.loads(text[text.index("{"):text.rindex("}") + 1])["gpus"]}
    for c, total in {"a40": 48.3, "a100": 42.9, "h200": 150.8}.items():
        assert site[c]["memory_gb"] == pytest.approx(total, abs=0.06) and site[c]["vram_gb"] == GPUS[c]["vram_gb"] != round(total, 1)


def test_the_pages_state_a_card_s_memory_as_its_measured_total():
    total = {c: v.pop() for c, v in measured().items()}
    short = {c: GPUS[c]["short"] for c in CARDS}
    pages = {name: plain((DOCS / name).read_text()) for name in PLAIN}
    # where a page says what a card has, it is the measured total
    assert f"the H200 has {total['h200']} GB" in pages["train.html"]
    for c in CARDS:
        assert f"{short[c]}, {total[c]} GB" in pages["size.html"]                                # the card switch of the memory figure
    for c in ("a40", "a100"):
        assert f"{short[c]}, {total[c]} GB" in pages["compress.html"]
    for c in CARDS:
        assert pages["tune.html"].count(f"{short[c]} {total[c]} GB") == 2                        # under the memory figure, and in the note on how memory was measured
    # and no page in the plain layout counts with the number of a card's name
    for name, text in pages.items():
        for c in CARDS:
            nominal = GPUS[c]["vram_gb"]
            assert not re.search(rf"(?<![\d.,]){nominal} GB\b", text), (name, short[c], nominal)
            for said in re.findall(rf"{short[c]}(?: card)? has ([\d.]+) GB", text):
                assert said == total[c], (name, short[c], said)


def test_the_pages_give_one_reason_for_having_no_price():
    """The records hold no hourly price for the cluster's cards. That is all they show: not that such a card cannot be rented."""
    from gpubench.gpus import priced
    assert not set(CARDS) & priced() and priced()                       # the rented cards of the first page have one; these have none
    for name in PLAIN:
        text = plain((DOCS / name).read_text())
        assert "his project has no hourly price for these cards" in text, name
        assert not re.search(r"cannot be rented|can not be rented|can't be rented|not rented by the hour|not be rented", text), name


def test_only_the_front_page_keeps_the_old_stylesheet():
    """Every other page is in the plain layout; the old stylesheet holds nothing for pages that no longer use it."""
    loads = {page.name: re.findall(r'<link[^>]+href="assets/([a-z]+\.css)"', page.read_text()) for page in sorted(DOCS.glob("*.html"))}
    assert loads.pop("index.html") == ["site.css"] and len(loads) == 7 and all(v == ["explain.css"] for v in loads.values()), loads
    scripts = {page.name: re.findall(r'<script[^>]+src="([^"]+)"', page.read_text()) for page in sorted(DOCS.glob("*.html"))}
    assert {k: v for k, v in scripts.items() if v} == {"index.html": ["data/site-data.js", "assets/site.js"], "capacity.html": ["assets/capacity.js"]}
    assert sorted(f.name for f in (DOCS / "assets").glob("*.js")) == ["capacity.js", "site.js"] and sorted(f.name for f in (DOCS / "data").glob("*.js")) == ["site-data.js"]
    # a class or id that the stylesheet names is one the front page or its script uses
    css = re.sub(r"/\*.*?\*/", " ", (DOCS / "assets" / "site.css").read_text(), flags=re.S)
    used = set(re.findall(r"[A-Za-z_][\w-]*", (DOCS / "index.html").read_text() + (DOCS / "assets" / "site.js").read_text()))
    used |= {"sw-w", "sw-c", "sw-r"}                                    # built in site.js as "sw-" and a letter
    named = set()
    for selectors in re.findall(r"([^{}]+)\{", css):
        if not selectors.strip().startswith("@"):
            named |= set(re.findall(r"[.#]([A-Za-z_][\w-]*)", re.sub(r"\[[^\]]*\]", "", selectors)))
    assert len(named) > 60 and named - used == set(), sorted(named - used)
    assert "http" not in css and "@import" not in css and "url(" not in css          # and it fetches nothing
