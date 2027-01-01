"""docs/size-plain.html is a trial layout of the model-size page: the same results and the same numbers, in fewer words."""
from __future__ import annotations

import html
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("build_size_plain", ROOT / "scripts" / "build_size_plain.py")
build_size_plain = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_size_plain)

PAGE = (ROOT / "docs" / "size-plain.html").read_text()
TEMPLATE = (ROOT / "scripts" / "size_plain_page.html").read_text()
CSS = (ROOT / "docs" / "assets" / "explain.css").read_text()
CURRENT = (ROOT / "docs" / "size.html").read_text()
_js = (ROOT / "docs" / "data" / "size-data.js").read_text()
SHOWN = json.loads(_js[_js.index("{"):_js.rindex("}") + 1])        # what the current page is drawn from
NUMBER = r"\d+(?:,\d{3})*(?:\.\d+)?"


def plain(text: str) -> str:
    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text)))


BODY = PAGE[PAGE.index("<body>"):]
FLOW = re.sub(r"<details>.*?</details>", " ", BODY, flags=re.S)      # what is read without opening anything
TEXT, FLOW_TEXT = plain(BODY), plain(FLOW)


def leaves(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from leaves(v)
    elif isinstance(x, list):
        for v in x:
            yield from leaves(v)
    else:
        yield x


@pytest.fixture(scope="module")
def built() -> dict:
    return build_size_plain.build()


def test_the_page_is_current(built):
    assert PAGE == build_size_plain.page(built), "run scripts/build_size_plain.py"


def test_every_number_is_one_the_current_page_shows(built):
    # the trial is built from the very data the current page is drawn from
    assert json.loads(json.dumps(built["d"])) == SHOWN
    # and prints nothing else: every number in its text is a number of that data, or stands in the current page's own words
    known = set()
    for v in leaves(SHOWN):
        if isinstance(v, str):
            known.update(re.findall(NUMBER, v))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            known.add(str(v))
    known.update(re.findall(NUMBER, plain(CURRENT)))
    known.update({"16", "4"})                                                                     # the two ways of storing a weight
    printed = set(re.findall(NUMBER, TEXT))
    assert printed - known == set(), sorted(printed - known)
    assert len(printed) > 300
    # a count written as a word is the count
    say = built["say"]
    assert (say["n_sizes"], say["n_cards"], say["n_misses"], say["rounds"]) == ("five", "three", "four", "two")
    assert len({x["label"] for x in SHOWN["sizes"]}) == 5 and len(SHOWN["cards"]) == 3 and SHOWN["plan"]["rounds"] == 2


def test_each_result_stands_where_the_current_page_has_it():
    """Read back out of the trial page, result by result, and set against the current page's data."""
    size = {x["key"]: x for x in SHOWN["sizes"]}
    run = {r["id"]: r for r in SHOWN["runs"]}
    card = {c["id"]: c["short"] for c in SHOWN["cards"]}
    rows = lambda summary: re.findall(r"<tr>(.*?)</tr>", BODY[BODY.index(summary):].split("</details>")[0], flags=re.S)[1:]      # noqa: E731
    cells = lambda row: [plain(re.sub(r"</?b>", "", c)).strip() for c in re.findall(r"<td>(.*?)</td>", row, flags=re.S)]                              # noqa: E731
    # every step between two sizes, on every card
    steps = [cells(r) for r in rows("Every step on every card")]
    assert len(steps) == len(SHOWN["steps"]) == 12
    for got, x in zip(steps, SHOWN["steps"]):
        said = "a gain" if x["seen"] else "no difference seen"
        assert got == [f"{x['part']} · {card[run[x['run']]['card']]}", f"{size[x['from']]['label']} to {size[x['to']]['label']}, {run[x['run']]['bits']} bit",
                       f"{x['before']}, {x['after']}", f"{x['lost']}, {x['gained']}", f"{x['points_text']} ({x['low_text']} to {x['high_text']}): {said}",
                       f"{x['p_text']} ({x['alpha_text']})", x["would_show_text"]]
    # every range written down before the runs
    ranges = [cells(r) for r in rows("All 77 ranges")]
    assert len(ranges) == len(SHOWN["expected"]) == 77
    for got, e in zip(ranges, SHOWN["expected"]):
        assert got[0].startswith(f"{e['card']}, {size[e['model']]['name']}: ") and got[1:] == [e["range_text"], e["measured_text"]]
    # memory, speed, and the comparisons across jobs
    memory = [cells(r) for r in rows("How memory was measured")]
    assert [m[2:] for m in memory] == [[size[m["model"]]["weights_text"], m["room_text"], f"{m['long_at_once']} ({m['worked_out']})"] for m in SHOWN["memory"]]
    speed = [cells(r) for r in rows("How speed was measured")]
    assert len(speed) == len(SHOWN["speed"]) == 119
    for got, x in zip(speed, SHOWN["speed"]):
        assert got[3].startswith(f"{x['tok_s_text']} tokens a second") and (x["ratio_text"] is None or f"({x['ratio_text']} times)" in got[3])
        assert ("card full" in got[3]) == x["full"] and ("card busy" in got[3]) == (not x["busy"])
    across = [cells(r) for r in rows("The four comparisons")]
    assert [a[2] for a in across] == [f"{x['right_a']}, {x['right_b']}" for x in SHOWN["across"]]
    assert [a[3].split(":")[0] for a in across] == [f"{x['only_a']}, {x['only_b']}; {x['p_text']}" for x in SHOWN["across"]]
    # the figures: right answers of every size in every job, and the long conversations that fit
    for a in SHOWN["answers"]:
        assert f'<span class="bar-val">{a["right"]} right</span>' in BODY
    for m in SHOWN["memory"]:
        assert f'<span class="bar-val">{m["long_at_once"]}</span>' in BODY
    for x in SHOWN["no_fit"]:
        assert f"does not fit, the model alone takes {x['weights_text']} GB" in BODY


def test_no_caveat_of_the_current_page_is_lost():
    """Each stands in the text that is read without opening anything, with the current page's numbers."""
    s, a40, a100 = SHOWN["say"], *SHOWN["letter"]
    # the smallest size often gave no letter
    assert (a40["no_letter"], a100["no_letter"], a40["gained_no_letter"], a40["gained"], a100["gained_no_letter"], a100["gained"]) == (116, 115, 72, 168, 72, 169)
    assert "In 116 and 115 of its 450 replies on the A40 and A100, about a quarter, the 0.5B model began to explain instead" in FLOW_TEXT
    assert "72 of the 168 questions gained on the A40, and 72 of the 169 on the A100, are questions where 0.5B gave no letter" in FLOW_TEXT
    assert "Those count as wrong, as they would for every size" in FLOW_TEXT and "With a longer reply allowed, or another way of asking, its number would be different." in FLOW_TEXT
    # no difference seen from 7B to 14B, on every card, and what that does and does not mean
    between = [x for x in SHOWN["steps"] if (x["from"], x["to"]) in {("qwen2.5-7b", "qwen2.5-14b"), ("qwen2.5-7b-gptq-int4", "qwen2.5-14b-gptq-int4")}]
    assert len(between) == 5 and not any(x["seen"] for x in between) and all(x["seen"] for x in SHOWN["steps"] if x not in between)
    assert "From 7B to 14B no difference was seen on any card" in FLOW_TEXT and f"up to {s['not_excluded_text']} in a hundred is not ruled out, and neither is no gain" in FLOW_TEXT
    assert FLOW.count("no difference seen from 7B") == 5 and "nothing that 450 questions could show from 7B to 14B on any card" in FLOW_TEXT
    # the gain from 14B to 32B on the largest card is only just past the mark
    assert f"on the H200 only just: p = {s['b_p_text']}, where {s['b_alpha_text']} was the mark to stay under" in FLOW_TEXT and (s["b_p_text"], s["b_alpha_text"]) == ("0.017", "0.025")
    # fewer bits against a smaller size: not planned, not one job; across cards the answers only, for reference
    assert "The plan did not make these comparisons, and none was made inside one job" in FLOW_TEXT and "a pointer, not a result" in FLOW_TEXT
    assert "Across two cards only the answers can be compared, and only for reference" in FLOW_TEXT and "Set side by side, though not measured together" in FLOW_TEXT
    assert f"gave a different letter to {s['noise_text']} of the 450 questions on another card" in FLOW_TEXT
    # one run on each card
    assert "One family of models, one run on each card." in FLOW_TEXT and "Each card was measured once." in FLOW_TEXT
    # the 7B model on the largest card was slower than in the earlier run, and nobody knows why
    assert f"The 7B model wrote {s['h200_gap_exact_text']} % more slowly on the H200" in FLOW_TEXT and s["h200_gap_exact_text"] == "1.1 to 6.1"
    assert "the records do not say what the cause is" in FLOW_TEXT and "these speeds should not be mixed with the earlier ones" in FLOW_TEXT
    # what was expected: 73 of 77, and the four that did not hold are shown
    assert f"{s['expected_held']} of {s['expected_all']} held" in FLOW_TEXT and (s["expected_held"], s["expected_all"]) == (73, 77)
    misses = [e for e in SHOWN["expected"] if e["verdict"] != "as expected"]
    assert len(misses) == 4 and all(f"<b>{e['measured_text']}</b>" in FLOW for e in misses) and FLOW.count("<table") == 1
    # and the smaller ones
    for words in ("the measurements fit that and do not test it", "Written answers were not judged", "Another family can gain more or less",
                  "measures a card with a queue in front of it", "3B and 72B", "nothing here says what a larger model costs in rent",
                  "was measured for the middle size only", "but only just"):
        assert words in FLOW_TEXT, words
    # moved into folded blocks, not dropped
    folded = plain(" ".join(re.findall(r"<details>.*?</details>", BODY, flags=re.S)))
    for words in ("busy 67 % of the time", "busy 84 % of the time", "one too high for 14B, 16 bit on the A40", "the figure and the table use the first round",
                  "The smaller sizes were measured with 16-bit weights only", "in the cases where the card was the limit for both sizes",
                  "within 4.4 % of each other", "Not run on the H200", "Speed and room belong to a card"):
        assert words in folded, words


def test_the_page_follows_the_plain_layout():
    # no script, and the browser asks nobody but this site for anything
    assert "<script" not in PAGE and "javascript:" not in PAGE and " on" + "click=" not in PAGE
    assert re.findall(r'<link[^>]+href="([^"]+)"', PAGE) == ["assets/explain.css"] and not re.search(r"<(img|iframe|video|audio|object|embed|source|svg)\b", PAGE)
    assert "url(" not in CSS and "@import" not in CSS and "http" not in CSS and "box-shadow" not in CSS
    assert "site.css" not in PAGE and "size-data.js" not in PAGE and "size.js" not in PAGE
    # the four switches are radio buttons, and the stylesheet shows as many views as the longest switch has
    groups = {}
    for name in re.findall(r'<input type="radio" name="([a-z]+)"', PAGE):
        groups[name] = groups.get(name, 0) + 1
    assert groups == {"cost": 5, "fit": 3, "right": 5, "across": 2} and PAGE.count(" checked>") == 4
    assert all(f".switch input:nth-of-type({n}):checked ~ .views .view:nth-child({n})" in CSS for n in range(1, 6))
    # in what is read without opening anything: one figure a section, one table, and none wider than four columns
    assert FLOW.count("<figure>") == FLOW.count("<figcaption>") == 6 and BODY.count('<p class="num"></p>') == 7
    for table in re.findall(r"<table.*?</table>", FLOW, flags=re.S):
        assert max(row.count("<th>") + row.count("<td>") for row in table.split("<tr>")[1:]) <= 4
    for section in re.findall(r"<section id=.*?</section>", FLOW, flags=re.S):
        assert len(re.findall(r"<p>", section)) <= 3, section[:60]
    # 1,200 to 1,500 words to read, the marks of the figures aside; the current page has more than twice that
    prose = plain(re.sub(r"<figure>.*?</figure>|<details>.*?</details>", " ", BODY, flags=re.S))
    captions = plain(" ".join(re.findall(r"<figcaption>.*?</figcaption>", FLOW, flags=re.S)))
    assert 1200 <= len(prose.split()) + len(captions.split()) <= 1500, len(prose.split()) + len(captions.split())
    # the short answer and the plain words come before the first figure; headings say the finding
    assert PAGE.index('class="answer"') < PAGE.index("In plain words") < PAGE.index("<figure>")
    for heading in ("Twice the size, twice the memory, half the speed", "The largest size fits only on the largest card", "A step up does not always show in the answers",
                    "The smallest model often did not answer in the form asked", "Fewer bits answered better than a smaller size: a pointer, not a result",
                    "Most of what was expected held", "What this does not show"):
        assert f">{heading}</h2>" in PAGE


def test_it_is_a_trial_beside_the_current_page():
    # it says so at the top, and leads back to the current page
    top = BODY[:BODY.index("<h1>")]
    assert "Trial layout of the same results." in top and 'href="size.html"' in top
    # nothing leads to it yet
    for name in ("docs/index.html", "docs/size.html", "docs/ROADMAP.md", "README.md", "docs/data/site-data.js", "configs/roadmap.yaml"):
        assert "size-plain" not in (ROOT / name).read_text(), name
    for target in re.findall(r'href="([a-z-]+\.html)"', PAGE):
        assert (ROOT / "docs" / target).exists(), target
    # nothing that names a person, an account or a place on the cluster
    for text in (PAGE, TEMPLATE, (ROOT / "scripts" / "build_size_plain.py").read_text()):
        assert not re.search("/proj" + "ects/|/work" + r"/hdd|/" + r"u/|\bgpu[a-e][0-9]{2,3}\b|/Us" + "ers/", text)
