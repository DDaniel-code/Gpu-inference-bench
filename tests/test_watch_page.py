"""docs/watch.html shows what the records and the rule file give, nothing typed in by hand, and says what is real and what is replayed."""
from __future__ import annotations

import html
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("build_watch", ROOT / "scripts" / "build_watch.py")
build_watch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_watch)

PAGE = (ROOT / "docs" / "watch.html").read_text()
TEMPLATE = (ROOT / "scripts" / "watch_page.html").read_text()
NUMBER = r"\d+(?:,\d{3})*(?:\.\d+)?"


def plain(text: str) -> str:
    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text)))


BODY = PAGE[PAGE.index("<body>"):]
FLOW = re.sub(r"<details>.*?</details>", " ", BODY, flags=re.S)      # what is read without opening anything
FOLDED = plain(" ".join(re.findall(r"<details>.*?</details>", BODY, flags=re.S)))
TEXT, FLOW_TEXT = plain(BODY), plain(FLOW)
ANSWER = plain(re.search(r'<aside class="answer".*?</aside>', PAGE, flags=re.S).group())
CAPTIONS = [plain(c) for c in re.findall(r"<figcaption>(.*?)</figcaption>", FLOW, flags=re.S)]


def leaves(x, skip=()):
    if isinstance(x, dict):
        for k, v in x.items():
            if k not in skip:
                yield from leaves(v, skip)
    elif isinstance(x, list):
        for v in x:
            yield from leaves(v, skip)
    else:
        yield x


def numbers_of(data, skip=()) -> set[str]:
    known = set()
    for v in leaves(data, skip):
        if isinstance(v, str):
            known.update(re.findall(NUMBER, v))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            known.add(str(v))
    return known


def folded_rows(summary: str) -> list[list[str]]:
    """The rows of the table in the folded block with this heading, as plain text."""
    block = BODY[BODY.index(summary):].split("</details>")[0]
    return [[plain(c).strip() for c in re.findall(r"<td>(.*?)</td>", row, flags=re.S)] for row in re.findall(r"<tr>(.*?)</tr>", block, flags=re.S)[1:]]


def layout(figures: int, sections: int, radios: dict, svg: bool) -> None:
    """The plain layout: no script, nothing fetched from elsewhere, one figure a section, short sections."""
    assert "<script" not in PAGE and "javascript:" not in PAGE and " on" + "click=" not in PAGE
    assert re.findall(r'<link[^>]+href="([^"]+)"', PAGE) == ["assets/explain.css"] and "site.css" not in PAGE
    assert not re.search(r"<(img|iframe|video|audio|object|embed|source|use)\b", PAGE) and ("<svg" in PAGE) == svg
    assert not re.search(r'(src|xlink:href)="', PAGE) and "url(" not in PAGE and "@import" not in PAGE
    assert not (ROOT / "docs" / "assets" / "watch.js").exists() and not (ROOT / "docs" / "data" / "watch-data.js").exists()
    groups = {}
    for name in re.findall(r'<input type="radio" name="([a-z]+)"', PAGE):
        groups[name] = groups.get(name, 0) + 1
    assert groups == radios and PAGE.count(" checked>") == len(radios)
    assert FLOW.count("<figure>") == FLOW.count("<figcaption>") == figures and BODY.count('<p class="num"></p>') == sections and "<table" not in FLOW
    for tab in re.findall(r"<table.*?</table>", BODY, flags=re.S):
        assert ("wide" in tab.split(">")[0]) == (max(row.count("<th>") for row in tab.split("<tr>")[1:]) > 4)
    for section in re.findall(r"<section id=.*?</section>", FLOW, flags=re.S):
        assert len(re.findall(r"<p>", section)) <= 3, section[:60]
    prose = plain(re.sub(r"<figure>.*?</figure>|<details>.*?</details>", " ", BODY, flags=re.S))
    assert 1000 <= len(prose.split()) + sum(len(c.split()) for c in CAPTIONS) <= 1500, len(prose.split()) + sum(len(c.split()) for c in CAPTIONS)
    assert PAGE.index('class="answer"') < PAGE.index("In plain words") < PAGE.index("<figure>")
    css = (ROOT / "docs" / "assets" / "explain.css").read_text()
    assert "box-shadow" not in css and "http" not in css and css.count("--accent:") == 2


def private(*texts: str) -> None:
    for text in texts:
        assert not re.search("/proj" + "ects/|/work" + r"/hdd|/" + r"u/|\bgpu[a-e][0-9]{2,3}\b|<root>|<home>|/Us" + "ers/", text)


@pytest.fixture(scope="module")
def published() -> dict:
    """The page's data, as the build script takes it from the records."""
    return json.loads(json.dumps(build_watch.build()))


def test_the_page_is_current(published):
    assert PAGE == build_watch.page(published), "run scripts/build_watch.py"


def test_recordings_are_the_recorded_ones(published):
    stalled, again = published["runs"]["stalled"], published["runs"]["again"]
    assert len(stalled["alerts"]) == 12 and again["alerts"] == []
    assert len(stalled["t"]) == len(stalled["util"]) == len(stalled["open"]) > 700
    assert stalled["t"] == sorted(stalled["t"]) and 0 <= min(stalled["util"]) and max(stalled["util"]) <= 100
    for a in stalled["alerts"]:
        assert a["from"] < a["fired"] <= a["to"] and a["wait_text"] == "2.0" and a["open"] >= 1
        inside = [u for t, u in zip(stalled["t"], stalled["util"]) if a["from"] <= t < a["to"]]
        assert inside and max(inside) <= 5                              # every shaded span is an idle GPU
    assert (stalled["idle_text"], stalled["timed_text"], stalled["idle_share_text"], stalled["longest_text"]) == ("76", "307", "24.7", "14.5")


def test_rules_and_counts_come_from_their_sources(published):
    config = yaml.safe_load((ROOT / "observability" / "rules.yaml").read_text())
    assert [(r["name"], r["severity"], r["summary"]) for r in published["rules"]] == \
        [(r["name"], r["severity"], r["summary"]) for r in config["rules"]]
    assert len(published["objectives"]) == len(config["slos"])
    assert published["elsewhere"]["aws"]["alerts"] == 0 and published["elsewhere"]["cluster"]["alerts"] == 10


def test_the_page_has_no_numbers_of_its_own(published):
    # the words: no figure typed in
    body = re.sub(r"<head>.*?</head>", "", TEMPLATE, flags=re.S)
    assert set(re.findall(r"\{\{([a-z0-9_]+)\}\}", body)) and "{{" not in PAGE
    words = plain(re.sub(r"\{\{[a-z0-9_]+\}\}", " ", body))
    assert not re.search(r"\d", words), re.findall(r"\S*\d\S*", words)
    # the page: every number in its text is a number of the data, or one of the few the drawing works out
    # (moments as minutes and seconds, the marks of the two scales, the numbering of the stalls, counts of rules)
    data = json.loads(json.dumps(published))
    for run in data["runs"].values():
        for samples in ("t", "util", "open"):                        # the samples are drawn, not printed
            del run[samples]
    drawn = build_watch.drawn(published)
    known = numbers_of(data) | numbers_of(drawn)
    printed = set(re.findall(NUMBER, TEXT))
    assert printed - known == set(), sorted(printed - known)
    assert len(printed) > 50
    # what the drawing works out is what the records give
    stalled, again = published["runs"]["stalled"], published["runs"]["again"]
    assert drawn["most_open"] == {"stalled": max(stalled["open"]), "again": max(again["open"])} and drawn["minutes"] == round(stalled["seconds"] / 60)
    config = yaml.safe_load((ROOT / "observability" / "rules.yaml").read_text())
    assert drawn["rules"] == len(config["rules"]) and drawn["kinds"] == {k: sum(r["severity"] == k for r in config["rules"]) for k in ("page", "warn")}
    assert drawn["stalls"] == list(range(1, len(stalled["alerts"]) + 1))


def steps(path: str) -> list[tuple[float, float]]:
    """The drawn line back as (from where, how high), in the drawing's own units."""
    first = re.match(r"M([\d.]+) ([\d.]+)", path)
    out = [(float(first.group(1)), float(first.group(2)))]
    out += [(float(x), float(y)) for x, y in re.findall(r"H([\d.]+)V([\d.]+)", path)]
    return out


def test_the_recordings_are_drawn_as_recorded(published):
    """The lines of the first figure, read back out of the page and set against every sample."""
    shown = build_watch.views(published)
    drawings = re.split(r'<div class="rec" role="img"', PAGE)[1:]
    assert len(drawings) == len(shown) == 3
    longest = max(published["runs"]["stalled"]["alerts"], key=lambda a: a["to"] - a["from"])
    assert shown[1]["from"] < longest["from"] < longest["to"] < shown[1]["to"] and shown[1]["to"] - shown[1]["from"] < 40
    for view, drawing in zip(shown, drawings):
        run = published["runs"][view["run"]]
        x0, x1 = view["from"], view["to"]
        paths = re.findall(r'<path class="ln" d="([^"]+)"/>', drawing)
        assert len(paths) == 2
        for path, values, top in zip(paths, (run["util"], run["open"]), (100, max(run["open"]))):
            line = steps(path)
            assert [x for x, _ in line] == sorted(x for x, _ in line)
            for t, v in zip(run["t"], values):
                if x0 <= t <= x1:
                    x = round(1000 * (t - x0) / (x1 - x0), 1)
                    height = [y for at, y in line if at <= x + 0.01][-1]
                    assert abs(height - (100 - 100 * v / top)) < 0.06, (view["name"], t, v)
        # every stall in view is shaded, in both drawings, from where it began
        inside = [a for a in run["alerts"] if a["to"] > x0 and a["from"] < x1]
        bands = re.findall(r'<rect class="band" x="([\d.]+)" y="0" width="([\d.]+)" height="100"><title>([^<]*)</title>', drawing)
        assert len(bands) == 2 * len(inside)
        for (x, width, title), a in zip(bands, inside):
            assert abs(float(x) - 1000 * (max(a["from"], x0) - x0) / (x1 - x0)) < 0.06
            assert f"the GPU idle for {a['idle_text']} s with {a['open']} request" in title and f"after {a['wait_text']} s" in title
        flags = re.findall(r'<i class="flag" style="left:([\d.]+)%"></i>', drawing)
        assert [float(f) for f in flags] == [round(100 * (a["fired"] - x0) / (x1 - x0), 2) for a in inside if x0 <= a["fired"] <= x1]
        assert f"Recorded on {run['day']} from {run['start_utc']} UTC: {run['timed_text']} measured seconds." in plain(drawing)
    assert len(re.findall(r'<i class="flag" style', drawings[0])) == 12 and '<rect class="band"' not in drawings[2] and 'class="flag" style' not in drawings[2]
    assert [v["name"] for v in shown] == ["the run that stalled", "its longest stall", "the same test a day later"]
    for v in shown:
        assert f">{v['name']}</label>" in PAGE


def test_each_result_stands_on_the_page(published):
    stalled, again, e = published["runs"]["stalled"], published["runs"]["again"], published["elsewhere"]
    # the stalls, one a row
    rows = folded_rows("Every stall as a table")
    assert len(rows) == len(stalled["alerts"])
    for i, (row, a) in enumerate(zip(rows, stalled["alerts"])):
        assert row == [str(i + 1), a["clock"], build_watch.mmss(a["from"]), f"{a['idle_text']} s", f"{a['wait_text']} s", str(a["open"])]
    assert max(float(r[3].split()[0]) for r in rows) == float(stalled["longest_text"])
    for words in (f"12 times in 6 minutes the GPU did nothing while requests were waiting. The longest stop lasted {stalled['longest_text']} seconds.",
                  f"In all, {stalled['idle_text']} of {stalled['timed_text']} measured seconds were lost ({stalled['idle_share_text']} %).",
                  f"The same server, model and test a day later: no stop at all. Repeats of the same test agreed within {again['spread_text']} %.",
                  f"“{published['rule']['summary']}”", "the rule speaks up 12 times, each time 2.0 seconds after a stall began: one alert for every stall, none missed",
                  f"and so it does over {e['aws']['timed_text']} measured seconds on the rented cloud cards",
                  f"also finds {e['cluster']['alerts']} shorter stalls (at most {e['cluster']['longest_text']} s) in {e['cluster']['timed_text']} measured seconds of the other {e['cluster']['stages']} runs",
                  "They are real, not false alarms: each one made a test slower.", "The rule above is one of 12.",
                  "5 call a person at once: " + " ".join(r["summary"] for r in published["rules"] if r["severity"] == "page"),
                  "The other 7 only leave a note, because they are a warning sign and not yet a failure: requests that queue without a break, answers that start late, "
                  "memory that is nearly full, storage that is slow, a card that runs hot.",
                  f"The second drawing shows the longest stall alone: the GPU falls from full use to nothing and stays there for {stalled['longest_text']} seconds while "
                  f"{max(stalled['alerts'], key=lambda a: a['to'] - a['from'])['open']} requests are open, and the mark shows where the rule would have spoken up, 2.0 seconds in.",
                  "Every rule has written test cases: one where it must speak up and one where it must stay quiet."):
        assert words in FLOW_TEXT, words
    assert float(published["rule"]["for_text"]) == 2.0 and stalled["seconds"] / 60 > 6
    # the words for the rules that only leave a note name what those rules are about
    notes = " ".join(r["summary"] for r in published["rules"] if r["severity"] == "warn")
    for about in ("queue", "time to first token", "cache", "storage", "85 °C"):
        assert about in notes, about
    longest = max(stalled["alerts"], key=lambda a: a["to"] - a["from"])
    inside = [(u, o) for t, u, o in zip(stalled["t"], stalled["util"], stalled["open"]) if longest["from"] + 0.5 <= t < longest["to"] - 0.5]
    assert inside and {u for u, _ in inside} == {0} and {o for _, o in inside} == {longest["open"]}           # nothing, and the same requests open, all the way through
    before = [u for t, u in zip(stalled["t"], stalled["util"]) if longest["from"] - 3 <= t < longest["from"] - 0.5]
    assert before and min(before) == 100                                                                      # from full use
    # how often the rule speaks up, as bars
    bars = re.findall(r'<span class="bar-name">([^<]*)</span><span class="bar-track"><i class="bar( look)?" style="width:([\d.]+)%"></i></span><span class="bar-val">([^<]*)</span>', PAGE)
    assert [(n, bool(look), w, v) for n, look, w, v in bars[:4]] == [
        ("The run that stalled", True, "100.0", "12 alerts"), ("The same test, a day later", False, "0.0", "no alert"),
        (f"{e['aws']['stages']} runs on rented cloud cards, {e['aws']['timed_text']} measured seconds", False, "0.0", "no alert"),
        (f"The other {e['cluster']['stages']} runs on the shared research cluster, {e['cluster']['timed_text']} measured seconds", False, f"{100 * e['cluster']['alerts'] / 12:.1f}", f"{e['cluster']['alerts']} alerts")]
    assert [(n, v) for n, _, _, v in bars[4:]] == [("Rules that call a person at once", "5"), ("Rules that only leave a note", "7")]
    # the rules and what is promised, as the rule file has them
    config = yaml.safe_load((ROOT / "observability" / "rules.yaml").read_text())
    rules = folded_rows("All 12 rules, and where to look first")
    assert [r[0] for r in rules] == [r["summary"] for r in config["rules"]] and [r[2] for r in rules] == [" ".join(r["first_look"].split()) for r in config["rules"]]
    assert [r[1] for r in rules] == ["calls a person" if r["severity"] == "page" else "leaves a note" for r in config["rules"]]
    for slo in config["slos"]:
        assert f"{slo['description']} Target: {100 * slo['objective']:.0f} % of the time." in FLOW_TEXT


def test_the_page_says_what_is_real_and_what_is_replayed():
    """As prominent as on the page this one replaces: in the first lines, in bold, in the captions and in what is not known."""
    sub = plain(re.search(r'<p class="sub">(.*?)</p>', PAGE, flags=re.S).group(1))
    assert sub.startswith("A real recording of a server that kept stopping") and "replayed over the recording" in sub
    flat = re.sub(r"\s+", " ", PAGE)
    assert "In this <b>real recording</b> from this project's measurements" in flat
    assert "<b>The recording is real; the alert is replayed over it afterwards.</b> At the time a person noticed, after the job had ended." in flat
    assert "Why the server stalled is not established." in ANSWER and flat.index("The recording is real") < flat.index("<figure>")
    assert CAPTIONS[0].startswith("Real recordings of one stage of the benchmark") and "they were added afterwards and are not part of the recording" in CAPTIONS[0]
    assert "run over the recordings afterwards. None of these alerts was raised at the time." in CAPTIONS[1]
    assert "moment the rule would have fired" in FLOW_TEXT
    for words in ("Why the server stalled is not established. The recording shows that the GPU was idle and that the time was lost in the program that hands work to it. It does not show what held that program.",
                  "lists the explanations, what speaks for and against each, and what would have to be recorded to decide",
                  "The rule on this page has not fired next to a live GPU server. The rules were written afterwards and checked against this recording and against a stand-in server.",
                  "They have since run next to a live server once, for seven minutes",
                  "the recorder worked and its counts matched the sender's, but the only rule that fired was the one for a server that is down. A stall like the one shown here did not happen in those minutes.",
                  "The alert here is replayed. At the time, a person noticed the problem after the job had ended, by seeing that one of three repeats of the same test had taken several times as long as the other two.",
                  "Nobody had seen those before the rule was run over the old records.",
                  "measured seconds with short pauses in between, during which no requests are open",
                  "GPU at work is the utilisation the card reports; requests open is counted from the load generator's records."):
        assert words in FLOW_TEXT, words
    assert "it was set aside from the measurements and kept" in FOLDED
    assert (ROOT / "incidents" / "2026-12-04-server-stalls.md").exists() and "blob/main/incidents/2026-12-04-server-stalls.md" in PAGE
    assert "#a40-one-run-on-a-real-server" in PAGE and "## a40/: one run on a real server" in (ROOT / "results" / "reliability" / "README.md").read_text()


def test_the_page_follows_the_plain_layout():
    layout(figures=3, sections=4, radios={"recording": 3}, svg=True)
    for heading in ("The GPU sat idle again and again while requests were waiting",
                    "One sentence that a program can check speaks up at every stall, and stays quiet where there is none",
                    "Every rule names one way a server can fail its users", "What is not known, and what is not built yet"):
        assert f">{heading}</h2>" in PAGE
    # the drawings stretch with the page: no fixed width, and no text inside them that would stretch too
    for drawing in re.findall(r"<svg.*?</svg>", PAGE, flags=re.S):
        assert 'viewBox="0 0 1000 100" preserveAspectRatio="none"' in drawing and "<text" not in drawing and " width=\"1000" not in drawing


def test_the_site_links_to_the_page():
    assert 'href="watch.html"' in (ROOT / "docs" / "index.html").read_text() and 'href="watch.html"' in (ROOT / "docs" / "drills.html").read_text()
    for target in ("index.html", "drills.html"):
        assert f'href="{target}"' in PAGE and (ROOT / "docs" / target).exists()
    assert "blob/main/observability/rules.yaml" in PAGE and "tree/main/results/raw" in PAGE and (ROOT / "observability" / "rules.yaml").exists()
    record = build_watch.build.__globals__["RAW"] / "_disturbed" / "h200" / "hermes3-llama3.1-8b__vllm"
    assert record.exists() and "results/raw/_disturbed/h200/hermes3-llama3.1-8b__vllm" in PAGE
    assert "python scripts/build_watch.py" in (ROOT / "docs" / "REPORT.md").read_text()
    private(PAGE, TEMPLATE, (ROOT / "scripts" / "build_watch.py").read_text())
