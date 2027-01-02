"""docs/drills.html shows what the drill records give, nothing typed in by hand, and says that the server was a stand-in."""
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
spec = importlib.util.spec_from_file_location("build_drills", ROOT / "scripts" / "build_drills.py")
build_drills = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_drills)

PAGE = (ROOT / "docs" / "drills.html").read_text()
TEMPLATE = (ROOT / "scripts" / "drills_page.html").read_text()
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
    assert not (ROOT / "docs" / "assets" / "drills.js").exists() and not (ROOT / "docs" / "data" / "drills-data.js").exists()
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


RUN = ROOT / "results" / "reliability" / "stub"


@pytest.fixture(scope="module")
def published() -> dict:
    """The page's data, as the build script takes it from the records."""
    return json.loads(json.dumps(build_drills.build()))


@pytest.fixture(scope="module")
def records() -> list[dict]:
    return [json.loads(line) for line in (RUN / "incidents.jsonl").read_text().splitlines()]


def test_the_page_is_current(published):
    assert PAGE == build_drills.page(published), "run scripts/build_drills.py"


def test_recorded_drills_are_complete(records):
    """What the page and the README say about the recorded run."""
    faults = [r["fault"] for r in records]
    assert sorted(set(faults)) == ["errors", "hang", "kill", "memory-held", "slow"] and all(faults.count(f) == 5 for f in set(faults))
    assert all(r["engine"] == "stub" and r["healthy_before"] and r["detected"] and r["recovered"] and not r["gave_up"] for r in records)
    assert all(r["verified_requests"] == 3 and 0 <= r["mttd_s"] < r["mttr_s"] for r in records)
    assert all(abs(sum(r["phases"].values()) - r["mttr_s"]) < 0.01 for r in records)        # the parts of the recovery add up
    assert all(r["load"]["failed_after_recovery"] == 0 and r["load"]["due_after_recovery"] > 0 for r in records)
    assert all(r["load"]["failed_during_incident"] >= 1 for r in records)                # every fault was felt by the users
    assert all(r["restarts_failed"] >= 1 for r in records if r["fault"] == "memory-held")
    assert all(r["restarts_failed"] == 0 for r in records if r["fault"] != "memory-held")
    phases = [r["phase_s"] for r in records if r["fault"] == "kill"]
    assert max(phases) - min(phases) > 0.15                                               # not all at the same point of the probe rhythm


def test_page_data_is_the_records(published, records):
    assert published["totals"]["drills"] == len(records) == sum(len(f["runs"]) for f in published["faults"])
    assert published["totals"]["detected"] == published["totals"]["recovered"] == len(records) and published["totals"]["failed_after"] == 0
    for f in published["faults"]:
        mine = [r for r in records if r["fault"] == f["key"]]
        assert [(run["mttd"], run["mttr"]) for run in f["runs"]] == [(r["mttd_s"], r["mttr_s"]) for r in mine]
        assert all(run["mttr"] <= published["axis_max"] for run in f["runs"]) and f["noticed_as"] and f["what"]
        assert "{" not in f["what"] + f["noticed_as"]
    by_key = {f["key"]: f for f in published["faults"]}
    assert published["quickest"]["name"] in (by_key["kill"]["name"], by_key["memory-held"]["name"])
    assert published["slowest"]["name"] == by_key["hang"]["name"]


def test_the_page_has_no_numbers_of_its_own(published):
    # the words: no figure typed in
    body = re.sub(r"<head>.*?</head>", "", TEMPLATE, flags=re.S)
    assert set(re.findall(r"\{\{([a-z0-9_]+)\}\}", body)) and "{{" not in PAGE
    words = plain(re.sub(r"\{\{[a-z0-9_]+\}\}", " ", body))
    assert not re.search(r"\d", words), re.findall(r"\S*\d\S*", words)
    # the page: every number in its text is a number of the data
    printed = set(re.findall(NUMBER, TEXT))
    assert printed - numbers_of(published) == set(), sorted(printed - numbers_of(published))
    assert len(printed) > 60
    say = build_drills.picked(published)
    assert (say["drills"], say["n_faults"], say["repeats"], say["fail_after"], say["verify"]) == ("25", "five", "five", "two", "three")


def test_each_result_stands_on_the_page(published, records):
    """Read back out of the page, drill by drill, and set against the records."""
    rows = folded_rows("Every drill as a table")
    names = {f["key"]: f["name"] for f in published["faults"]}
    assert len(rows) == len(records) == 25
    count = {}
    for row, r in zip(rows, records):
        count[r["fault"]] = count.get(r["fault"], 0) + 1
        p = r["phases"]
        assert row[:3] == [names[r["fault"]], str(count[r["fault"]]), f"{r['mttd_s']:.1f} s"] and row[4] == f"{r['mttr_s']:.1f} s"
        assert row[5:] == [f"{p['stop_s'] + p['start_s']:.1f} s", f"{p['first_answer_s'] + p['verify_s']:.1f} s", str(r["restarts_failed"]),
                           f"{r['load']['failed_during_incident']} of {r['load']['due_during_incident']}"]
    assert {row[3] for row in rows} == {"program gone", "no answer in time", "error message", "answer too slow"}
    # the first figure: one thin bar a drill, its first part the time until the fault was noticed
    top = published["axis_max"]
    tracks = re.findall(r'<span class="bar-track stack thin" title="([^"]*)">(.*?)</span>', PAGE)
    assert len(tracks) == 25 and FLOW.count('<span class="runs"') == 5
    for (title, segs), r in zip(tracks, records):
        parts = re.findall(r'<i class="seg (\w+)" style="width:([\d.]+)%"></i>', segs)
        assert abs(sum(float(w) for _, w in parts) - 100 * r["mttr_s"] / top) < 0.05
        if r["mttd_s"] >= 0.05:
            assert parts[0] == ("look", f"{100 * r['mttd_s'] / top:.2f}")
        assert ("light" in [k for k, _ in parts]) == (r["restarts_failed"] > 0) and parts[-1][0] == "main"
        assert f"noticed after {r['mttd_s']:.1f} s" in title and f"after {r['mttr_s']:.1f} s" in title
    for f in published["faults"]:
        assert f"{f['mttd_text']} s to notice {f['mttr_text']} s to answer again" in FLOW_TEXT and f"{f['name']}. {f['what']}" in FLOW_TEXT
    assert f"the full width is {top} seconds" in CAPTIONS[0]
    # the second: the middle time to notice, the slowest marked
    late = published["slowest"]
    longest = max(f["mttd"] for f in published["faults"])
    bars = re.findall(r'<span class="bar-name">([^<]*)</span><span class="bar-track"><i class="bar( look)?" style="width:([\d.]+)%"></i></span><span class="bar-val">([^<]*)</span>', PAGE)
    assert [(n, bool(look), w, v) for n, look, w, v in bars] == [(f["name"], f["name"] == late["name"], f"{100 * f['mttd'] / longest:.1f}", f"{f['mttd_text']} s") for f in published["faults"]]
    # the third: what the ordinary requests got
    load = [r["load"] for r in records]
    during, failed, after = (sum(x[k] for x in load) for k in ("due_during_incident", "failed_during_incident", "due_after_recovery"))
    assert f"{failed:,} of {during:,} without an answer" in FLOW_TEXT and f"0 of {after:,} without an answer" in FLOW_TEXT
    assert f"not one of the {after:,} ordinary requests that arrived afterwards failed. While the incidents lasted, {failed:,} of {during:,} got no answer." in FLOW_TEXT
    assert f'<i class="seg look" style="width:{100 * failed / during:.2f}%"></i>' in PAGE
    held = [r for r in records if r["restarts_failed"]]
    assert f"{sum(r['restarts_failed'] for r in held)} restarts failed in those {build_drills.WORDS[len(held)]} drills, and all {build_drills.WORDS[len(held)]} recovered" in FLOW_TEXT
    quick, slow = published["quickest"], published["slowest"]
    assert f"noticed in about {quick['mttd_text']} s. One that is still there but no longer answers takes about {slow['mttd_text']} s" in FLOW_TEXT
    setup = json.loads((RUN / "report.json").read_text())["setup"]
    policy = setup["policy"]
    assert f"No answer within {policy['probe_timeout_s']:g} s, an error message, or an answer slower than {policy['slow_s']:g} s counts as a bad answer. Two bad answers in a row count as broken" in FLOW_TEXT
    assert policy["fail_after"] == 2 and policy["verify_requests"] == 3 and policy["max_restarts"] == 5
    assert f"For {setup['options']['hold_s']:g} seconds every attempt to start the server again failed." in FLOW_TEXT
    assert f"{setup['options']['load_rate']:g} ordinary requests a second arrived throughout. The supervisor asks every {policy['interval_s']:g} s and waits {policy['probe_timeout_s']:g} s" in FOLDED


def test_the_page_says_that_the_server_was_a_stand_in():
    """As prominent as on the page this one replaces: in the first lines, in bold, and in what it does not show."""
    sub = plain(re.search(r'<p class="sub">(.*?)</p>', PAGE, flags=re.S).group(1))
    assert sub.startswith("A stand-in server was broken 25 times")
    assert "<b>The server here is a stand-in</b>: a small program that behaves like" in re.sub(r"\s+", " ", PAGE)
    assert "The server here is a stand-in : a small program that behaves like an AI server, on a laptop, with no GPU." in ANSWER
    assert "So the times say how well the watching works, not how long a real model takes to come back." in ANSWER
    assert "On the one real server tried since, answering again took far longer." in ANSWER
    assert "which ran against the stand-in server on 2026-12-08 (UTC)" in FLOW_TEXT
    assert len(CAPTIONS) == 3 and all("against the stand-in server" in c for c in CAPTIONS)
    assert PAGE.index("The server here is a stand-in") < PAGE.index("<figure>")
    for words in ("No GPU and no real model were involved in the drills on this page.", "The stand-in server starts in about a second.",
                  "Three of the faults have since been made once on a real server on one GPU, one or two times each",
                  "A killed server was noticed nearly as fast as here (the watcher there looks half as often).",
                  "A frozen one took longer to notice, because the watcher there waits longer for each answer before it calls it missing.",
                  "Answering again took far longer than here, and nearly all of it was the model loading again.",
                  "Those are single values from one hour on one machine, not the spread shown above.",
                  "Only three of the five faults can be made on a real server today.", "Errors and slow answers are switches built into the stand-in",
                  "on the real server the first restart then failed for lack of memory and the second worked",
                  "it is not a server that runs out of memory while it works", "The supervisor knows one remedy.",
                  "it stops and records that it gave up", "The faults are clean.", "Real failures are often partial, slow to build up, or two at once.",
                  "That case is not among the drills above, in which a restart did repair the fault.",
                  "A shorter time limit would notice sooner and would also raise false alarms whenever the server is merely busy.",
                  "The moment of each fault was picked so that it did not line up with the supervisor's rhythm." ):
        assert words in TEXT, words
    assert "The moment of each fault" in FOLDED and "Three of the faults have since" in FLOW_TEXT
    assert "#a40-one-run-on-a-real-server" in PAGE and "## a40/: one run on a real server" in (ROOT / "results" / "reliability" / "README.md").read_text()


def test_the_page_follows_the_plain_layout():
    layout(figures=3, sections=4, radios={}, svg=False)
    for heading in ("Every fault was noticed, and the server answered again without anyone stepping in",
                    "A server that disappears is noticed at once; one that stops answering takes seconds",
                    "Running again is not the same as working again", "What this does not show"):
        assert f">{heading}</h2>" in PAGE


def test_the_site_links_to_the_page():
    assert 'href="drills.html"' in (ROOT / "docs" / "index.html").read_text() and 'href="drills.html"' in (ROOT / "docs" / "watch.html").read_text()
    for target in ("index.html", "watch.html"):
        assert f'href="{target}"' in PAGE and (ROOT / "docs" / target).exists()
    assert "blob/main/results/reliability/README.md" in PAGE and "tree/main/reliability" in PAGE and (ROOT / "reliability" / "drills.py").exists()
    assert "python scripts/build_drills.py" in (ROOT / "docs" / "REPORT.md").read_text()
    private(PAGE, TEMPLATE, (ROOT / "scripts" / "build_drills.py").read_text())


def test_report_file_matches_the_records(records):
    from reliability import drills

    stored = json.loads((RUN / "report.json").read_text())
    assert stored["faults"] == json.loads(json.dumps(drills.report(records)))
    assert "on the stub server" in (RUN / "report.md").read_text().splitlines()[0]
