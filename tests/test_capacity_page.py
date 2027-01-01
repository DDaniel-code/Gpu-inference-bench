"""docs/capacity.html shows what the capacity records give, nothing typed in by hand, and says that the count of cards is arithmetic."""
from __future__ import annotations

import html
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import pytest

from capacity import plan

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "capacity"
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("build_capacity", ROOT / "scripts" / "build_capacity.py")
build_capacity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_capacity)

CARDS = ("a40", "a100")


PAGE = (ROOT / "docs" / "capacity.html").read_text()
TEMPLATE = (ROOT / "scripts" / "capacity_page.html").read_text()
CSS = (ROOT / "docs" / "assets" / "explain.css").read_text()
NUMBER = r"\d+(?:,\d{3})*(?:\.\d+)?"
CARD_NAMES = r"\b(A40|A100|H200|(16|8|4)(-bit| bits)?)(?![\w-])"          # the only figures the words may hold: names


def plain(text: str) -> str:
    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text)))


BODY = re.sub(r"<script[^>]*>.*?</script>", " ", PAGE[PAGE.index("<body>"):], flags=re.S)
FLOW = re.sub(r"<details>.*?</details>", " ", BODY, flags=re.S)      # what is read without opening anything
FOLDED = plain(" ".join(re.findall(r"<details>.*?</details>", BODY, flags=re.S)))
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


def numbers_of(data: dict) -> set[str]:
    known = set()
    for v in leaves(data):
        if isinstance(v, str):
            known.update(re.findall(NUMBER, v))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            known.add(str(v))
    return known


def folded_rows(summary: str) -> list[list[str]]:
    """The rows of the table in the folded block with this heading, as plain text."""
    block = BODY[BODY.index(summary):].split("</details>")[0]
    return [[plain(re.sub(r"</?b>", "", c)).strip() for c in re.findall(r"<td>(.*?)</td>", row, flags=re.S)] for row in re.findall(r"<tr>(.*?)</tr>", block, flags=re.S)[1:]]


@pytest.fixture(scope="module")
def published() -> dict:
    """The page's data, as the build script takes it from the records."""
    return json.loads(json.dumps(build_capacity.build()))


SCRIPT = (ROOT / "docs" / "assets" / "capacity.js").read_text()


@pytest.fixture(scope="module")
def reports() -> dict:
    return {c: json.loads((RAW / c / "report.json").read_text()) for c in CARDS}


def requests(card: str, run: str) -> list[dict]:
    return [json.loads(line) for line in (RAW / card / run / "requests.jsonl").read_text().splitlines()]


def test_the_page_is_current(published):
    assert PAGE == build_capacity.page(published), "run scripts/build_capacity.py"


def test_steps_are_the_reports(published, reports):
    assert [c["id"] for c in published["cards"]] == list(CARDS)
    for c in published["cards"]:
        rep = reports[c["id"]]
        assert (c["kept"], c["broke"]) == (rep["kept_rate"], rep["broke_rate"]) and not rep["kept_above_broken"]
        assert c["kept_text"] == f"{rep['kept_rate']:.2f}" and c["broke_text"] == f"{rep['broke_rate']:.2f}"
        assert len(c["runs"]) == len(rep["runs"])
        for shown, r in zip(c["runs"], rep["runs"]):
            assert (shown["rate"], shown["kept"]) == (r["rate"], r["kept"])
            assert (shown["first_share"], shown["answer_share"]) == (r["whole"]["first_token"], r["whole"]["answer"])
            # the chart's reading rule: the bar reaches the line exactly when the promise was kept
            assert (shown["answer_share"] >= published["promise"]["share"]) == shown["kept"]
            assert shown["answer_share"] <= shown["first_share"]
    promise = plan.load_promise()
    p = published["promise"]
    assert (float(p["first_text"]), float(p["answer_text"]), float(p["share_text"]), float(p["unanswered_text"])) == \
        (promise["first_token_s"], promise["answer_s"], 100 * promise["share"], 100 * promise["unanswered"])


def test_slider_is_the_plan(published, reports):
    d = published["demand"]
    assert 1 <= d["default"] <= d["max"] and d["spare"] == 1
    for c in published["cards"]:
        kept = reports[c["id"]]["kept_rate"]
        assert len(c["plan"]) == d["max"]
        for demand, row in enumerate(c["plan"], start=1):
            assert row["need"] == plan.cards(demand, kept)["to_keep_the_promise"] == math.ceil(demand / kept)
            assert 0 < row["used"] <= 100 and row["used"] == pytest.approx(100 * demand / (row["need"] * kept), abs=0.11)
            assert float(row["room_text"]) == pytest.approx(row["need"] * kept - demand, abs=0.051)
            assert row["need"] == 1 or (row["need"] - 1) * kept < demand          # one card fewer would be beyond the measured rate


def test_what_breaking_looks_like(published, reports):
    """The bars of section 4 are the records, and its sentences hold."""
    limit = published["promise"]["answer_s"]
    by = {}
    for c in published["cards"]:
        for shown, r in zip(c["runs"], reports[c["id"]]["runs"]):
            end = [x for x in requests(c["id"], r["run"]) if x["t_due"] >= r["seconds"] * 2 / 3]
            assert shown["wait_s"] == pytest.approx(sum(x["ttft_from_due_s"] for x in end) / len(end), abs=0.006)
            assert shown["wait_s"] + shown["write_s"] == pytest.approx(sum(x["e2e_from_due_s"] for x in end) / len(end), abs=0.011)
            by[(c["id"], "kept" if r["rate"] == c["kept"] else "broke" if r["rate"] == c["broke"] else r["rate"])] = shown
    for c in CARDS:
        assert by[(c, "kept")]["wait_s"] + by[(c, "kept")]["write_s"] < limit < by[(c, "broke")]["wait_s"] + by[(c, "broke")]["write_s"]
        assert by[(c, "broke")]["wait_s"] + by[(c, "broke")]["write_s"] <= published["time_axis"]["max"]
    a40, a100 = by[("a40", "broke")], by[("a100", "broke")]
    assert a40["first_share"] > 0.99 and a40["wait_s"] < 1 and a40["write_s"] > limit      # began at once, wrote too slowly
    assert a100["wait_s"] > 2 and a100["write_s"] < limit                                  # waited before the answer began


def test_the_places_were_full(published):
    """"All 256 places were taken" comes from the server's own log, not from a guess about its settings."""
    say, cards = published["say"], {c["id"]: c for c in published["cards"]}
    assert say["queue_card"] == "A100"
    logs = {c: build_capacity.server_log(c, 2026) for c in CARDS}
    everything = logs["a40"] + logs["a100"]
    assert max(x["running"] for x in everything) == say["places"] == 256
    waiting = [x for x in everything if x["waiting"] > 0]
    assert waiting and all(x["running"] >= 0.97 * say["places"] for x in waiting)          # nobody waits while places are free
    assert max(x["memory"] for x in everything) <= int(say["memory_text"])                 # and memory was not what ran out
    for c in CARDS:
        # the log's clock is read right: every step has its lines, and work only shows up inside the steps' times
        assert all(r["log_running"] > 0 for r in cards[c]["runs"])
        assert all(r["log_waiting"] == 0 for r in cards[c]["runs"] if r["kept"])
    a40, a100 = ([r for r in cards[c]["runs"] if not r["kept"]] for c in CARDS)
    assert a40[0]["log_waiting"] == 0 and a40[0]["log_running"] < say["places"]
    assert a100[0]["log_waiting"] > 0 and a100[0]["held_back"] == 0
    assert a40[1]["log_running"] == say["places"] and a40[1]["held_back"] > 0              # one step further the rest waited in the sender


def test_the_shortcut(published):
    say, cards = published["say"], {c["id"]: c for c in published["cards"]}
    assert cards["a100"]["peak"] < cards["a100"]["kept"] and cards["a40"]["peak"] > cards["a40"]["kept"]
    assert cards["a100"]["open_at_kept"] > cards["a100"]["peak_open"]
    for c in CARDS:
        assert say["by_peak"][c] == math.ceil(say["compared"] / cards[c]["peak"]) and say["by_promise"][c] == cards[c]["plan"][say["compared"] - 1]["need"]
        assert max(cards[c]["peak"], cards[c]["kept"]) <= published["rate_axis"]["max"]
    assert say["by_peak"]["a40"] == say["by_promise"]["a40"] and say["by_peak"]["a100"] != say["by_promise"]["a100"]     # "right for one card and wrong for the other"
    assert float(say["ratio_text"]) == pytest.approx(cards["a100"]["kept"] / cards["a40"]["kept"], abs=0.05)


def test_the_page_has_no_numbers_of_its_own(published):
    # the words: no figure typed in, only the names of the cards
    body = re.sub(r"<head>.*?</head>", "", TEMPLATE, flags=re.S)
    assert set(re.findall(r"\{\{([a-z0-9_]+)\}\}", body)) and "{{" not in PAGE
    words = re.sub(r"\b(A40|A100|H200)\b", " ", plain(re.sub(r"\{\{[a-z0-9_]+\}\}", " ", body)))
    assert not re.search(r"\d", words), re.findall(r"\S*\d\S*", words)
    # the page: every number in its text is a number of the data
    printed = set(re.findall(NUMBER, re.sub(r"\b(A40|A100|H200)\b", " ", TEXT)))
    assert printed - numbers_of(published) == set(), sorted(printed - numbers_of(published))
    assert len(printed) > 90
    # the script holds no figure of the records either: it shows a line of the plan that the page carries
    assert not re.findall(r"\d{2,}|\d\.\d", SCRIPT)


def test_the_slider_shows_the_plan_and_the_page_reads_without_it(published):
    """The one script of the page moves the slider. It does no arithmetic and fetches nothing, and the count is on the page without it."""
    dm, cards = published["demand"], published["cards"]
    assert re.findall(r"<script[^>]*>", PAGE) == ['<script src="assets/capacity.js">'] and " on" + "input=" not in PAGE
    assert len(SCRIPT.splitlines()) <= 40 and not re.search(r"fetch|XMLHttpRequest|import|https?:|eval|innerHTML|document\.write|localStorage|cookie", SCRIPT)
    assert not re.search(r"Math\.|[*/%]", re.sub(r"/\*.*?\*/", "", SCRIPT, flags=re.S))                 # it adds nothing up; the spare is the difference of two numbers it is given
    # the slider is hidden until the script shows it, and stands at the number the figure is built for
    assert f'<input type="range" id="demand" min="1" max="{dm["max"]}" step="1" value="{dm["default"]}" hidden>' in PAGE and "input.hidden = false" in SCRIPT
    assert f'<output id="demand-out" for="demand">{dm["default"]}</output>' in PAGE
    # every line of the plan is in the page, as the report's planning program gives it
    plans = [json.loads(html.unescape(x)) for x in re.findall(r'data-plan="([^"]+)"', PAGE)]
    assert plans == [[[p["need"], p["need"] + dm["spare"], p["used_text"], p["room_text"]] for p in c["plan"]] for c in cards]
    # and the line for the number it opens with is written out, with a square for every card
    blocks = re.findall(r'<div class="count" data-plan="[^"]+">(.*?)</div>', PAGE, flags=re.S)
    for c, block in zip(cards, blocks):
        p = c["plan"][dm["default"] - 1]
        assert block.count('<i class="box"></i>') == p["need"] and block.count('<i class="box light"></i>') == dm["spare"]
        assert plain(block).split() == (f"{c['short']} up to {c['kept_text']} requests a second each {p['need']} + {dm['spare']} spare = {p['need'] + dm['spare']} cards · "
                                        f"{p['used_text']} % of the load that kept the promise, room for {p['room_text']} more requests a second").split()
    # other numbers of requests are in a table that needs no script
    step = build_capacity.TABLE_STEP
    assert folded_rows("The count for other numbers of requests") == [[str(n), *[f"{c['plan'][n - 1]['need']} + {dm['spare']} spare" for c in cards]] for n in range(step, dm["max"] + 1, step)]
    assert "The slider needs a script; without one the figure stays at" in FLOW_TEXT


def test_each_result_stands_on_the_page(published):
    """Read back out of the page, result by result, and set against the data."""
    cards, pr = published["cards"], published["promise"]
    steps = folded_rows("Every step as a table")
    assert steps == [[c["short"], r["rate_text"], r["requests_text"], r["first_text"], r["answer_text"], r["end_answer_text"], r["answer_p95_text"], "kept" if r["kept"] else "broken"]
                     for c in cards for r in c["runs"]]
    log = folded_rows("What the server's log showed at every step")
    assert log == [[c["short"], r["rate_text"], str(r["open_peak"]), str(r["log_running"]), str(r["log_waiting"]), str(r["held_back"]), str(r["log_memory"])] for c in cards for r in c["runs"]]
    promise = [[plain(c).strip() for c in re.findall(r"<td>(.*?)</td>", row, flags=re.S)][:2] for row in re.findall(r"<tr>(.*?)</tr>", FLOW[FLOW.index('id="promise"'):FLOW.index('id="limit"')], flags=re.S)[1:]]
    assert promise == [["The first word", f"within {pr['first_text']} seconds, for at least {pr['share_text']} % of requests"],
                       ["The whole answer", f"within {pr['answer_text']} seconds, for at least {pr['share_text']} % of requests"],
                       ["No answer at all", f"for at most {pr['unanswered_text']} % of requests"]]
    # the figures: every step's share in time, the two steps of each card around its limit, the old peak beside the kept load
    for c in cards:
        for r in c["runs"]:
            assert (f'<span class="bar-name">{r["rate_text"]} requests a second: {"kept" if r["kept"] else "broken"}</span><span class="bar-track"><i class="bar{"" if r["kept"] else " look"}" '
                    f'style="width:{100 * r["answer_share"]:.1f}%"></i>') in FLOW
            assert f'<span class="bar-val">{r["answer_text"]} % in time</span>' in FLOW
        for rate, word in ((c["kept"], "kept"), (c["broke"], "broken")):
            r = next(x for x in c["runs"] if x["rate"] == rate)
            assert f'{c["short"]}, {r["rate_text"]} requests a second: {word}</span>' in FLOW and f'<span class="bar-val">{r["whole_text"]} s in all</span>' in FLOW
        assert f'earlier peak figure, with {c["peak_open"]} requests kept open</span>' in FLOW and f'promise kept at, with up to {c["open_at_kept"]} open</span>' in FLOW
        assert f'<span class="bar-val">{c["peak_text"]}</span>' in FLOW and f'<span class="bar-val">{c["kept_text"]}</span>' in FLOW
    # the dashed lines: the promised share in the first figure, the promised time in the other
    assert FLOW.count(f'<i class="ref" style="left:{100 * pr["share"]:.1f}%"></i>') == sum(len(c["runs"]) for c in cards)
    assert FLOW.count(f'<i class="ref" style="left:{100 * pr["answer_s"] / published["time_axis"]["max"]:.1f}%"></i>') == 2 * len(cards)


def test_what_the_page_does_not_show_is_said(published):
    """That the count is arithmetic is said in the short answer, in the section's heading and under its figure; every other limit is in the text that is read without opening anything."""
    say, a, b = published["say"], *published["cards"]
    answer = plain(re.search(r'<aside class="answer".*?</aside>', PAGE, flags=re.S).group())
    assert "arithmetic on one card's measurement, not a measurement of several cards" in answer and "Every step was run once, on one card of each kind." in answer
    assert ">The number of cards is arithmetic on one card's limit, not a measurement of several cards</h2>" in PAGE
    cards_section = plain(re.search(r'<section id="cards".*?</section>', FLOW, flags=re.S).group())
    assert ("This is arithmetic on one card's measurement, not a measurement of several cards. Only one card was ever measured at a time. "
            "The count assumes that requests are spread evenly over the cards, which was never tested here; if they are not, more cards may be needed.") in cards_section
    for words in ("Every step was run once, on one card of each kind", "there is no price here", "This project has no hourly price for these cards", "Fewer cards does not mean less money",
                  "Only one card was ever measured at a time", "All requests were one kind", "A rush at noon was not tried", "The H200.", "They are not taken from a real service",
                  "a stricter promise needs more cards", "Where exactly was not measured, so everything below uses the lower one",
                  "A card that is close to the full load has no room for a busy minute", "with more places was not tried", "that is a guess, not a measurement",
                  "This may not be a difference between the two cards", f"Memory was not the reason: at most {say['memory_text']} % of the room for running answers was in use",
                  "It does not say whether anybody waited too long, and it depends on how many requests were kept open",
                  "the peak itself does not say which", f"about {say['ratio_text']} times the load"):
        assert words in FLOW_TEXT, words
    for words in ("A step counts as kept only if its last third kept the promise as well and answers were not getting slower and slower",
                  "so short peaks between two lines are not seen", "averages of the requests that were due in the last third of each step",
                  "The percentage in the figure leaves out the spare", "which was set to the server's number of places"):
        assert words in FOLDED, words
    # the sentences about the steps past the limit are the data
    broke = {c["id"]: next(r for r in c["runs"] if r["rate"] == c["broke"]) for c in (a, b)}
    kept = {c["id"]: next(r for r in c["runs"] if r["rate"] == c["kept"]) for c in (a, b)}
    assert f"{broke['a40']['answer_text']} % of whole answers were in time on the A40 and {broke['a100']['answer_text']} % on the A100" in FLOW_TEXT
    assert f"first word in time for {broke['a40']['first_text']} % of requests at {a['broke_text']} a second" in FLOW_TEXT
    assert f"up to {broke['a40']['log_running']} answers in progress and nobody waiting" in FLOW_TEXT and broke["a40"]["log_waiting"] == 0
    assert f"took {broke['a40']['write_text']} seconds on average, against {kept['a40']['write_text']} at the step before" in FLOW_TEXT
    assert f"{broke['a100']['wait_text']} seconds on average near the end" in FLOW_TEXT
    assert f"never worked on more than {say['places']} requests at once. At {b['broke_text']} a second all those places were taken and up to {broke['a100']['log_waiting']} requests waited for one" in FLOW_TEXT
    after = a["runs"][a["runs"].index(broke["a40"]) + 1]
    assert f"at {after['rate_text']} requests a second, the A40 also had {say['places']} requests in progress" in FLOW_TEXT and after["first_share"] < published["promise"]["share"]
    assert f"the peak would give {say['by_peak']['a40']} × A40 and {say['by_peak']['a100']} × A100; the promise gives {say['by_promise']['a40']} and {say['by_promise']['a100']}, without spares" in FLOW_TEXT


def test_the_page_follows_the_plain_layout():
    # the browser asks nobody but this site for anything
    assert re.findall(r'<link[^>]+href="([^"]+)"', PAGE) == ["assets/explain.css"] and not re.search(r"<(img|iframe|video|audio|object|embed|source|svg)\b", PAGE)
    assert "site.css" not in PAGE and not (ROOT / "docs" / "data" / "capacity-data.js").exists() and "javascript:" not in PAGE
    # in what is read without opening anything: one figure a section, one table of three columns, at most three paragraphs
    assert FLOW.count("<figure>") == FLOW.count("<figcaption>") == 5 and BODY.count('<p class="num"></p>') == 6 and FLOW.count("<table") == 1
    for tab in re.findall(r"<table.*?</table>", FLOW, flags=re.S):
        assert max(row.count("<th>") + row.count("<td>") for row in tab.split("<tr>")[1:]) <= 4
    for tab in re.findall(r"<table.*?</table>", BODY, flags=re.S):
        assert ("wide" in tab.split(">")[0]) == (max(row.count("<th>") for row in tab.split("<tr>")[1:]) > 4)
    for section in re.findall(r"<section id=.*?</section>", FLOW, flags=re.S):
        assert len(re.findall(r"<p>", section)) <= 3, section[:60]
    prose = plain(re.sub(r"<figure>.*?</figure>|<details>.*?</details>", " ", BODY, flags=re.S))
    captions = plain(" ".join(re.findall(r"<figcaption>.*?</figcaption>", FLOW, flags=re.S)))
    assert 1200 <= len(prose.split()) + len(captions.split()) <= 1500, len(prose.split()) + len(captions.split())
    assert PAGE.index('class="answer"') < PAGE.index("In plain words") < PAGE.index("<figure>")
    for heading in ("The promise is about the wait, not about the card", "Each card kept the promise up to a load, and one step further broke it",
                    "The number of cards is arithmetic on one card's limit, not a measurement of several cards",
                    "Past the limit one card wrote too slowly, and on the other requests queued",
                    "Dividing by the peak speed was right for one card and wrong for the other", "What this does not show"):
        assert f">{heading}</h2>" in PAGE


def test_the_site_links_to_the_page():
    assert 'href="capacity.html"' in (ROOT / "docs" / "index.html").read_text()
    for target in ("index.html", "drills.html", "compress.html"):
        assert f'href="{target}"' in PAGE and (ROOT / "docs" / target).exists()
    assert "blob/main/results/capacity/README.md" in PAGE and "blob/main/capacity/README.md" in PAGE
    assert (ROOT / "results" / "capacity" / "README.md").exists() and (ROOT / "capacity" / "README.md").exists()
    assert "python scripts/build_capacity.py" in (ROOT / "docs" / "REPORT.md").read_text()
    for text in (PAGE, TEMPLATE, SCRIPT, (ROOT / "scripts" / "build_capacity.py").read_text()):
        assert not re.search("/proj" + "ects/|/work" + r"/hdd|/" + r"u/|\bgpu[a-e][0-9]{2,3}\b|<root>|<home>", text)
