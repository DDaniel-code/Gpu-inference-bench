"""docs/compress.html shows what the compression records give, nothing typed in by hand, and says what the records do not show."""
from __future__ import annotations

import html
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest
import yaml

from gpubench import compress

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw_compress"
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("build_compress", ROOT / "scripts" / "build_compress.py")
build_compress = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_compress)

CARDS = ("a40", "a100")
NAMES = ("qwen2.5-7b", "qwen2.5-7b-gptq-int8", "qwen2.5-7b-gptq-int4")
PLAN = yaml.safe_load((ROOT / "configs" / "plan_compress.yaml").read_text())


PAGE = (ROOT / "docs" / "compress.html").read_text()
TEMPLATE = (ROOT / "scripts" / "compress_page.html").read_text()
CSS = (ROOT / "docs" / "assets" / "explain.css").read_text()
NUMBER = r"\d+(?:,\d{3})*(?:\.\d+)?"


def plain(text: str) -> str:
    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text)))


BODY = PAGE[PAGE.index("<body>"):]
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


@pytest.fixture(scope="module")
def published() -> dict:
    """The page's data, as the build script takes it from the records."""
    return json.loads(json.dumps(build_compress.build()))


@pytest.fixture(scope="module")
def reports() -> dict:
    """card -> version -> the row of the stored report"""
    return {c: {v["model"]: v for v in json.loads((RAW / c / "report.json").read_text())["variants"]} for c in CARDS}


def test_the_page_is_current(published):
    assert PAGE == build_compress.page(published), "run scripts/build_compress.py"


def test_page_data_is_the_reports(published, reports):
    assert [c["id"] for c in published["cards"]] == list(CARDS) and [v["key"] for v in published["variants"]] == list(NAMES)
    assert [v["bits"] for v in published["variants"]] == [16, 8, 4] and published["judge"] == "a40"
    for v in published["variants"]:
        assert v["weights_gb"] == pytest.approx(reports["a40"][v["key"]]["weights_gib"] * 2**30 / 1e9, abs=0.006)
        assert reports["a40"][v["key"]]["weights_gib"] == reports["a100"][v["key"]]["weights_gib"]
        assert "{" not in v["what"]
    total = {c["id"]: c["memory_gb"] for c in published["cards"]}
    assert len(published["memory"]) == 6
    for m in published["memory"]:
        rep = reports[m["card"]][m["variant"]]
        assert m["room_tokens"] == rep["cache_tokens"]
        assert m["room_gb"] == pytest.approx(rep["cache_tokens"] * compress.KV_BYTES / 1e9, abs=0.006)
        # the three parts of a bar are the whole card, and none is negative
        assert m["weights_gb"] + m["room_gb"] + m["rest_gb"] == pytest.approx(total[m["card"]], abs=0.02) and m["rest_gb"] > 0
    assert len(published["speed"]) == 2 * 3 * 7 and len(published["loads"]) == 7
    for s in published["speed"]:
        cell = reports[s["card"]][s["variant"]]["cells"][s["load"]]
        assert s["tok_s"] == pytest.approx(cell["tok_s"], abs=0.06)
        if s["variant"] == NAMES[0]:
            assert s["ratio"] is None and s["ratio_text"] is None
        else:
            assert s["ratio"] == pytest.approx(cell["ratio"], abs=0.001) and s["verdict"] == cell["verdict"]
            assert s["ratio"] <= published["speed_axis"]["max"]
            assert (s["verdict"] == "slower") == ("slower" in s["change_text"] and s["ratio"] < 1 - PLAN["compare"]["speed_margin"])
    for a in published["answers"]:
        rep = reports[a["card"]][a["variant"]]
        assert a["again_letters"] == rep["changed_by_itself"]["letter_changed"]
        if a["is_base"]:
            assert "lost" not in a
            continue
        got = rep["answers"]
        assert (a["lost"], a["gained"], a["net"], a["letters"]) == (got["lost"], got["gained"], got["net_lost"], got["letter_changed"])
        assert a["right"] == got["correct_after"] and max(a["lost"], a["gained"]) <= published["answers_axis"]["max"]
        assert float(a["high_text"]) == pytest.approx(100 * got["interval"][1], abs=0.05)
        assert float(a["would_show_text"]) == pytest.approx(100 * got["would_show"], abs=0.05)
    assert len(published["expected"]) == sum(len(reports["a40"][n]["expected"]) for n in NAMES[1:])
    for e in published["expected"]:
        assert e["held"] == all(v == "as expected" for v in e["verdict"].values())


def test_the_second_round_is_counted_from_the_records(published):
    """The page says which round it uses and what the other one gives."""
    def right(card: str, name: str, file: str) -> dict:
        return {r["id"]: r["correct"] for r in compress.jsonl(RAW / card / f"{name}__vllm" / file)}

    for card in CARDS:
        short = next(c["short"] for c in published["cards"] if c["id"] == card)
        say = published["say"]["second"][short]
        for i, name in enumerate(NAMES):
            first, second = right(card, name, "quality.jsonl"), right(card, name, "quality_pass2.jsonl")
            assert (say["right"][i], say["right_again"][i]) == (sum(first.values()), sum(second.values()))
            if i:
                base = right(card, NAMES[0], "quality_pass2.jsonl")
                lost = sum(base[q] and not second[q] for q in base)
                gained = sum(second[q] and not base[q] for q in base)
                assert say["second_net"][i - 1] == lost - gained
    assert published["say"]["second"]["A100"]["right"][0] != published["say"]["second"]["A100"]["right_again"][0]   # the page says they differ


def test_what_the_page_says_in_words(published, reports):
    say = published["say"]
    packed = NAMES[1:]
    alone = [reports[c][n]["cells"]["short/1"]["ratio"] for c in CARDS for n in packed]
    crowd = [reports[c][n]["cells"]["short/64"]["ratio"] for c in CARDS for n in packed]
    assert (float(say["alone_low"]), float(say["alone_high"])) == (pytest.approx(min(alone), abs=0.05), pytest.approx(max(alone), abs=0.05))
    assert (float(say["crowd_low"]), float(say["crowd_high"])) == (pytest.approx(min(crowd), abs=0.05), pytest.approx(max(crowd), abs=0.05))
    assert max(crowd) < min(alone)                                               # "little of that was left"
    for card, short in (("a40", "A40"), ("a100", "A100")):
        cell = reports[card][packed[0]]["cells"]["long/16"]
        assert cell["verdict"] == "slower" and int(say["heavy_slower"][short]) == round(100 * (1 - cell["ratio"]))
    assert not say["any_seen"]                                                   # "No loss of right answers was seen"
    assert say["right"] == [387, 386, 389] and say["letters"][1] > 3 * say["again_most"]    # "not chance"
    assert say["changed"][1] == say["lost"][1] + say["gained"][1]
    # every missed range was missed on the good side: faster than expected, or fewer right answers lost
    misses = [(e, v) for e in published["expected"] for v in e["verdict"].values() if v != "as expected"]
    assert misses and all((v == "above the range") == (e["kind"] == "speed") for e, v in misses)
    assert say["expected_held"] == sum(e["held"] for e in published["expected"]) < say["expected_all"]
    # the uneven start and the changed driver, which the page names as limits
    graphs = {reports[c][n]["graph"] for c in CARDS for n in packed}
    assert graphs == {"compiled"} and {reports[c][NAMES[0]]["graph"] for c in CARDS} == {"loaded"}
    assert all(c["driver"] != c["earlier_driver"] for c in published["cards"])
    assert 0 < float(say["base_repeat_text"]) < 2


def test_the_page_has_no_numbers_of_its_own(published):
    # the words: no figure typed in, only the names of the cards and of the three ways of storing a number
    body = re.sub(r"<head>.*?</head>", "", TEMPLATE, flags=re.S)
    assert set(re.findall(r"\{\{([a-z0-9_]+)\}\}", body)) and "{{" not in PAGE
    words = plain(re.sub(r"\{\{[a-z0-9_]+\}\}", " ", body))
    words = re.sub(r"\b(A40|A100|(16|8|4)(-bit| bits)?)(?![\w-])", " ", words)
    assert not re.search(r"\d", words), re.findall(r"\S*\d\S*", words)
    assert "counter(section, decimal-leading-zero)" in CSS and '"Fig. " counter(figure)' in CSS
    # the page: every number in its text is a number of the data
    known = set()
    for v in leaves(published):
        if isinstance(v, str):
            known.update(re.findall(NUMBER, v))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            known.add(str(v))
    printed = set(re.findall(NUMBER, TEXT))
    assert printed - known == set(), sorted(printed - known)
    assert len(printed) > 120
    say = build_compress.picked(published)["say"]
    assert (say["n_versions"], say["n_cards"], say["n_misses"], say["rounds"]) == ("three", "two", "three", "two")
    assert len(published["variants"]) == 3 and len(published["cards"]) == 2 and published["plan"]["rounds"] == 2


def test_each_result_stands_on_the_page(published):
    """Read back out of the page, result by result, and set against the data."""
    ver = {v["key"]: v for v in published["variants"]}
    card = {c["id"]: c for c in published["cards"]}
    rows = lambda summary: re.findall(r"<tr>(.*?)</tr>", BODY[BODY.index(summary):].split("</details>")[0], flags=re.S)[1:]      # noqa: E731
    cells = lambda row: [plain(re.sub(r"</?b>", "", c)).strip() for c in re.findall(r"<td>(.*?)</td>", row, flags=re.S)]       # noqa: E731
    memory = [cells(r) for r in rows("How memory was measured")]
    assert memory == [[card[m["card"]]["short"], ver[m["variant"]]["name"], ver[m["variant"]]["weights_text"], m["room_text"], m["room_tokens_text"], m["aside_text"]] for m in published["memory"]]
    speed = [cells(r) for r in rows("How speed was measured")]
    assert len(speed) == len(published["speed"]) == 42
    for got, x in zip(speed, published["speed"]):
        assert got[:2] == [card[x["card"]]["short"], ver[x["variant"]]["name"]] and got[3].startswith(f"{x['tok_s_text']} tokens a second")
        assert got[3].endswith("(the measure)") if x["ratio_text"] is None else f"({x['ratio_text']} times: {x['verdict']})" in got[3]
    answers = [cells(r) for r in rows("Both cards and both rounds")]
    assert len(answers) == 6
    for got, a in zip(answers, published["answers"]):
        assert got[:3] == [card[a["card"]]["short"], ver[a["variant"]]["name"], f"{a['right']}, {a['right_again']}"]
        assert got[3:] == (["", "", "", "", ""] if a["is_base"] else [str(a["letters"]), f"{a['lost']}, {a['gained']}", str(a["net"]), f"{a['low_text']} to {a['high_text']}", a["would_show_text"]])
    ranges = [cells(r) for r in rows("All 10 ranges")]
    assert [r[1:] for r in ranges] == [[e["range_text"], e["measured"]["a40"], e["measured"]["a100"]] for e in published["expected"]]
    # the figures: every version's memory on every card, every speed against the 16-bit model, every count of changed answers
    for m in published["memory"]:
        assert f'<span class="bar-val">{m["room_text"]} GB</span>' in FLOW
    for x in published["speed"]:
        assert x["ratio_text"] is None or f'<span class="bar-val">{x["ratio_text"]} times</span>' in FLOW
    slower = [x for x in published["speed"] if x["verdict"] == "slower"]
    assert FLOW.count('class="bar look"') == len(slower) + 4 and {x["load"] for x in slower} == {"long/16"}       # and the four bars of the 4-bit model's changed answers
    for c in published["cards"]:
        for v in published["variants"]:
            a = next(a for a in published["answers"] if (a["card"], a["variant"]) == (c["id"], v["key"]))
            who = f"{v['name']}, asked a second time" if v["is_base"] else f"{v['name']} against 16 bit"
            lost, gained = (a["again_lost"], a["again_gained"]) if v["is_base"] else (a["lost"], a["gained"])
            assert re.search(rf'{who}: right, then wrong</span><span class="bar-track"><i class="bar[^>]*></i></span><span class="bar-val">{lost}</span>', FLOW)
            assert re.search(rf'{who}: wrong, then right</span><span class="bar-track"><i class="bar[^>]*></i></span><span class="bar-val">{gained}</span>', FLOW)


def test_what_the_page_does_not_show_is_said(published):
    """Each limit stands in the text that is read without opening anything, or in a folded block, with the numbers of the data."""
    say = published["say"]
    assert "One way of compressing, one run on each card." in FLOW_TEXT and "Nothing was compressed for this page." in FLOW_TEXT
    # not worse is not the same as not changed
    assert "No loss of right answers was seen" in FLOW_TEXT and "the 4-bit model is not the same model" in FLOW_TEXT
    assert f"gave a different answer to {say['letters'][1]} questions: {say['lost'][1]} right answers became wrong and {say['gained'][1]} wrong ones became right" in FLOW_TEXT
    assert f"The same model asked twice changed at most {say['again_most']} answers, so that is not chance" in FLOW_TEXT
    assert f"A loss of about {say['would_show'][0]} points with 8 bits, or {say['would_show'][1]} with 4 bits, would most likely have shown; a smaller one can hide" in FLOW_TEXT
    assert "On the A100 the two rounds of questions differ a little, and in neither was a loss seen." in FLOW_TEXT
    second = say["second"]["A100"]
    assert f"the 16-bit model had {second['right'][0]} right answers in the first round and {second['right_again'][0]} in the second" in FOLDED
    assert "Compared in the first round the 8-bit model loses 2 right answers and the 4-bit model loses none; compared in the second round the 8-bit model loses none and the 4-bit model gains 1 right answer." in FOLDED
    assert (second["net"], second["second_net"]) == ([2, 0], [0, -1]) and "In neither round was a loss seen that the questions can tell from chance" in FOLDED
    # faster alone, not in a crowd, and slower in one case; the reason is a guess and is called one
    assert f"wrote {say['alone_low']} to {say['alone_high']} times as fast as the 16-bit model" in FLOW_TEXT and f"little of that was left: {say['crowd_low']} to {say['crowd_high']} times" in FLOW_TEXT
    assert f"the 8-bit version was slower: by {say['heavy_slower']['A40']} % on the A40 and by {say['heavy_slower']['A100']} % on the A100" in FLOW_TEXT
    assert "The measurements fit this explanation but do not test it." in FLOW_TEXT
    # the memory is not compared quite evenly, and the text says by how much
    assert f"so had {say['found']} GB more working memory than on a first start" in FLOW_TEXT and "One thing is not even in these runs." in FLOW_TEXT
    assert f"Against a first start the gain is {say['first_more'][0]} GB with 8 bits and {say['first_more'][1]} GB with 4 bits" in FLOW_TEXT
    assert "A second start of the smaller versions should gain what the 16-bit server gained; that was not measured." in FLOW_TEXT
    for c in published["cards"]:
        assert f"{c['short']}: {c['first_room_text']} GB on the first start, room for {c['first_room_tokens_text']} tokens" in FOLDED
    # the changed driver
    card = published["cards"][0]
    assert f"These runs used driver {card['driver']}; the earlier measurements of the same cards were made with {card['earlier_driver']}." in FLOW_TEXT
    assert f"came out within {say['base_repeat_text']} % of the earlier ones" in FLOW_TEXT and "The comparison with a first start does reach across the change." in FLOW_TEXT
    # what was expected
    assert f"{say['expected_held']} of {say['expected_all']} held on both cards" in FLOW_TEXT and "the misses were on the good side" in FLOW_TEXT
    missed = [e for e in published["expected"] if not e["held"]]
    assert len(missed) == 3 and FLOW.count("<table") == 1 and all(f"<b>{e['measured'][c]}</b>" in FLOW for e in missed for c in CARDS if e["verdict"][c] != "as expected")
    for words in ("Each card was measured once", "One way of compressing, one model", "Only questions with a letter as the answer", "Written answers were not judged",
                  "Small losses", "Wrong beforehand", "Not foreseen", "was measured for the 16-bit model only", "nothing here says what a smaller model saves in rent"):
        assert words in FLOW_TEXT, words
    for words in ("the figure and the sentences use the first round", "A difference of less than 5 % is called no clear difference", "within 1.4 % of each other",
                  "In the table a negative loss is a gain", "8 of the questions the 4-bit model lost and 9 of those it gained are the same ones", "called GPTQ", "each fixed to one revision"):
        assert words in FOLDED, words


def test_the_page_follows_the_plain_layout():
    # no script, and the browser asks nobody but this site for anything
    assert "<script" not in PAGE and "javascript:" not in PAGE and " on" + "click=" not in PAGE
    assert re.findall(r'<link[^>]+href="([^"]+)"', PAGE) == ["assets/explain.css"] and not re.search(r"<(img|iframe|video|audio|object|embed|source|svg)\b", PAGE)
    assert "site.css" not in PAGE and not (ROOT / "docs" / "assets" / "compress.js").exists() and not (ROOT / "docs" / "data" / "compress-data.js").exists()
    # the three switches are radio buttons
    groups = {}
    for name in re.findall(r'<input type="radio" name="([a-z]+)"', PAGE):
        groups[name] = groups.get(name, 0) + 1
    assert groups == {"room": 2, "speed": 2, "answers": 2} and PAGE.count(" checked>") == 3
    # in what is read without opening anything: one figure a section, one table, and none wider than four columns
    assert FLOW.count("<figure>") == FLOW.count("<figcaption>") == 5 and BODY.count('<p class="num"></p>') == 6
    for tab in re.findall(r"<table.*?</table>", FLOW, flags=re.S):
        assert max(row.count("<th>") + row.count("<td>") for row in tab.split("<tr>")[1:]) <= 4
    for section in re.findall(r"<section id=.*?</section>", FLOW, flags=re.S):
        assert len(re.findall(r"<p>", section)) <= 3, section[:60]
    # 1,000 to 1,500 words to read, the marks of the figures aside
    prose = plain(re.sub(r"<figure>.*?</figure>|<details>.*?</details>", " ", BODY, flags=re.S))
    captions = plain(" ".join(re.findall(r"<figcaption>.*?</figcaption>", FLOW, flags=re.S)))
    assert 1000 <= len(prose.split()) + len(captions.split()) <= 1500, len(prose.split()) + len(captions.split())
    assert PAGE.index('class="answer"') < PAGE.index("In plain words") < PAGE.index("<figure>")
    for heading in ("Fewer bits make a smaller model", "The saved memory goes to the requests", "Faster alone, not faster in a crowd",
                    "No loss of right answers was seen, but the answers changed", "What was expected mostly held, and the misses were on the good side", "What this does not show"):
        assert f">{heading}</h2>" in PAGE


def test_the_site_links_to_the_page():
    index = (ROOT / "docs" / "index.html").read_text()
    assert 'href="compress.html"' in index
    for target in ("index.html", "tune.html", "capacity.html", "size.html"):
        assert f'href="{target}"' in PAGE and (ROOT / "docs" / target).exists()
    assert "blob/main/results/raw_compress/README.md" in PAGE and "blob/main/docs/PLAN_COMPRESS.md" in PAGE
    row = next(line for line in (ROOT / "docs" / "ROADMAP.md").read_text().splitlines() if line.startswith("| B3 |"))
    assert "compress.html" in row and "no page yet" not in row                      # other rows may still say that of their own step
    assert "python scripts/build_compress.py" in (ROOT / "docs" / "REPORT.md").read_text()
    # nothing that names a person, an account or a place on the cluster
    for text in (PAGE, TEMPLATE, (ROOT / "scripts" / "build_compress.py").read_text()):
        assert not re.search("/proj" + "ects/|/work" + r"/hdd|/" + r"u/|\bgpu[a-e][0-9]{2,3}\b|<root>|<home>", text)
