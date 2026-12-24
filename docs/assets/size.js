/* The page reads everything from window.SIZE_DATA (docs/data/size-data.js), which
   scripts/build_size.py generates from results/raw_size/. */
(function () {
  "use strict";
  var D = window.SIZE_DATA;
  var S = D.say;
  var Q = D.family.questions;
  var doc = document;
  var root = doc.documentElement;
  var params = new URLSearchParams(location.search);
  var theme = params.get("theme");
  if (theme === "light" || theme === "dark") root.dataset.theme = theme;
  if (params.get("embed") === "1") root.classList.add("embed");
  var only = params.get("show");
  if (only && doc.getElementById(only)) {
    doc.querySelectorAll("main > section").forEach(function (s) { s.hidden = s.id !== only; });
  }

  function $(id) { return doc.getElementById(id); }
  function el(tag, cls, text) {
    var n = doc.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  }
  function add(node) {
    for (var i = 1; i < arguments.length; i++) {
      var c = arguments[i];
      if (c != null) node.appendChild(typeof c === "string" ? doc.createTextNode(c) : c);
    }
    return node;
  }
  function list(names) {
    return names.length < 2 ? names.join("") : names.slice(0, -1).join(", ") + " and " + names[names.length - 1];
  }
  function first(items, test) { return items.filter(test)[0]; }
  function card(id) { return first(D.cards, function (c) { return c.id === id; }); }
  function run(id) { return first(D.runs, function (r) { return r.id === id; }); }
  function model(key) { return first(D.sizes, function (m) { return m.key === key; }); }
  function mem(runId, key) { return first(D.memory, function (m) { return m.run === runId && m.model === key; }); }
  function cell(runId, key, load) { return first(D.speed, function (s) { return s.run === runId && s.model === key && s.load === load; }); }
  function answer(runId, key) { return first(D.answers, function (a) { return a.run === runId && a.model === key; }); }
  function short(r) { return card(r.card).short; }
  function bitsOf(n) { return n + "-bit"; }
  function withBits(v) { return v.label + " model with " + bitsOf(v.bits) + " weights"; }
  function questions(n) { return n === 1 ? "one question" : n + " questions"; }
  var BASE = D.family.base_label;
  var FIRST = D.runs[0];

  var tip = $("tip");
  function showTip(lines, x, y) {
    tip.textContent = "";
    lines.forEach(function (l, i) { tip.appendChild(el(i === 0 ? "b" : "div", null, l)); });
    tip.hidden = false;
    var r = tip.getBoundingClientRect();
    tip.style.left = Math.min(Math.max(8, x + 14), window.innerWidth - r.width - 8) + "px";
    tip.style.top = (y + 18 + r.height > window.innerHeight - 8 ? Math.max(8, y - r.height - 12) : y + 18) + "px";
  }
  function hideTip() { tip.hidden = true; }
  /* a row that tells more on hover and on keyboard focus */
  function tell(row, lines) {
    row.tabIndex = 0;
    row.setAttribute("role", "img");
    row.setAttribute("aria-label", lines.join(" "));
    var show = function (e) {
      var b = row.getBoundingClientRect();
      showTip(lines, e && e.clientX != null ? e.clientX : b.left + 40, e && e.clientY != null ? e.clientY : b.bottom - 6);
    };
    row.addEventListener("pointermove", show);
    row.addEventListener("pointerleave", hideTip);
    row.addEventListener("focus", function () { show(null); });
    row.addEventListener("blur", hideTip);
  }
  /* one button per choice; `draw` is called with the choice's id */
  function picker(box, choices, start, draw) {
    choices.forEach(function (c) {
      var b = el("button", null, c.text);
      b.type = "button";
      b.dataset.pick = c.id;
      b.addEventListener("click", function () { choose(c.id); });
      box.appendChild(b);
    });
    function choose(id) {
      box.querySelectorAll("button").forEach(function (b) { b.setAttribute("aria-pressed", String(b.dataset.pick === id)); });
      draw(id);
    }
    choose(start);
  }
  function table(node, head, rows, caption) {
    node.textContent = "";
    if (caption) node.appendChild(el("caption", null, caption));
    var tr = el("tr");
    head.forEach(function (h) { tr.appendChild(el("th", null, h)); });
    node.appendChild(add(el("thead"), tr));
    var body = el("tbody");
    rows.forEach(function (r) {
      var line = el("tr");
      r.forEach(function (t) { line.appendChild(el("td", null, String(t))); });
      body.appendChild(line);
    });
    node.appendChild(body);
  }
  function legend(box, keys) {
    keys.forEach(function (x) { add(box, add(el("span", "key"), el("i", "sw " + x[0]), x[1])); });
  }
  /* the frame of a bar chart: a head that names the dashed line, rows, and an axis */
  function frame(chart, axis, lineAt, lineText, unit) {
    var pct = function (v) { return (100 * v / axis.max) + "%"; };
    chart.textContent = "";
    if (lineText) {
      var head = el("div", "tune-row tune-head");
      var names = el("div", "tune-plot");
      var mark = el("span", "tune-card" + (lineAt >= axis.max ? "" : " after"), lineText);
      mark.style.left = pct(lineAt);
      names.appendChild(mark);
      add(head, el("div", "tune-name"), el("div", "tune-sub"), names, el("div", "tune-val"));
      head.setAttribute("aria-hidden", "true");
      chart.appendChild(head);
    }
    return {
      pct: pct,
      row: function (isFirst, nameNodes, subNode, bars, valNodes, lines) {
        var row = el("div", "tune-row" + (isFirst ? " first" : ""));
        var name = el("div", "tune-name");
        if (nameNodes) nameNodes.forEach(function (n) { name.appendChild(n); });
        var plot = el("div", "tune-plot");
        axis.ticks.forEach(function (t) {
          var g = el("i", "tune-grid");
          g.style.left = pct(t);
          plot.appendChild(g);
        });
        bars.forEach(function (b) {
          var bar = el("i", "tune-bar" + (b.cls ? " " + b.cls : ""));
          bar.style.width = pct(b.value);
          plot.appendChild(bar);
        });
        if (lineAt != null) {
          var line = el("i", "tune-line");
          line.style.left = pct(lineAt);
          plot.appendChild(line);
        }
        var val = el("div", "tune-val");
        valNodes.forEach(function (n) { add(val, n); });
        add(row, name, subNode, plot, val);
        tell(row, lines);
        chart.appendChild(row);
      },
      close: function () {
        var foot = el("div", "tune-row tune-axis");
        var scale = el("div", "tune-plot");
        axis.ticks.forEach(function (t, i) {
          var label = el("span", "tune-tick", axis.tick_texts ? axis.tick_texts[i] : String(t));
          label.style.left = pct(t);
          scale.appendChild(label);
        });
        add(foot, el("div", "tune-name"), el("div", "tune-sub"), scale, el("div", "tune-val", unit));
        foot.setAttribute("aria-hidden", "true");
        chart.appendChild(foot);
      }
    };
  }
  function runChoices(runs) { return runs.map(function (r) { return { id: r.id, text: r.name }; }); }
  function larger(r) { return r.models.slice(r.models.indexOf(r.baseline) + 1); }
  function smaller(r) { return r.models.slice(0, r.models.indexOf(r.baseline)); }

  /* ---------- 1. the idea ---------- */
  function ideaSection() {
    var unseen = first(D.ladder, function (l) { return !l.seen; });
    $("idea-finding").textContent = "A model about twice as large took about twice the memory and wrote about half as fast. What it gained in " +
      "right answers depended on the step: large between the small sizes, and from " + model(unseen.from).label + " to " + model(unseen.to).label +
      " too small for " + Q + " questions to show, on every card.";
    table($("ladder-table"), ["One step up", "Weights", "Parameters, times as many", "Memory the model takes, GB", "Speed, times the smaller size",
      "Right answers of " + Q, "More right answers", "What the questions show"],
      D.ladder.map(function (l) {
        return [model(l.from).label + " to " + model(l.to).label, l.bits + " bit", l.params_times_text,
          l.weights_from_text + " to " + l.weights_to_text, l.speed_text, l.before_text + ", then " + l.after_text, l.net_text,
          l.seen ? "a gain" : "no difference seen"];
      }));
    $("ladder-caption").textContent = "Each line compares two sizes that ran in the same job, on every card that has both (" +
      D.ladder.map(function (l) { return model(l.from).label + " to " + model(l.to).label + ", " + l.bits + " bit: " + list(l.cards); }).join("; ") +
      "). Speed is with short questions, in the cases where the card was the limit for both sizes. A range of right answers is the lowest and the " +
      "highest of the cards. Memory is in GB of 10^9 bytes.";

    var parts = [];
    D.runs.forEach(function (r) { if (parts.indexOf(r.part) < 0) parts.push(r.part); });
    table($("parts-table"), ["Comparison", "Weights stored with", "Sizes", "Cards", "Every speed is measured against"],
      parts.map(function (p) {
        var mine = D.runs.filter(function (r) { return r.part === p; });
        return [p, mine[0].bits + " bits", list(mine[0].models.map(function (m) { return model(m).label; })), list(mine.map(short)),
          model(mine[0].baseline).name + " of the same job"];
      }));
    $("idea-caption").textContent = "The models are " + D.family.name + ", published by their maker in these sizes and also with " +
      first(D.sizes, function (m) { return m.bits < FIRST.bits; }).bits + "-bit weights (how that is done and what it changes is on the page " +
      "about compression). Each is fixed to one revision. All were served by the same program (" + D.family.engine + ") with the same settings, " +
      "one size after the other in one job on each card, on " + S.days + " (UTC). Sources: " + D.sources.plans + "; " + D.sources.records + ".";
  }

  /* ---------- 2. what fits where ---------- */
  function fitSection() {
    var names = Object.keys(S.mid_long);
    var small = names.filter(function (n) { return S.big4_long[n] != null; });
    var mid = first(D.sizes, function (m) { return m.label === S.mid && m.bits === FIRST.bits; });
    var big = first(D.sizes, function (m) { return m.label === S.big && m.bits === FIRST.bits; });
    var big4 = first(D.sizes, function (m) { return m.label === S.big && m.bits !== FIRST.bits; });
    $("fit-finding").textContent = "The " + mid.label + " model with " + bitsOf(mid.bits) + " weights fits on the " + list(small) +
      ", but only just: it leaves room for " + list(small.map(function (n, i) { return S.mid_long[n] + (i ? "" : " long conversations at once") + " on the " + n; })) +
      ", where the " + BASE + " model has " + list(small.map(function (n) { return String(S.base_long[n]); })) + ". The " + big.label + " model with " +
      bitsOf(big.bits) + " weights fits only on the " + big.on.join("") + ". Stored with " + big4.bits + " bits it fits on the " + list(small) +
      " as well, with room for " + list(small.map(function (n) { return String(S.big4_long[n]); })) + ".";
    legend($("fit-legend"), [["sw-w", "The model itself"], ["sw-c", "Room for conversations"], ["sw-r", "Software and a safety margin"]]);

    var bars = $("fit-bars");
    function show(id) {
      var c = card(id);
      bars.textContent = "";
      D.runs.filter(function (r) { return r.card === id; }).forEach(function (r) {
        bars.appendChild(el("h3", "cmp-card", r.bits + "-bit weights, on the " + c.short + " (" + c.memory_text + " GB in total)"));
        r.models.forEach(function (key) {
          var v = model(key), m = mem(r.id, key);
          var row = el("div", "mem-row");
          var stack = el("div", "stack");
          [["w", m.weights_gb], ["c", m.room_gb], ["r", m.rest_gb]].forEach(function (x) {
            var s = el("i", "sw-" + x[0]);
            s.style.width = (100 * x[1] / c.memory_gb).toFixed(2) + "%";
            stack.appendChild(s);
          });
          add(row, add(el("div", "lane-name"), el("b", null, v.label), el("span", null, "model " + v.weights_text + " GB")), stack,
            add(el("div", "mem-val"), el("b", null, String(m.long_at_once)), m.long_at_once === 1 ? " long conversation" : " long conversations"));
          tell(row, [v.name + " on the " + c.short,
            "The model: " + v.weights_text + " GB",
            "Room for conversations: " + m.room_text + " GB, which holds " + m.room_tokens_text + " tokens of this model",
            "That is " + m.long_at_once + " long conversations of " + D.family.long_tokens_text + " tokens at once",
            "Software and safety margin: " + m.rest_text + " GB"]);
          bars.appendChild(row);
        });
      });
      D.no_fit.filter(function (x) { return x.card === id; }).forEach(function (x) {
        var v = model(x.model);
        var row = el("div", "mem-row size-nofit");
        add(row, add(el("div", "lane-name"), el("b", null, v.label), el("span", null, v.bits + " bit")),
          el("div", "tune-none", "Does not fit: the model alone takes " + x.weights_text + " GB, and the card has " + c.memory_text + " GB."),
          add(el("div", "mem-val"), el("b", null, "none")));
        tell(row, [v.name + " on the " + c.short, "Not run here: the model alone takes " + x.weights_text + " GB.",
          "It ran on the " + v.on.join(", ") + "."]);
        bars.appendChild(row);
      });
      if (D.not_run[id]) bars.appendChild(el("p", "caption", "Not run on this card, though they would fit: " + list(D.not_run[id]) + "."));
    }
    picker($("fit-pick"), D.cards.map(function (c) { return { id: c.id, text: c.short + " " + c.vram_gb + " GB" }; }), FIRST.card, show);

    $("fit-caption").textContent = "A long conversation here is " + D.family.long_tokens_text + " tokens: the long text of the speed " +
      "measurement with its answer. The room for conversations is what the server reports when it starts (its key/value cache); the server takes " +
      "the same share of the card in every case, so a larger model does not fill the card more, it leaves less room. A card's total is what its " +
      "driver reports. Before the runs, the plan worked out from the size of the files how many long conversations each size would hold. That " +
      "was right about which size fits where, and one too high for " + list(S.off_by_one) + ": a larger model's server keeps a little more " +
      "memory for its own work. Each bar keeps the scale of its own card. Source: " + D.sources.records + ".";

    table($("fit-table"), ["Card", "Size", "The model, GB", "Room for conversations, GB", "Tokens that fit", "Long conversations at once", "Worked out beforehand"],
      D.memory.map(function (m) {
        var v = model(m.model);
        return [card(m.card).short, v.name, v.weights_text, m.room_text, m.room_tokens_text, m.long_at_once, m.worked_out];
      }));
  }

  /* ---------- 3. speed ---------- */
  function speedLines(r, v, load, s) {
    var base = cell(r.id, r.baseline, load.key);
    var out = [v.name + " on the " + short(r) + ": " + load.name.toLowerCase() + ", " + load.sub,
      s.tok_s_text + " tokens a second; " + model(r.baseline).name + " in the same job: " + base.tok_s_text + ".",
      s.ratio_text + " times the " + BASE + " speed.",
      "The " + D.plan.repeats + " timed runs: " + s.low_text + " to " + s.high_text + " tokens a second."];
    if (!s.busy) out.push("The card was busy " + s.busy_text + " % of the time: something in front of the card held the speed back.");
    if (s.full) out.push("Only " + mem(r.id, v.key).long_at_once + " long conversations fit at once, so the others waited: this measures a full card.");
    return out;
  }
  function speedChart(chart, axis, pick, unit) {
    return function (id) {
      var r = run(id);
      var f = frame(chart, axis, 1, "as fast as " + BASE, unit);
      var keys = pick(r);
      D.loads.forEach(function (load) {
        keys.forEach(function (key, i) {
          var v = model(key), s = cell(r.id, key, load.key);
          var note = !s.busy ? " times; card busy " + s.busy_text + " % of the time" :
            s.full ? " times; card full" : s.ratio > 1 ? " times as fast" : " times the " + BASE + " speed";
          f.row(i === 0, i === 0 ? [el("b", null, load.name), el("span", "size-users", load.sub)] : null,
            add(el("div", "tune-sub"), el("b", null, v.label)), [{ value: s.ratio, cls: s.busy ? "" : "broken" }],
            [el("b", null, s.ratio_text), note], speedLines(r, v, load, s));
        });
      });
      f.close();
    };
  }
  function speedSection() {
    var cards = Object.keys(S.tiny_fast);
    $("speed-finding").textContent = "The " + S.mid + " models wrote at about half the speed of the " + BASE + " model of the same job (" +
      S.half_text + " times with short questions), and the " + S.big + " models at about a quarter (" + S.quarter_text +
      " times). That holds on every card and for both ways of storing the weights.";
    picker($("speed-pick"), runChoices(D.runs), FIRST.id, speedChart($("speed-chart"), D.axes.larger, larger, "times the " + BASE + " speed"));
    $("speed-caption").textContent = "Speed is the number of tokens (pieces of words) that all requests together receive in a second, with a fixed " +
      "number of requests kept open. Each bar compares a size with the " + BASE + " model of the same job, which has the same kind of weights. A " +
      "short question has about " + D.prompt_tokens.short + " tokens, a long text about " + D.prompt_tokens.long + ", and every answer has " +
      D.plan.output_tokens + ". Each case was timed " + D.plan.repeats + " times; the timed runs lay within " + S.spread_text +
      " % of each other everywhere. \"Card full\" marks the cases where fewer than " + D.plan.full_users + " long conversations fit at once (" +
      S.full.map(function (x) { return x.model + " on the " + x.card + ": " + x.holds; }).join("; ") +
      "): there the others wait their turn, and the bar shows a full card, not " + D.plan.full_users + " at once. Source: " + D.sources.records + ".";

    $("small-how").textContent = "The " + S.tiny + " model has about " + S.tiny_fewer_text + " times fewer parameters than the " + BASE +
      " model. It wrote " + cards.map(function (c) { return S.tiny_fast[c] + " times as fast on the " + c; }).join(" and ") + "; the " + S.next +
      " model " + cards.map(function (c) { return S.next_fast[c] + " times on the " + c; }).join(" and ") + ". A likely reason: every token " +
      "also costs a fixed amount of work in the server and on the processor in front of the card, and that share grows as the model shrinks. " +
      "The faster the card, the sooner that limit is reached, which would explain the smaller gain on the " + cards[cards.length - 1] +
      ". The measurements fit this explanation but do not test it.";
    var withSmall = D.runs.filter(function (r) { return smaller(r).length; });
    legend($("small-legend"), [["sw-c", "The card was the limit"], ["size-sw-idle", "The card was busy less than " + D.plan.busy_below + " % of the time"]]);
    picker($("small-pick"), runChoices(withSmall), withSmall[0].id, speedChart($("small-chart"), D.axes.smaller, smaller, "times the " + BASE + " speed"));
    $("small-caption").textContent = "Next to every speed the job recorded how busy the card was. Below " + D.plan.busy_below +
      " % the card was waiting for something else, and the bar says less about the size of the model. That happened with the " + S.tiny +
      " model on the " + S.idle[0].card + ", with " + list(S.idle.map(function (x) {
        return first(D.loads, function (l) { return l.key === x.load; }).users + " short questions at once (busy " + x.busy_text + " % of the time)";
      })) + ". In every other case of all three comparisons the card was busy at least " + D.plan.busy_below +
      " % of the time. The smaller sizes were measured with " + bitsOf(withSmall[0].bits) + " weights only.";

    var head = ["What is asked", "Requests at once"];
    var cols = [];
    D.runs.forEach(function (r) { r.models.forEach(function (m) { cols.push([r, m]); head.push(short(r) + ": " + model(m).name); }); });
    table($("speed-table"), head, D.loads.map(function (load) {
      return [load.name, load.users].concat(cols.map(function (c) { return cell(c[0].id, c[1], load.key).tok_s_text; }));
    }), "Tokens a second, all requests together");
  }

  /* ---------- 4. answers ---------- */
  function answersSection() {
    var A = D.answers_axis;
    var a0 = FIRST.models.map(function (m) { return answer(FIRST.id, m); });
    var baseAt = FIRST.models.indexOf(FIRST.baseline);
    var unseen = D.ladder.filter(function (l) { return !l.seen; });
    $("answers-finding").textContent = "Between the small sizes the difference is plain: of " + Q + " questions the " +
      a0.slice(0, baseAt + 1).map(function (a) { return model(a.model).label + " model answered " + a.right + " right"; }).join(", the ") +
      " (on the " + short(FIRST) + "). From " + BASE + " to " + S.mid + " no difference was seen on any card: " +
      unseen.map(function (l, i) { return l.net_text + (i ? "" : " more right answers") + " with " + bitsOf(l.bits) + " weights"; }).join(" and ") +
      ", where it would most likely have taken a gain of " + S.would_show_text + " in a hundred to show. From " + S.mid + " to " +
      S.big + " a gain was seen each time, on the " + first(D.runs, function (r) { return r.part === "B"; }).name.split(",")[0] +
      " only just (p = " + S.b_p_text + ", where " + S.b_alpha_text + " was the mark to stay under).";

    var L = D.letter;
    $("answers-letter").textContent = "";
    add($("answers-letter"), el("b", null, "The smallest size often did not answer in the form asked for. "),
      "The question asks for one letter, and a reply may be " + D.plan.reply_tokens + " tokens long. In " +
      L.map(function (x) { return x.no_letter + " of its " + Q + " replies on the " + x.card; }).join(" and ") + ", about a quarter, the " + S.tiny +
      " model began to explain instead, and the reply was cut off before any letter came. Those replies count as wrong, as they would for " +
      "every size; every other size gave a letter every time. Of the " + L.map(function (x) { return String(x.letters); }).join(" and ") +
      " replies that were a letter, " + L.map(function (x) { return String(x.right); }).join(" and ") + " were right. So the step from " + S.tiny +
      " to " + S.next + " is partly a step in following an instruction, not only in knowing more: " +
      L.map(function (x) { return x.gained_no_letter + " of the " + x.gained + " questions gained on the " + x.card; }).join(" and ") +
      " are questions where " + S.tiny + " gave no letter.");

    legend($("answers-legend"), [["sw-c", "Right"], ["size-sw-idle", "No letter given (counts as wrong)"], ["size-sw-none", "A wrong letter"]]);
    function show(id) {
      var r = run(id);
      var f = frame($("answers-chart"), A, null, null, "questions of " + Q);
      r.models.forEach(function (key) {
        var v = model(key), a = answer(r.id, key);
        var bars = [{ value: a.right }];
        if (a.no_letter) bars.push({ value: a.no_letter, cls: "broken size-gap" });
        var lines = [v.name + " on the " + short(r), a.right + " of " + Q + " right.",
          a.wrong_letter + " answered with a wrong letter; " + (a.no_letter ? a.no_letter + " gave no letter." : "every reply was a letter."),
          "Asked a second time: " + a.right_again + " right, a different letter for " + questions(a.letters_again) + "."];
        f.row(true, [el("b", null, v.label)], el("div", "tune-sub", v.bits + " bit"),
          bars, [el("b", null, String(a.right)), " right" + (a.no_letter ? ", " + a.no_letter + " without a letter" : "")], lines);
      });
      f.close();
    }
    picker($("answers-pick"), runChoices(D.runs), FIRST.id, show);

    table($("steps-table"), ["", "Card", "Step", "What the questions show", "Right, smaller", "Right, larger", "Only smaller right", "Only larger right",
      "Gain in a hundred", "Range allowed", "p", "p to stay under", "Gain that would show"],
      D.steps.map(function (s) {
        var r = run(s.run);
        return [s.part, short(r), model(s.from).label + " to " + model(s.to).label + ", " + r.bits + " bit", s.seen ? "a gain" : "no difference seen",
          s.before, s.after, s.lost, s.gained, s.points_text, s.low_text + " to " + s.high_text, s.p_text, s.alpha_text, s.would_show_text];
      }));
    $("answers-caption").textContent = "Every size was asked all " + Q + " questions " + (D.plan.rounds === 2 ? "twice" : D.plan.rounds + " times") +
      "; the chart and the table use the first round. A step is tested with an exact sign test on the questions that only one of the two sizes " +
      "got right. The first column names the comparison. A comparison with more steps tests each of them more strictly, which is why the p to stay " +
      "under differs. Gains are counted in right answers in a hundred questions. The range is " +
      "what the questions allow for the true gain; \"a gain\" means that the whole range lies above zero. For " + BASE + " to " + S.mid +
      " a gain of up to " + S.not_excluded_text + " in a hundred is not ruled out, and neither is none. The plan had said beforehand that " + Q +
      " questions would probably not tell these two sizes apart. Source: " + D.sources.records + ".";
  }

  /* ---------- 5. set side by side, outside the plan ---------- */
  function acrossSection() {
    var same = D.across.filter(function (x) { return x.kind === "same card"; });
    var other = D.across.filter(function (x) { return x.kind !== "same card"; });
    var a = same[0], b = other[0];
    $("across-finding").textContent = "Set side by side, though not measured together: on the " + list(same.map(function (x) { return x.card_a; })) +
      " the " + withBits(model(a.b)) + " answered " + a.right_b + " questions right where the " + withBits(model(a.a)) + " answered " + a.right_a +
      ", and left more room for conversations. And the " + withBits(model(b.b)) + ", on the " + b.card_b + ", answered " + b.right_b +
      " right where the same size with " + bitsOf(model(b.a).bits) + " weights answered " + b.right_a + ": no difference that " + Q + " questions show.";
    table($("across-table"), ["First", "Second", "Cards", "What the questions show", "Right, first", "Right, second", "Only first right", "Only second right",
      "p", "Long conversations at once", "Speed of the second: alone, in a crowd"],
      D.across.map(function (x) {
        var sameCard = x.kind === "same card";
        return [model(x.a).name + ", " + x.card_a, model(x.b).name + ", " + x.card_b, sameCard ? "the same" : "different",
          x.seen ? "the second has more right" : "no difference seen", x.right_a, x.right_b, x.only_a, x.only_b, x.p_text,
          sameCard ? x.long_a + ", then " + x.long_b : "not compared",
          sameCard ? x.alone_text + ", " + x.crowd_text + " times the first" : "not compared"];
      }));
    $("across-caption").textContent = "\"Alone\" is one short question at a time, \"in a crowd\" " +
      first(D.loads, function (l) { return l.prompt === "short" && l.users === Math.max.apply(null, D.loads.map(function (y) { return y.users; })); }).users +
      " at once. Speed and room belong to a card, so across two cards only the answers are compared. Even those carry the card with them: the " +
      "same model with the same weights gave a different letter to " + S.noise_text + " of the " + Q + " questions on another card. The jobs ran " +
      "hours to days apart. Source: " + D.sources.records + ".";
  }

  /* ---------- 6. what was expected ---------- */
  function expectedSection() {
    var missed = D.expected.filter(function (e) { return e.verdict !== "as expected"; });
    var speedMiss = first(missed, function (e) { return e.kind === "speed"; });
    var rightMiss = first(missed, function (e) { return e.kind !== "speed"; });
    var cards = [];
    missed.forEach(function (e) { if (cards.indexOf(e.card) < 0) cards.push(e.card); });
    $("expected-finding").textContent = S.expected_held + " of the " + S.expected_all + " ranges written down before the runs held. The " +
      missed.length + " that did not are the same on the " + list(cards) + ": the " + model(speedMiss.model).label +
      " model was a little faster than expected with one request at a time, and the " + model(rightMiss.model).label +
      " model answered more questions right than expected.";
    var line = function (e) { return [e.part, e.card, model(e.model).name, e.what, e.range_text, e.measured_text, e.verdict]; };
    var head = ["Comparison", "Card", "Size", "What", "Expected", "Measured", ""];
    table($("missed-table"), head, missed.map(line));
    table($("ranges-table"), head, D.expected.map(line));
    var notes = $("expected-notes");
    add(notes, add(el("li"), el("b", null, "Right beforehand: "), "how much memory every size takes and how much room it leaves, that " + S.mid +
      " writes at about half and " + S.big + " at about a quarter of the " + BASE + " speed, and that " + Q + " questions would probably not tell " +
      BASE + " from " + S.mid + "."));
    add(notes, add(el("li"), el("b", null, "Wrong beforehand: "), "how fast the smallest size is with one request at a time, and how many questions the " +
      model(rightMiss.model).label + " model answers right. Both were underestimated, on both cards."));
    add(notes, add(el("li"), el("b", null, "Not foreseen: "), "that the " + S.tiny + " model would so often give no letter at all, and that the " +
      BASE + " model would be slower on the largest card than in the earlier measurement. Both are described on this page."));
    $("expected-caption").textContent = "The ranges were written into the plan files (" + D.sources.plans + ") before any job was submitted, and " +
      "the program that made the reports compared them with the results. The plans state the size of the weights in GiB (2^30 bytes), so that " +
      "line is in GiB here too. Speeds are multiples of the " + BASE + " speed of the same job.";
  }

  /* ---------- 7. what is not shown ---------- */
  function openSection() {
    add($("open-step"), el("b", null, "Small gains."), " The questions cannot show a small gain in right answers. Whether the " + S.mid +
      " model answers better than the " + BASE + " model is open: a gain of up to " + S.not_excluded_text + " in a hundred is not ruled out, " +
      "and neither is none. More or harder questions would be needed.");
    add($("open-letter"), el("b", null, "How much the smallest size knows."), " About a quarter of the " + S.tiny +
      " model's replies were not a letter. With a longer reply allowed, or another way of asking, its number would be different.");
    add($("open-left"), el("b", null, "Two sizes of the family are missing."), " " + list(S.left_out.map(function (x) { return x.label; })) +
      " were not measured: the maker publishes them under other licences (" + list(S.left_out.map(function (x) { return x.licence; })) +
      ") than the " + S.licence + " of the sizes here.");
    add($("open-old"), el("b", null, "The largest card was slower than before."), " The " + BASE + " model wrote " + S.h200_gap_text +
      " % more slowly there than in this project's earlier measurement of the same card (" + S.h200_earlier_day + "), in every case (" +
      S.h200_gap_exact_text + " %). Its room for conversations and its right answers were the same as then. A new driver (" + S.h200_driver +
      " now, " + S.h200_earlier_driver + " then) and other system software lie between the two runs; the records do not say what the cause is. " +
      "The comparisons on this page are made inside one job and do not depend on it, but this run's speeds on that card should not be mixed " +
      "with the earlier ones.");
    add($("open-full"), el("b", null, "A full card is not the same measurement."), " Where fewer than " + D.plan.full_users +
      " long conversations fit, the case with " + D.plan.full_users + " long texts at once measures a card with a queue in front of it. That is " +
      "so for " + list(S.full.map(function (x) { return x.model + " on the " + x.card; })) + ".");
  }

  ideaSection();
  fitSection();
  speedSection();
  answersSection();
  acrossSection();
  expectedSection();
  openSection();
})();
