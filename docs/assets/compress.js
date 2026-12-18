/* The page reads everything from window.COMPRESS_DATA (docs/data/compress-data.js), which
   scripts/build_compress.py generates from results/raw_compress/. */
(function () {
  "use strict";
  var D = window.COMPRESS_DATA;
  var S = D.say;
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
  function card(id) { return D.cards.filter(function (c) { return c.id === id; })[0]; }
  function variant(key) { return D.variants.filter(function (v) { return v.key === key; })[0]; }
  function questions(n) { return n === 1 ? "1 question" : n + " questions"; }
  var BASE = D.variants.filter(function (v) { return v.is_base; })[0];
  var PACKED = D.variants.filter(function (v) { return !v.is_base; });
  function adj(v) { return v.bits + "-bit"; }
  /* a change in right answers in words: a negative loss is a gain */
  function loses(n) {
    return n > 0 ? "loses " + n + (n === 1 ? " right answer" : " right answers") : n < 0 ? "gains " + (-n) + (n === -1 ? " right answer" : " right answers") : "loses none";
  }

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
  /* a row that tells more on hover and on keyboard focus; `lines` is called when it is needed */
  function tell(row, lines) {
    row.tabIndex = 0;
    var show = function (e) {
      var b = row.getBoundingClientRect();
      showTip(lines(), e && e.clientX != null ? e.clientX : b.left + 40, e && e.clientY != null ? e.clientY : b.bottom - 6);
    };
    row.addEventListener("pointermove", show);
    row.addEventListener("pointerleave", hideTip);
    row.addEventListener("focus", function () { show(null); });
    row.addEventListener("blur", hideTip);
  }
  /* one button per card; `draw` is called with the card's id */
  function cardPicker(box, start, draw) {
    D.cards.forEach(function (c) {
      var b = el("button", null, c.short + " " + c.vram_gb + " GB");
      b.type = "button";
      b.dataset.card = c.id;
      b.addEventListener("click", function () { choose(c.id); });
      box.appendChild(b);
    });
    function choose(id) {
      box.querySelectorAll("button").forEach(function (b) { b.setAttribute("aria-pressed", String(b.dataset.card === id)); });
      draw(id);
    }
    choose(start);
  }
  function table(node, head, rows) {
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

  /* ---------- 1. the idea ---------- */
  function ideaSection() {
    $("idea-finding").textContent = "Stored with " + PACKED[0].bits + " bits for each number instead of " + BASE.bits + ", the model takes " +
      PACKED[0].weights_text + " GB of a card's memory instead of " + BASE.weights_text + " GB. With " + PACKED[1].bits + " bits it takes " +
      PACKED[1].weights_text + " GB.";
    var dl = $("idea-list");
    D.variants.forEach(function (v) {
      var box = el("div", "word");
      add(box, el("dt", null, v.name), el("dd", null, v.what),
        add(el("dd", "word-fact"), el("span", null, "Memory the model takes"), v.weights_text + " GB"),
        add(el("dd", "word-fact"), el("span", null, "Saved"),
          v.is_base ? "nothing: this is the starting point" : v.saved_text + " GB, " + v.smaller_text + " times smaller"));
      dl.appendChild(box);
    });
    $("idea-caption").textContent = "The three versions are " + list(D.variants.map(function (v) { return v.repo; })) +
      ", each fixed to one revision. They were served by the same program (" + D.model.engine + ") with the same settings, one after the other in " +
      "one job on each card. The memory is what the server's log states after loading, here in GB of 10^9 bytes. Sources: " +
      D.sources.plan + " and " + D.sources.records + ".";
  }

  /* ---------- 2. memory ---------- */
  function memorySection() {
    $("memory-finding").textContent = "The card is as full as before. What the smaller model saves, the server gives to the requests: on the " +
      S.judge + " the working memory grew from " + S.room[0] + " GB to " + S.room[1] + " GB with " + PACKED[0].bits + " bits and to " +
      S.room[2] + " GB with " + PACKED[1].bits + " bits.";
    var legend = $("memory-legend");
    [["w", "The model itself"], ["c", "Working memory for requests"], ["r", "Software and a safety margin"]].forEach(function (x) {
      add(legend, add(el("span", "key"), el("i", "sw sw-" + x[0]), x[1]));
    });
    var widest = Math.max.apply(null, D.cards.map(function (c) { return c.memory_gb; }));
    var bars = $("memory-bars");
    D.cards.forEach(function (c) {
      bars.appendChild(el("h3", "cmp-card", c.short + ", " + c.memory_text + " GB in total"));
      D.memory.filter(function (m) { return m.card === c.id; }).forEach(function (m) {
        var v = variant(m.variant);
        var row = el("div", "mem-row");
        var say = function () {
          return [v.name + " on the " + c.short,
            "The model: " + v.weights_text + " GB",
            "Working memory: " + m.room_text + " GB, room for " + m.room_tokens_text + " tokens",
            "Software and safety margin: " + m.rest_text + " GB",
            m.more_text ? m.more_text + " GB more working memory than " + BASE.name + " in the same job" : "The starting point"];
        };
        row.setAttribute("role", "img");
        row.setAttribute("aria-label", say().join(". "));
        var stack = el("div", "stack");
        [["w", m.weights_gb], ["c", m.room_gb], ["r", m.rest_gb]].forEach(function (x) {
          var s = el("i", "sw-" + x[0]);
          s.style.width = (100 * x[1] / widest).toFixed(2) + "%";
          stack.appendChild(s);
        });
        add(row, add(el("div", "lane-name"), el("b", null, v.name), el("span", null, "model " + v.weights_text + " GB")), stack,
          add(el("div", "mem-val"), el("b", null, m.room_text + " GB"), " working memory"));
        tell(row, say);
        bars.appendChild(row);
      });
    });
    var a = card(D.judge), found = D.memory.filter(function (m) { return m.card === D.judge; });
    $("memory-caption").textContent = "Working memory is the part of the card in which the server keeps what it has read of every running " +
      "request (the key/value cache); its size is what the server reports when it starts. The server takes the same share of the card in every " +
      "case, so a smaller model does not leave the card emptier. One thing is not even in these runs: the " + adj(BASE) + " server found a " +
      "prepared piece of its own program left by an earlier run and kept " + found[0].aside_text + " GB aside for its own work, while the two " +
      "smaller versions were started for the first time and kept " + found[1].aside_text + " GB. That gave the " + adj(BASE) + " model " + S.found +
      " GB more working memory than on a first start (" + D.cards.map(function (c) {
        return c.short + ": " + c.first_room_text + " GB on the first start, room for " + c.first_room_tokens_text + " tokens";
      }).join("; ") + "). Against a first start the gain is " + S.first_more[0] + " GB with " + PACKED[0].bits + " bits and " + S.first_more[1] +
      " GB with " + PACKED[1].bits + " bits, which is what the model saves. A card's total is what its driver reports. Measured on " + a.day +
      " (UTC). Sources: " + D.sources.records + " and " + D.sources.first + ".";
  }

  /* ---------- 3. speed ---------- */
  function speedSection() {
    var A = D.speed_axis;
    var pct = function (v) { return (100 * v / A.max) + "%"; };
    var slow = Object.keys(S.heavy_slower);
    $("speed-finding").textContent = "With one short question at a time the smaller versions wrote " + S.alone_low + " to " + S.alone_high +
      " times as fast as the " + adj(BASE) + " model. With " + S.crowd_users + " requests at once little of that was left (" + S.crowd_low + " to " +
      S.crowd_high + " times). With long texts and " + S.heavy_users + " requests at once the " + adj(PACKED[0]) + " model was slower: by " +
      slow.map(function (k) { return S.heavy_slower[k] + " % on the " + k; }).join(" and by ") + ".";

    var chart = $("speed-chart");
    var head = el("div", "tune-row tune-head");
    var names = el("div", "tune-plot");
    var mark = el("span", "tune-card after", "as fast as " + BASE.name);
    mark.style.left = pct(1);
    names.appendChild(mark);
    add(head, el("div", "tune-name"), el("div", "tune-sub"), names, el("div", "tune-val"));
    head.setAttribute("aria-hidden", "true");
    chart.appendChild(head);

    var rows = [];
    D.loads.forEach(function (load) {
      PACKED.forEach(function (v, i) {
        var row = el("div", "tune-row" + (i === 0 ? " first" : ""));
        var name = el("div", "tune-name");
        if (i === 0) add(name, el("b", null, load.name), el("span", "cmp-users", load.sub));
        var sub = add(el("div", "tune-sub"), el("b", null, v.name));
        var plot = el("div", "tune-plot");
        A.ticks.forEach(function (t) {
          var g = el("i", "tune-grid");
          g.style.left = pct(t);
          plot.appendChild(g);
        });
        var line = el("i", "tune-line");
        line.style.left = pct(1);
        var bar = el("i", "tune-bar");
        add(plot, bar, line);
        var val = el("div", "tune-val");
        row.setAttribute("role", "img");
        add(row, name, sub, plot, val);
        chart.appendChild(row);
        var r = { load: load, v: v, row: row, bar: bar, val: val, cell: null, base: null, c: null };
        tell(row, function () { return speedLines(r); });
        rows.push(r);
      });
    });
    var axis = el("div", "tune-row tune-axis");
    var scale = el("div", "tune-plot");
    A.ticks.forEach(function (t, i) {
      var label = el("span", "tune-tick", A.tick_texts[i]);
      label.style.left = pct(t);
      scale.appendChild(label);
    });
    add(axis, el("div", "tune-name"), el("div", "tune-sub"), scale, el("div", "tune-val", "times the " + adj(BASE) + " speed"));
    axis.setAttribute("aria-hidden", "true");
    chart.appendChild(axis);

    function cell(cardId, key, load) {
      return D.speed.filter(function (s) { return s.card === cardId && s.variant === key && s.load === load; })[0];
    }
    function speedLines(r) {
      var out = [r.v.name + " on the " + r.c.short + ": " + r.load.name.toLowerCase() + ", " + r.load.sub];
      out.push(r.cell.tok_s_text + " tokens a second; " + BASE.name + ": " + r.base.tok_s_text + ".");
      out.push(r.cell.ratio_text + " times the " + adj(BASE) + " speed: " + r.cell.verdict + ".");
      out.push("The " + D.plan.repeats + " timed runs: " + r.cell.low_text + " to " + r.cell.high_text + " tokens a second.");
      return out;
    }
    function show(id) {
      rows.forEach(function (r) {
        r.c = card(id);
        r.cell = cell(id, r.v.key, r.load.key);
        r.base = cell(id, BASE.key, r.load.key);
        r.bar.style.width = pct(r.cell.ratio);
        r.val.textContent = "";
        add(r.val, el("b", null, r.cell.ratio_text), r.cell.verdict === "faster" ? " times as fast" :
          r.cell.verdict === "slower" ? " times: " + r.cell.change_text : " times: no clear difference");
        r.row.setAttribute("aria-label", speedLines(r).join(" "));
      });
    }
    cardPicker($("speed-pick"), D.judge, show);

    $("speed-caption").textContent = "Speed is the number of tokens (pieces of words) that all requests together receive in a second, with a fixed " +
      "number of requests kept open. Each bar compares a smaller version with the " + adj(BASE) + " model of the same job on the same card; a bar " +
      "that ends at the dashed line means the same speed. A short question has about " + D.prompt_tokens.short + " tokens, a long text about " +
      D.prompt_tokens.long + ", and every answer has " + D.plan.output_tokens + ". Each case was timed " + D.plan.repeats + " times; the " +
      "three runs lay within " + S.spread_text + " % of each other everywhere. A difference of less than " + D.plan.margin_text +
      " % is called no clear difference. The bars keep one scale when the card changes. Source: " + D.sources.records + ".";

    var head2 = ["What is asked", "Requests at once"];
    D.cards.forEach(function (c) { D.variants.forEach(function (v) { head2.push(c.short + ", " + v.name); }); });
    table($("speed-table"), head2, D.loads.map(function (load) {
      var line = [load.name, load.users];
      D.cards.forEach(function (c) { D.variants.forEach(function (v) { line.push(cell(c.id, v.key, load.key).tok_s_text); }); });
      return line;
    }));
    $("speed-table").insertBefore(el("caption", null, "Tokens a second, all requests together"), $("speed-table").firstChild);
  }

  /* ---------- 4. answers ---------- */
  function answersSection() {
    var A = D.answers_axis, Q = D.model.questions;
    var pct = function (v) { return (100 * v / A.max) + "%"; };
    $("answers-finding").textContent = "No loss of right answers was seen. Of " + Q + " questions the " + adj(BASE) + " model answered " +
      S.right[0] + " right on the " + S.judge + ", the " + adj(PACKED[0]) + " model " + S.right[1] + " and the " + adj(PACKED[1]) + " model " +
      S.right[2] + ". But the " + adj(PACKED[1]) + " model is not the same model: it gave a different answer to " + S.letters[1] +
      " questions, and " + S.lost[1] + " right answers became wrong while " + S.gained[1] + " wrong ones became right.";

    var chart = $("answers-chart");
    var groups = [{ v: BASE, own: true }].concat(PACKED.map(function (v) { return { v: v, own: false }; }));
    var rows = [];
    groups.forEach(function (g) {
      [["lost", "right, then wrong"], ["gained", "wrong, then right"]].forEach(function (kind, i) {
        var row = el("div", "tune-row" + (i === 0 ? " first" : ""));
        var name = el("div", "tune-name");
        if (i === 0) add(name, el("b", null, g.v.name), el("span", "cmp-users", g.own ? "asked a second time" : "against " + BASE.name));
        var sub = el("div", "tune-sub", kind[1]);
        var plot = el("div", "tune-plot");
        A.ticks.forEach(function (t) {
          var grid = el("i", "tune-grid");
          grid.style.left = pct(t);
          plot.appendChild(grid);
        });
        var bar = el("i", "tune-bar");
        plot.appendChild(bar);
        var val = el("div", "tune-val");
        row.setAttribute("role", "img");
        add(row, name, sub, plot, val);
        chart.appendChild(row);
        var r = { g: g, kind: kind[0], text: kind[1], row: row, bar: bar, val: val, n: 0, a: null, c: null };
        tell(row, function () { return answerLines(r); });
        rows.push(r);
      });
    });
    var axis = el("div", "tune-row tune-axis");
    var scale = el("div", "tune-plot");
    A.ticks.forEach(function (t) {
      var label = el("span", "tune-tick", String(t));
      label.style.left = pct(t);
      scale.appendChild(label);
    });
    add(axis, el("div", "tune-name"), el("div", "tune-sub"), scale, el("div", "tune-val", "questions of " + Q));
    axis.setAttribute("aria-hidden", "true");
    chart.appendChild(axis);

    function answer(cardId, key) { return D.answers.filter(function (a) { return a.card === cardId && a.variant === key; })[0]; }
    function answerLines(r) {
      var a = r.a;
      if (r.g.own) {
        return [BASE.name + " on the " + r.c.short + ", the same questions asked a second time",
          questions(r.n) + ": " + r.text + ".",
          "Right answers: " + a.right + " in the first round, " + a.right_again + " in the second.",
          "This is how much the answers move by themselves."];
      }
      return [r.g.v.name + " against " + BASE.name + " on the " + r.c.short,
        questions(r.n) + ": " + r.text + ".",
        "Right answers: " + a.right + " of " + Q + "; " + BASE.name + ": " + answer(r.c.id, BASE.key).right + ".",
        "A different answer to " + questions(a.letters) + " in all."];
    }
    function show(id) {
      rows.forEach(function (r) {
        r.c = card(id);
        r.a = answer(id, r.g.v.key);
        r.n = r.g.own ? r.a["again_" + r.kind] : r.a[r.kind];
        r.bar.style.width = pct(r.n);
        r.bar.hidden = r.n === 0;
        r.val.textContent = "";
        add(r.val, el("b", null, String(r.n)), r.n === 1 ? " question" : " questions");
        r.row.setAttribute("aria-label", answerLines(r).join(" "));
      });
      var t = $("answers-table");
      t.textContent = "";
      table(t, ["Version", "Right answers of " + Q, "Answers that changed", "Right, then wrong", "Wrong, then right", "Right answers lost",
        "Loss the questions allow, in points", "Loss that would most likely have shown, in points"],
        D.variants.map(function (v) {
          var a = answer(id, v.key);
          return v.is_base ? [v.name, a.right, "", "", "", "", "", ""] :
            [v.name, a.right, a.letters, a.lost, a.gained, a.net, a.low_text + " to " + a.high_text, a.would_show_text];
        }));
      t.insertBefore(el("caption", null, "On the " + card(id).short + ", first round of questions"), t.firstChild);
    }
    cardPicker($("answers-pick"), D.judge, show);

    var two = S.second[S.other];
    $("answers-caption").textContent = "The questions are multiple choice, and an answer is one letter. Every version was asked all " + Q +
      " questions " + (D.plan.rounds === 2 ? "twice" : D.plan.rounds + " times") + "; the chart and the table use the first round of each. " +
      "The comparison is made question by question. What " + Q + " questions can show is limited: on the " + S.judge + " a loss of about " +
      S.would_show[0] + " points with " + PACKED[0].bits + " bits, or " + S.would_show[1] + " points with " + PACKED[1].bits +
      " bits, would most likely have shown, and a smaller one can hide (a point is one right answer in a hundred questions). The same model " +
      "asked twice changed at most " + S.again_most + " answers, so " + S.letters[1] + " changed answers are not chance; on the two cards " +
      S.shared[1].lost + " of the lost and " + S.shared[1].gained + " of the gained questions are the same ones. On the " + S.other +
      " the two rounds differ a little: the " + adj(BASE) + " model had " + two.right[0] + " right answers in the first round and " +
      two.right_again[0] + " in the second. Compared in the first round the " + adj(PACKED[0]) + " model " + loses(two.net[0]) + " and the " +
      adj(PACKED[1]) + " model " + loses(two.net[1]) + "; compared in the second round the " + adj(PACKED[0]) + " model " + loses(two.second_net[0]) +
      " and the " + adj(PACKED[1]) + " model " + loses(two.second_net[1]) + ". In neither round was a loss seen that the questions can tell " +
      "from chance. In the table a negative loss is a gain. Source: " + D.sources.records + ".";
  }

  /* ---------- 5. what was expected ---------- */
  function expectedSection() {
    $("expected-finding").textContent = S.expected_held + " of the " + S.expected_all + " ranges written down before the runs held on both " +
      "cards. The misses were all on the good side: one request at a time became faster than expected, and " + PACKED[1].bits +
      " bits cost no right answers that could be seen.";
    var head = ["Version", "What", "Expected"];
    D.cards.forEach(function (c) { head.push(c.short); });
    head.push("");
    table($("expected-table"), head, D.expected.map(function (e) {
      var line = [variant(e.variant).name, e.what, e.range_text];
      D.cards.forEach(function (c) { line.push(e.measured[c.id]); });
      var off = D.cards.filter(function (c) { return e.verdict[c.id] !== "as expected"; });
      var same = off.length === D.cards.length && off.every(function (c) { return e.verdict[c.id] === e.verdict[off[0].id]; });
      line.push(!off.length ? "as expected" : same ? "both " + e.verdict[off[0].id] : off.map(function (c) { return c.short + " " + e.verdict[c.id]; }).join(", "));
      return line;
    }));
    $("expected-caption").textContent = "The ranges were written into " + D.sources.plan + " before any job was submitted, and the program " +
      "that made the report compared them with the results. The plan states the size of the weights in GiB (2^30 bytes), so that line is in " +
      "GiB here too. Speeds are multiples of the " + adj(BASE) + " speed.";
  }

  /* ---------- 6. what is not shown ---------- */
  function openSection() {
    var c = D.cards[0];
    add($("open-driver"), el("b", null, "The cards' software had changed."), " These runs used driver " + c.driver +
      "; the earlier measurements of the same two cards were made with " + c.earlier_driver + ". Every comparison of speed and of answers on " +
      "this page is made inside one job, so the change does not touch it, and the " + adj(BASE) + " model's speeds came out within " +
      S.base_repeat_text + " % of the earlier ones. The comparison with a first start under Memory does reach across the change.");
    add($("open-start"), el("b", null, "The working memory is not compared quite evenly."), " The " + adj(BASE) +
      " server had " + S.found + " GB more of it than on a first start, because an earlier run had left it a prepared piece of its program. " +
      "A second start of the smaller versions should gain the same; that was not measured.");
  }

  ideaSection();
  memorySection();
  speedSection();
  answersSection();
  expectedSection();
  openSection();
})();
