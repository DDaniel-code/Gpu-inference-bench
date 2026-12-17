/* The page reads everything from window.CAPACITY_DATA (docs/data/capacity-data.js), which
   scripts/build_capacity.py generates from results/capacity/. */
(function () {
  "use strict";
  var D = window.CAPACITY_DATA;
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
  function cards(n) { return n === 1 ? "1 card" : n + " cards"; }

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

  /* one row of a chart: name, what it is, plot, value */
  function row(chart, name, sub, first, label) {
    var r = { row: el("div", "tune-row" + (first ? " first" : "")), plot: el("div", "tune-plot"), val: el("div", "tune-val") };
    var n = el("div", "tune-name");
    if (name) n.appendChild(el("b", null, name));
    add(r.row, n, add(el("div", "tune-sub"), sub), r.plot, r.val);
    if (label) {
      r.row.setAttribute("role", "img");
      r.row.setAttribute("aria-label", label().join(" "));
      tell(r.row, label);
    }
    chart.appendChild(r.row);
    return r;
  }
  function axis(chart, A, unit) {
    var r = row(chart, "", "", false, null);
    r.row.className = "tune-row tune-axis";
    r.row.setAttribute("aria-hidden", "true");
    A.ticks.forEach(function (t) {
      var label = el("span", "tune-tick", String(t));
      label.style.left = (100 * t / A.max) + "%";
      r.plot.appendChild(label);
    });
    r.val.textContent = unit;
  }
  function bar(value, max, cls) {
    var b = el("i", "tune-bar" + (cls ? " " + cls : ""));
    b.style.width = (100 * value / max) + "%";
    return b;
  }
  function line(value, max) {
    var l = el("i", "tune-line");
    l.style.left = (100 * value / max) + "%";
    return l;
  }
  function legend(id, keys) {
    keys.forEach(function (k) { $(id).appendChild(add(el("span", "key"), el("span", k[0]), k[1])); });
  }
  function at(c, rate) { return c.runs.filter(function (r) { return r.rate === rate; })[0]; }
  function byId(id) { return D.cards.filter(function (c) { return c.id === id; })[0]; }
  var P = D.promise, A40 = byId("a40"), A100 = byId("a100");

  /* ---------- 1. the promise ---------- */
  function promiseSection() {
    var Q = D.request;
    $("promise-finding").textContent = "The promise: out of every 100 requests, at least " + P.share_text + " show their first word within " +
      P.first_text + " seconds, and at least " + P.share_text + " have the whole answer within " + P.answer_text + " seconds.";
    [["The first word", "within " + P.first_text + " seconds", "Until then the screen is empty and nobody knows whether anything is happening."],
      ["The whole answer", "within " + P.answer_text + " seconds", "Counted from the moment the request was made, so time spent in a queue counts too."],
      ["No answer at all", "for at most " + P.unanswered_text + " % of requests", "A request that fails or is turned away also counts as late."]]
      .forEach(function (w) {
        $("promise-list").appendChild(add(el("div", "word"), el("dt", null, w[0]), el("dd", null, w[2]),
          add(el("dd", "word-fact"), el("span", null, "Promised"), w[1])));
      });
    $("promise-caption").textContent = "One request here is a question of about " + Q.prompt_tokens_text + " tokens (pieces of words) and an answer of exactly " +
      Q.tokens + " tokens, about " + Q.chars_text + " characters of text. The model is " + Q.model + ". Source: " + D.sources.promise + ".";
  }

  /* ---------- 2. one card's limit ---------- */
  function limitSection() {
    var A = D.share_axis;
    $("limit-finding").textContent = "One A40 kept the promise at " + A40.kept_text + " requests a second and broke it at " + A40.broke_text +
      ". One A100 kept it at " + A100.kept_text + " and broke it at " + A100.broke_text + ", so it takes about " + D.say.ratio_text + " times the load.";
    legend("limit-legend", [["sw sw-c", "promise kept"], ["sw cap-sw-broken", "promise broken"], ["sw tune-sw-line", "the share that was promised"]]);
    var chart = $("limit-chart");
    D.cards.forEach(function (c) {
      c.runs.forEach(function (r, i) {
        if (r.rate === c.broke) {
          chart.appendChild(add(el("div", "cap-gap"), add(el("span"), "The limit of the " + c.short + " is somewhere between " + c.kept_text + " and " + c.broke_text)));
        }
        var x = row(chart, i === 0 ? c.short : "", add(el("span"), el("b", null, r.rate_text), " a second"), i === 0, function () {
          return ["One " + c.short + ", " + r.rate_text + " requests a second", "Promise " + (r.kept ? "kept." : "broken."),
            "First word in time: " + r.first_text + " %.", "Whole answer in time: " + r.answer_text + " %.",
            "Of the requests in the last third: " + r.end_first_text + " % and " + r.end_answer_text + " %."];
        });
        add(x.plot, bar(100 * r.answer_share, A.max, r.kept ? "" : "broken"), line(100 * P.share, A.max));
        add(x.val, el("b", null, r.answer_text + " %"), " in time: " + (r.kept ? "kept" : "broken"));
      });
    });
    axis(chart, A, "% of requests answered in time");
    $("limit-caption").textContent = "Each step sent requests for " + D.request.seconds_text + " seconds. A step counts as kept only if its last third kept the promise as " +
      "well and answers were not getting slower and slower. Where exactly between the two steps the limit lies was not measured, so everything below " +
      "uses the lower one. Measured on " + D.cards.map(function (c) { return c.day + " (" + c.short + ")"; }).join(" and ") + ", UTC. Source: " + D.sources.records + ".";

    var table = $("limit-table"), head = el("tr"), body = el("tbody");
    ["Card", "Requests a second", "Requests sent", "First word in time", "Whole answer in time", "Whole answer in time, last third", "95 of 100 answers were done within", "Promise"]
      .forEach(function (h, i) { head.appendChild(el("th", null, h)); });
    D.cards.forEach(function (c) {
      c.runs.forEach(function (r) {
        var tr = el("tr");
        [c.short, r.rate_text, r.requests_text, r.first_text + " %", r.answer_text + " %", r.end_answer_text + " %", r.answer_p95_text + " s", r.kept ? "kept" : "broken"]
          .forEach(function (t) { tr.appendChild(el("td", null, t)); });
        body.appendChild(tr);
      });
    });
    add(table, add(el("thead"), head), body);
  }

  /* ---------- 3. how many cards ---------- */
  function cardsSection() {
    var S = D.demand, input = $("demand");
    input.max = S.max;
    input.value = S.default;
    legend("cards-legend", [["sw sw-c", "a card that answers requests"], ["sw cap-sw-spare", "a spare"]]);
    var rows = D.cards.map(function (c) {
      var box = el("div", "cap-card"), r = { c: c, count: el("div", "cap-count"), icons: el("div", "cap-icons"), fill: el("div", "bar"), use: el("div", "cap-use") };
      r.icons.setAttribute("aria-hidden", "true");
      add(box, add(el("div", "cap-name"), el("b", null, c.short), el("span", null, "up to " + c.kept_text + " a second")),
        r.icons, r.count, add(el("div", "track"), r.fill), r.use);
      $("cards-chart").appendChild(box);
      return r;
    });
    function show() {
      var n = Number(input.value);
      $("demand-out").textContent = n;
      rows.forEach(function (r) {
        var p = r.c.plan[n - 1];
        r.icons.textContent = "";
        for (var i = 0; i < p.need + S.spare; i++) r.icons.appendChild(el("i", i < p.need ? "" : "spare"));
        r.count.textContent = "";
        add(r.count, el("b", null, p.need + " + " + S.spare + " spare"), el("span", null, " = " + cards(p.need + S.spare)));
        r.fill.style.width = p.used + "%";
        r.use.textContent = "";
        add(r.use, el("b", null, p.used_text + " %"), " of the load that kept the promise, room for " + p.room_text + " more requests a second");
      });
      var a = A40.plan[n - 1], b = A100.plan[n - 1];
      $("cards-finding").textContent = n + (n === 1 ? " request" : " requests") + " a second: " + a.need + "\u00a0×\u00a0A40 or " + b.need + "\u00a0×\u00a0A100, plus " + S.spare + "\u00a0spare.";
      input.setAttribute("aria-valuetext", n + " requests a second");
    }
    input.addEventListener("input", show);
    show();
    $("cards-caption").textContent = "This is arithmetic on one card's measurement, not a measurement of several cards. It assumes that requests are spread evenly over them, " +
      "which was never tested here. The percentage leaves out the spare. A card that is close to 100 % has no room for a busy minute. Source: " + D.sources.code +
      " with " + D.sources.records + ".";
  }

  /* ---------- 4. beyond the limit ---------- */
  function breakingSection() {
    var A = D.time_axis, chart = $("breaking-chart");
    var x40 = at(A40, A40.broke), x100 = at(A100, A100.broke);
    $("breaking-finding").textContent = "Just past its limit, the A40 still began nearly every answer at once but wrote it too slowly. On the A100 requests had to wait " +
      "before their answer was even begun: " + x100.wait_text + " seconds on average near the end.";
    legend("breaking-legend", [["sw sw-w", "waiting for the first word"], ["sw sw-c", "the answer is being written"], ["sw tune-sw-line", "the time promised for the whole answer"]]);
    D.cards.forEach(function (c) {
      [c.kept, c.broke].forEach(function (rate, i) {
        var r = at(c, rate);
        var x = row(chart, i === 0 ? c.short : "", add(el("span"), el("b", null, r.rate_text), " a second, " + (r.kept ? "kept" : "broken")), i === 0, function () {
          return ["One " + c.short + ", " + r.rate_text + " requests a second", "Average of the requests in the last third:",
            r.wait_text + " s until the first word.", r.write_text + " s to write the answer."];
        });
        add(x.plot, bar(r.wait_s, A.max, "wait"), bar(r.write_s, A.max, "write"), line(P.answer_s, A.max));
        add(x.val, el("b", null, r.whole_text + " s"), " in all");
      });
    });
    axis(chart, A, "seconds");

    var top = A40.runs[A40.runs.length - 1], S = D.say;
    [["Why the A40 was slow.", " A card works on many answers at once and shares its speed among them. At " + x40.rate_text + " requests a second the server's log shows up to " +
        x40.log_running + " answers in progress and nobody waiting in the server. Near the end, writing an answer took " + x40.write_text + " seconds on average, against " +
        at(A40, A40.kept).write_text + " at the step before."],
      ["Why requests queued on the A100.", " The server's log shows that it never worked on more than " + S.places + " requests at once. At " + x100.rate_text +
        " a second all those places were taken and up to " + x100.log_waiting + " requests waited for one. The card's memory was not the reason: at most " + S.memory_text +
        " % of the room for running answers was in use. Whether the card would keep the promise at a higher load with more places was not tried."],
      ["This may not be a difference between the two cards.", " One step further, at " + top.rate_text + " requests a second, the A40 also had " + top.log_running +
        " requests in progress and first words came late there too (the rest waited in the program that sends the requests, which was limited to the same number). " +
        "A longer test just past the limit might have filled the A40's places as well; that is a guess, not a measurement."]]
      .forEach(function (n) { $("breaking-notes").appendChild(add(el("li"), el("b", null, n[0]), n[1])); });
    $("breaking-caption").textContent = "Averages of the requests that were due in the last third of each step. The server writes a line about itself every ten seconds, " +
      "so short peaks between two lines are not seen. Source: " + D.sources.records + ".";
  }

  /* ---------- 5. the shortcut ---------- */
  function peakSection() {
    var A = D.rate_axis, S = D.say, chart = $("peak-chart");
    $("peak-finding").textContent = "The peak measured here earlier was " + A100.peak_text + " requests a second for the A100, yet it kept the promise at " + A100.kept_text +
      ". For the A40 the peak was " + A40.peak_text + ", a little more than the " + A40.kept_text + " at which it kept the promise.";
    D.cards.forEach(function (c) {
      [["peak", "earlier peak figure", c.peak, c.peak_text, "with " + c.peak_open + " kept open"],
        ["kept", "promise kept at", c.kept, c.kept_text, "with up to " + c.open_at_kept + " open"]].forEach(function (k, i) {
        var x = row(chart, i === 0 ? c.short : "", k[1], i === 0, function () {
          return ["One " + c.short + ", " + k[1], k[3] + " requests a second, " + k[4] + "."];
        });
        x.plot.appendChild(bar(k[2], A.max, k[0] === "peak" ? "wait" : ""));
        add(x.val, el("b", null, k[3]), " " + k[4]);
      });
    });
    axis(chart, A, "requests a second");
    $("peak-caption").textContent = "For " + S.compared + " requests a second the peak would give " + S.by_peak.a40 + " × A40 and " + S.by_peak.a100 + " × A100; the promise gives " +
      S.by_promise.a40 + " and " + S.by_promise.a100 + ", without spares. So the shortcut came out right for one card and wrong for the other, and the peak itself does not say which. " +
      "Keeping " + A100.peak_open + " requests open did not fill the A100. Same model, same kind of request. Sources: " + D.sources.peak + " and " + D.sources.records + ".";
  }

  promiseSection();
  limitSection();
  cardsSection();
  breakingSection();
  peakSection();
})();
