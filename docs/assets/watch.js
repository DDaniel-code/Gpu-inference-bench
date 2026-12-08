/* The page reads everything from window.WATCH_DATA (docs/data/watch-data.js), which
   scripts/build_watch.py generates from results/raw/ and observability/rules.yaml. */
(function () {
  "use strict";
  var D = window.WATCH_DATA;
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

  var NS = "http://www.w3.org/2000/svg";
  function $(id) { return doc.getElementById(id); }
  function el(tag, cls, text) {
    var n = doc.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  }
  function svg(tag, attrs, text) {
    var n = doc.createElementNS(NS, tag);
    for (var k in attrs) n.setAttribute(k, attrs[k]);
    if (text != null) n.textContent = text;
    return n;
  }
  function mmss(s) {
    var m = Math.floor(s / 60), r = Math.floor(s - 60 * m);
    return m + ":" + (r < 10 ? "0" : "") + r;
  }
  function segmented(node, options, value, onPick) {
    node.textContent = "";
    options.forEach(function (o) {
      var b = el("button", null, o.label);
      b.type = "button";
      b.disabled = !!o.disabled;
      b.setAttribute("aria-pressed", String(o.value === value));
      b.addEventListener("click", function () { onPick(o.value); });
      node.appendChild(b);
    });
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

  /* ---------- 1. the recording ---------- */
  var state = { run: "stalled", zoom: "all" };
  var chart = $("rec-chart");

  function longest(run) {
    return run.alerts.reduce(function (a, b) { return !a || b.to - b.from > a.to - a.from ? b : a; }, null);
  }
  function range(run) {
    var a = longest(run);
    if (state.zoom === "all" || !a) return [0, run.seconds];
    return [Math.max(0, a.from - 8), Math.min(run.seconds, a.to + 8)];
  }

  function draw() {
    var run = D.runs[state.run];
    var x0x1 = range(run), x0 = x0x1[0], x1 = x0x1[1];
    var W = Math.max(320, chart.clientWidth), left = 46, right = 14;
    var topA = 44, hA = 150, gap = 46, hB = 104, topB = topA + hA + gap, H = topB + hB + 46;
    var maxOpen = Math.max.apply(null, run.open);
    var X = function (t) { return left + (t - x0) / (x1 - x0) * (W - left - right); };
    var YA = function (v) { return topA + hA - v / 100 * hA; };
    var YB = function (v) { return topB + hB - v / maxOpen * hB; };
    var s = svg("svg", { viewBox: "0 0 " + W + " " + H, width: W, height: H, "aria-hidden": "true" });

    // shaded: the GPU idle while requests were open (the span the alert rule judges)
    run.alerts.forEach(function (a) {
      if (a.to < x0 || a.from > x1) return;
      var xa = X(Math.max(a.from, x0)), xb = X(Math.min(a.to, x1));
      s.appendChild(svg("rect", { x: xa, y: topA - 8, width: Math.max(2, xb - xa), height: topB + hB - topA + 8, class: "w-band" }));
      if (a.fired >= x0 && a.fired <= x1) {
        var xf = X(a.fired);
        s.appendChild(svg("path", { d: "M" + (xf - 5) + " " + (topA - 17) + "h10l-5 9z", class: "w-flag" }));
      }
    });

    // grid, baselines and axis labels
    [[topA, hA, [0, 50, 100], YA, "%"], [topB, hB, [0, maxOpen / 2, maxOpen], YB, ""]].forEach(function (c) {
      c[2].forEach(function (v) {
        s.appendChild(svg("line", { x1: left, x2: W - right, y1: c[3](v), y2: c[3](v), class: v === 0 ? "w-base" : "w-grid" }));
        s.appendChild(svg("text", { x: left - 8, y: c[3](v) + 4, class: "w-tick", "text-anchor": "end" }, Math.round(v) + c[4]));
      });
    });
    s.appendChild(svg("text", { x: left, y: topA - 26, class: "w-title" }, "GPU at work"));
    s.appendChild(svg("text", { x: left, y: topB - 14, class: "w-title" }, "Requests open"));
    var step = x1 - x0 > 120 ? 60 : x1 - x0 > 40 ? 10 : 5;
    for (var t = Math.ceil(x0 / step) * step; t <= x1; t += step) {
      s.appendChild(svg("text", { x: X(t), y: topB + hB + 19, class: "w-tick", "text-anchor": "middle" }, mmss(t)));
      s.appendChild(svg("line", { x1: X(t), x2: X(t), y1: topB + hB, y2: topB + hB + 5, class: "w-base" }));
    }
    s.appendChild(svg("text", { x: left, y: H - 6, class: "w-tick" }, "minutes and seconds into the run"));

    // the two series, as steps: a sample holds until the next one
    function path(values, Y) {
      var d = "", pen = false;
      for (var i = 0; i < run.t.length; i++) {
        if (run.t[i] < x0 - 1 || run.t[i] > x1 + 1) continue;
        var x = X(Math.min(Math.max(run.t[i], x0), x1)), y = Y(values[i]);
        d += pen ? "H" + x.toFixed(1) + "V" + y.toFixed(1) : "M" + x.toFixed(1) + " " + y.toFixed(1);
        pen = true;
      }
      return d;
    }
    s.appendChild(svg("path", { d: path(run.util, YA), class: "w-line" }));
    s.appendChild(svg("path", { d: path(run.open, YB), class: "w-line" }));

    var cross = svg("line", { y1: topA - 8, y2: topB + hB, class: "w-cross", visibility: "hidden" });
    s.appendChild(cross);
    chart.textContent = "";
    chart.appendChild(s);

    function at(clientX, clientY) {
      var box = chart.getBoundingClientRect();
      var tt = x0 + (clientX - box.left - left) / (W - left - right) * (x1 - x0);
      if (tt < x0 || tt > x1) { leave(); return; }
      var i = 0;
      while (i + 1 < run.t.length && run.t[i + 1] <= tt) i++;
      var hit = run.alerts.filter(function (a) { return run.t[i] >= a.from && run.t[i] < a.to; })[0];
      cross.setAttribute("x1", X(run.t[i]));
      cross.setAttribute("x2", X(run.t[i]));
      cross.setAttribute("visibility", "visible");
      var lines = [mmss(run.t[i]) + " into the run", "GPU at work: " + run.util[i] + " %", "Requests open: " + run.open[i]];
      if (hit) {
        lines.push(run.t[i] < hit.fired ? "Idle with work waiting: alert not yet raised" : "Alert raised " + (run.t[i] - hit.fired).toFixed(1) + " s ago");
      }
      showTip(lines, clientX, clientY);
    }
    function leave() { tip.hidden = true; cross.setAttribute("visibility", "hidden"); }
    chart.onpointermove = function (e) { at(e.clientX, e.clientY); };
    chart.onpointerdown = function (e) { at(e.clientX, e.clientY); };
    chart.onpointerleave = leave;
    chart.onblur = leave;

    var n = run.alerts.length;
    chart.setAttribute("aria-label", "GPU utilisation and open requests over " + mmss(run.seconds) + " minutes. " +
      (n ? n + " spans in which the GPU was idle while requests were open; details in the table below." : "No span in which the GPU was idle while requests were open."));
  }

  function render() {
    var run = D.runs[state.run], n = run.alerts.length;
    segmented($("rec-run"), [{ value: "stalled", label: D.runs.stalled.label }, { value: "again", label: D.runs.again.label }], state.run,
      function (v) { state.run = v; if (!D.runs[v].alerts.length) state.zoom = "all"; render(); });
    segmented($("rec-zoom"), [{ value: "all", label: "Whole run" }, { value: "longest", label: "Longest stall", disabled: !n }], state.zoom,
      function (v) { state.zoom = v; render(); });

    $("rec-finding").textContent = n
      ? n + " times in " + Math.round(run.seconds / 60) + " minutes the GPU did nothing while requests were waiting. The longest stop lasted " + run.longest_text +
        " seconds. In all, " + run.idle_text + " of " + run.timed_text + " measured seconds were lost (" + run.idle_share_text + " %)."
      : "The same server, model and test a day later: no stop at all. Repeats of the same test agreed within " + run.spread_text + " %.";

    var legend = $("rec-legend");
    legend.textContent = "";
    [["sw sw-c", "what was recorded, twice a second"]].concat(n ? [["sw w-sw-band", "GPU idle while requests were open"], ["w-sw-flag", "moment the alert rule would have fired"]] : [])
      .forEach(function (k) {
        var item = el("span", "key");
        item.appendChild(el("span", k[0]));
        item.appendChild(doc.createTextNode(k[1]));
        legend.appendChild(item);
      });

    $("rec-caption").textContent = "Recorded on " + run.day + " from " + run.start_utc + " UTC on an " + D.card + " card serving " + D.model +
      ". A stage of the benchmark: " + run.timed_text + " measured seconds with short pauses in between, during which no requests are open. " +
      "GPU at work is the utilisation the card reports; requests open is counted from the load generator's records.";

    var table = $("rec-table");
    table.textContent = "";
    var head = el("tr");
    ["Stall", "Began (UTC)", "Into the run", "GPU idle for", "Alert after", "Requests open"].forEach(function (h) { head.appendChild(el("th", null, h)); });
    var thead = el("thead"); thead.appendChild(head); table.appendChild(thead);
    var body = el("tbody");
    run.alerts.forEach(function (a, i) {
      var tr = el("tr");
      [String(i + 1), a.clock, mmss(a.from), a.idle_text + " s", a.wait_text + " s", String(a.open)].forEach(function (c) { tr.appendChild(el("td", null, c)); });
      body.appendChild(tr);
    });
    if (!n) {
      var tr = el("tr"), td = el("td", null, "No stall in this recording.");
      td.colSpan = 6; tr.appendChild(td); body.appendChild(tr);
    }
    table.appendChild(body);
    draw();
  }

  /* ---------- 2. the rule ---------- */
  function ruleSection() {
    var run = D.runs.stalled, e = D.elsewhere;
    $("rule-finding").textContent = "“Requests are open and the GPU has done nothing for " + D.rule.for_text +
      " seconds.” Checked against the recording, this rule speaks up " + run.alerts.length + " times, each time " +
      run.alerts[0].wait_text + " seconds after a stall began.";
    var tiles = $("rule-tiles");
    [["Alerts in the run that stalled", String(run.alerts.length), "one for every stall, none missed"],
     ["Alerts in the same test a day later", String(D.runs.again.alerts.length), "nothing to report, and it stays quiet"],
     ["Alerts on the rented cloud cards", String(e.aws.alerts), "in " + e.aws.timed_text + " measured seconds on " + e.aws.stages + " runs"]]
      .forEach(function (t) {
        var tile = el("div", "tile");
        tile.appendChild(el("p", "tile-label", t[0]));
        tile.appendChild(el("p", "tile-value", t[1]));
        tile.appendChild(el("p", "tile-note", t[2]));
        tiles.appendChild(tile);
      });
    $("rule-caption").textContent = "On the shared research cluster the same rule also finds " + e.cluster.alerts + " shorter stalls (at most " +
      e.cluster.longest_text + " s) in " + e.cluster.timed_text + " measured seconds of the other " + e.cluster.stages +
      " runs. Nobody had seen those before the rule was run over the old records. They are real, not false alarms: each one made a test slower.";
  }

  /* ---------- 3. all rules ---------- */
  function rulesSection() {
    var list = $("rules-list");
    D.rules.forEach(function (r) {
      var card = el("div", "word");
      var chip = el("span", "chip", r.severity === "page" ? "calls a person" : "leaves a note");
      chip.dataset.status = r.severity === "page" ? "measured" : "planned";
      card.appendChild(chip);
      card.appendChild(el("p", "rule-text", r.summary));
      card.appendChild(el("p", "rule-look", "First look: " + r.first_look));
      list.appendChild(card);
    });
    var obj = $("objectives");
    D.objectives.forEach(function (o) {
      obj.appendChild(el("li", null, o.description + " Target: " + o.objective_text + " % of the time."));
    });
  }

  render();
  ruleSection();
  rulesSection();
  var pending = null;
  window.addEventListener("resize", function () { clearTimeout(pending); pending = setTimeout(draw, 120); });
})();
