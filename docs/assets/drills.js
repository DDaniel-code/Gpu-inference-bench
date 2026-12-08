/* The page reads everything from window.DRILLS_DATA (docs/data/drills-data.js), which
   scripts/build_drills.py generates from results/reliability/stub/. */
(function () {
  "use strict";
  var D = window.DRILLS_DATA;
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
  function times(n) { return n === 1 ? "once" : n + " times"; }
  function allOr(n, of) { return n === of ? "all " + of : n + " of " + of; }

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

  function runLines(f, r, i) {
    var lines = [f.name + ", drill " + (i + 1) + " of " + f.runs.length];
    if (r.mttd_text == null) return lines.concat(["Not noticed."]);
    lines.push("Noticed after " + r.mttd_text + " s: " + f.noticed_as + ".");
    lines.push(r.mttr_text == null ? "Not working again when the drill ended." : "Answering again, and checked, after " + r.mttr_text + " s.");
    if (r.restart_text != null) lines.push("Of the repair: " + (r.failed_text != null ? r.failed_text + " s on restarts that failed, " : "") +
      r.restart_text + " s restarting, " + r.check_text + " s checking that it answers.");
    if (r.restarts_failed) lines.push(times(r.restarts_failed).replace(/^./, function (c) { return c.toUpperCase(); }) + " the restart itself failed.");
    if (r.due != null) lines.push(r.failed + " of the " + r.due + " ordinary requests in that time got no answer.");
    return lines;
  }

  /* ---------- 1. the drills ---------- */
  function drillsSection() {
    var T = D.totals;
    $("drills-finding").textContent = "The server was broken " + T.drills + " times, in " + D.faults.length + " different ways. " +
      (T.recovered === T.drills
        ? "Every time, the fault was noticed and the server was answering again without anyone stepping in."
        : "The fault was noticed " + T.detected + " times, and " + T.recovered + " times the server was answering again without anyone stepping in.");
    $("drills-how").textContent = "Each thin bar is one drill, and each fault was tried " + times(D.repeats) + ". The bar starts at the moment the " +
      "server was broken. Its first part is the time in which nothing had been noticed yet. Its second part is the repair: restarting the server " +
      "and checking that it really answers. The bar ends when people could rely on it again.";

    var legend = $("drills-legend");
    [["sw sw-w", "broken, not yet noticed"], ["sw sw-c", "noticed: being restarted and checked"]].forEach(function (k) {
      var item = el("span", "key");
      item.appendChild(el("span", k[0]));
      item.appendChild(doc.createTextNode(k[1]));
      legend.appendChild(item);
    });

    var chart = $("drills-chart");
    var pct = function (s) { return (100 * s / D.axis_max) + "%"; };
    function grid(plot) {
      D.ticks.forEach(function (t) {
        var g = el("i", "d-grid");
        g.style.left = pct(t);
        plot.appendChild(g);
      });
    }
    D.faults.forEach(function (f) {
      var row = el("div", "drill");
      var name = el("div", "drill-name");
      name.appendChild(el("b", null, f.name));
      name.appendChild(el("span", null, f.what));
      row.appendChild(name);

      var plot = el("div", "drill-plot");
      grid(plot);
      f.runs.forEach(function (r, i) {
        var run = el("div", "drill-run");
        run.tabIndex = 0;
        run.setAttribute("role", "img");
        run.setAttribute("aria-label", runLines(f, r, i).join(" "));
        if (r.mttd != null) {
          var wait = el("i", "d-wait");
          wait.style.width = "max(2px, " + pct(r.mttd) + ")";
          run.appendChild(wait);
          if (r.mttr != null) {
            var fix = el("i", "d-fix");
            fix.style.width = "calc(" + pct(r.mttr - r.mttd) + " - 2px)";
            run.appendChild(fix);
          }
        }
        var show = function (e) {
          var b = run.getBoundingClientRect();
          showTip(runLines(f, r, i), e && e.clientX != null ? e.clientX : b.left + 20, e && e.clientY != null ? e.clientY : b.bottom);
        };
        run.addEventListener("pointermove", show);
        run.addEventListener("pointerleave", hideTip);
        run.addEventListener("focus", function () { show(null); });
        run.addEventListener("blur", hideTip);
        plot.appendChild(run);
      });
      row.appendChild(plot);

      var val = el("div", "drill-val");
      if (f.mttd_text == null) {
        val.appendChild(doc.createTextNode("never noticed"));
      } else {
        val.appendChild(el("b", null, f.mttd_text + " s"));
        val.appendChild(doc.createTextNode(" to notice"));
        val.appendChild(el("br"));
        if (f.mttr_text == null) {
          val.appendChild(doc.createTextNode("never recovered"));
        } else {
          val.appendChild(el("b", null, f.mttr_text + " s"));
          val.appendChild(doc.createTextNode(" until it worked again"));
        }
      }
      row.appendChild(val);
      chart.appendChild(row);
    });

    var axis = el("div", "drill drill-axis");
    axis.appendChild(el("div", "drill-name"));
    var scale = el("div", "drill-plot");
    D.ticks.forEach(function (t) {
      var label = el("span", "d-tick", String(t));
      label.style.left = pct(t);
      scale.appendChild(label);
    });
    axis.appendChild(scale);
    axis.appendChild(el("div", "drill-val", "seconds since the server was broken"));
    axis.setAttribute("aria-hidden", "true");
    chart.appendChild(axis);

    $("drills-caption").textContent = "The two numbers on the right are the middle value of the " + D.repeats + " drills. Run on " + D.day +
      " (UTC) against the stand-in server, with " + D.load.rate_text + " ordinary requests a second arriving throughout. " +
      "The moment of each fault was picked so that it did not line up with the watcher's rhythm.";

    var table = $("drills-table");
    var head = el("tr");
    ["Fault", "Drill", "Noticed after", "Noticed as", "Working again after", "of which restarting", "of which checking", "Restarts that failed", "Requests without an answer"]
      .forEach(function (h) { head.appendChild(el("th", null, h)); });
    var thead = el("thead"); thead.appendChild(head); table.appendChild(thead);
    var body = el("tbody");
    D.faults.forEach(function (f) {
      f.runs.forEach(function (r, i) {
        var tr = el("tr");
        [f.name, String(i + 1), r.mttd_text == null ? "not noticed" : r.mttd_text + " s", r.mttd_text == null ? "" : f.noticed_short,
         r.mttr_text == null ? "not recovered" : r.mttr_text + " s", r.restart_text == null ? "" : r.restart_text + " s",
         r.check_text == null ? "" : r.check_text + " s", String(r.restarts_failed), r.due == null ? "" : r.failed + " of " + r.due]
          .forEach(function (c) { tr.appendChild(el("td", null, c)); });
        body.appendChild(tr);
      });
    });
    table.appendChild(body);
  }

  function tiles(node, list) {
    list.forEach(function (t) {
      var tile = el("div", "tile");
      tile.appendChild(el("p", "tile-label", t[0]));
      tile.appendChild(el("p", "tile-value", t[1]));
      tile.appendChild(el("p", "tile-note", t[2]));
      node.appendChild(tile);
    });
  }

  /* ---------- 2. noticing ---------- */
  function noticeSection() {
    var P = D.policy, quick = D.quickest, late = D.slowest;
    $("notice-finding").textContent = "A server that disappears is noticed in about " + quick.mttd_text + " s. One that is still there but " +
      "no longer answers takes about " + late.mttd_text + " s, because the only way to tell is to ask and wait.";
    tiles($("notice-tiles"), [
      ["A real question", "every " + P.interval_text + " s", "one short request, answered with one word"],
      ["Counts as a bad answer", "no answer in " + P.timeout_text + " s", "or an error message, or an answer slower than " + P.slow_text + " s"],
      ["Counts as broken", P.fail_after + " bad answers in a row", "one bad answer alone is not an alarm"],
    ]);
    $("notice-caption").textContent = "When the server's program is gone, the supervisor sees that directly and does not wait for a second bad " +
      "answer. When the program is frozen or slow, it has to wait for the time limit, " + P.fail_after + " times: that is why “" +
      late.name.toLowerCase() + "” takes longest to notice. A shorter time limit would notice sooner and would also raise false alarms " +
      "whenever the server is merely busy. That trade is a decision, written down in one place.";
  }

  /* ---------- 3. recovering ---------- */
  function workingSection() {
    var T = D.totals, P = D.policy;
    $("working-finding").textContent = "After the supervisor had declared the server recovered, " +
      (T.failed_after === 0 ? "not one" : T.failed_after) + " of the ordinary requests failed. While the incidents lasted, " +
      T.failed_during_text + " of " + T.due_during_text + " got no answer.";
    tiles($("working-tiles"), [
      ["Declared recovered after", P.verify + " real answers in a row", "from the restarted server, not when its program is up"],
      ["Restarts that failed", String(T.restarts_failed), T.restarts_failed ? "the supervisor waited and tried again, " + allOr(T.recovered_after_failed_restart, T.with_failed_restart) + " such drills recovered" : "every restart came up at the first try"],
      ["Requests that failed after “recovered”", String(T.failed_after), "of " + T.after_text + " that arrived after an incident was closed"],
    ]);
    $("working-caption").textContent = "The project's tests include the case this rule exists for: a server that comes back after every " +
      "restart, reports itself as healthy, and fails every request. The supervisor restarts it as often as it is allowed to, never calls it " +
      "recovered, and records that it gave up. That case is not among the drills above, in which a restart did repair the fault.";
  }

  drillsSection();
  noticeSection();
  workingSection();
})();
