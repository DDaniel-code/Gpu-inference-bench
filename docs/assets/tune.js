/* The page reads everything from window.TUNE_DATA (docs/data/tune-data.js), which
   scripts/build_tune.py generates from results/raw_finetune/. */
(function () {
  "use strict";
  var D = window.TUNE_DATA;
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
  function texts(n) { return n === 1 ? "1 text" : n + " texts"; }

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

  /* ---------- 1. three ways ---------- */
  function waysSection() {
    var light = D.methods.filter(function (m) { return !m.all; });
    $("ways-finding").textContent = "Training every number of a model is the heavy way. The light ways leave the model's " +
      D.model.total_text + " billion numbers alone and train a small addition, about " + light[0].share_text + " % of that size.";
    var dl = $("ways-list");
    D.methods.forEach(function (m) {
      var box = el("div", "word");
      var small = m.need[0];
      add(box, el("dt", null, m.name), el("dd", null, m.what),
        add(el("dd", "word-fact"), el("span", null, "Numbers that are trained"),
          m.all ? "all " + m.trained_text : m.trained_text + ", added to the " + D.model.total_text + " billion"),
        add(el("dd", "word-fact"), el("span", null, "Memory for the smallest step measured"),
          small.peak_text + " GB, with " + small.tokens_text + " tokens in the step"));
      dl.appendChild(box);
    });
    $("ways-caption").textContent = "The model is " + D.model.repo + ", stored with 16 bits for each number. Every combination ran " +
      D.plan.warmup + " steps to warm up and then " + D.plan.timed + " that were timed. Sources: " + D.sources.plan + " and " + D.sources.records + ".";
  }

  /* ---------- 2. does it fit ---------- */
  function fitSection() {
    var S = D.say, A = D.memory_axis;
    var pct = function (gb) { return (100 * gb / A.max) + "%"; };
    $("fit-finding").textContent = "Training every number needed at least " + S.full_min_text + " GB of memory, however little text was in the step. " +
      "Of the three cards only the " + list(S.full_cards) + " has that much. The two light ways fitted on all three cards with up to " +
      S.light_all_text + " tokens in a step.";

    var legend = $("fit-legend");
    [["sw sw-c", "the most memory a step needed"], ["sw tune-sw-line", "how much memory a card has"]].forEach(function (k) {
      legend.appendChild(add(el("span", "key"), el("span", k[0]), k[1]));
    });

    var chart = $("fit-chart");
    var cards = D.cards.slice().sort(function (a, b) { return a.memory_gb - b.memory_gb; });
    function lines(plot) {
      cards.forEach(function (c) {
        var l = el("i", "tune-line");
        l.style.left = pct(c.memory_gb);
        plot.appendChild(l);
      });
    }

    var head = el("div", "tune-row tune-head");
    var names = el("div", "tune-plot");
    cards.forEach(function (c, i) {
      var near = i > 0 && (c.memory_gb - cards[i - 1].memory_gb) / A.max < 0.1;
      var label = el("span", "tune-card" + (near ? " after" : ""), c.short);
      label.style.left = pct(c.memory_gb);
      names.appendChild(label);
    });
    add(head, el("div", "tune-name"), el("div", "tune-sub"), names, el("div", "tune-val"));
    head.setAttribute("aria-hidden", "true");
    chart.appendChild(head);

    D.methods.forEach(function (m) {
      m.need.forEach(function (n, i) {
        var row = el("div", "tune-row" + (i === 0 ? " first" : ""));
        var name = el("div", "tune-name");
        if (i === 0) name.appendChild(el("b", null, m.name));
        var sub = el("div", "tune-sub", n.tokens_text + " tokens in a step");
        var plot = el("div", "tune-plot");
        var val = el("div", "tune-val");
        if (n.peak_gb != null) {
          lines(plot);
          var bar = el("i", "tune-bar");
          bar.style.width = pct(n.peak_gb);
          plot.appendChild(bar);
          add(val, el("b", null, n.peak_text + " GB"), " " + n.fits_text);
        } else {
          plot.appendChild(el("span", "tune-none", "more than the largest card holds"));
          val.textContent = n.fits_text;
        }
        var say = function () {
          var out = [m.name + ", " + n.tokens_text + " tokens in a step"];
          out.push(n.peak_gb != null ? "Most memory in use: " + n.peak_text + " GB." : "Ran out of memory on every card, so its need was not measured.");
          D.cards.forEach(function (c) {
            out.push(c.short + " (" + c.memory_text + " GB): " + (n.fits.indexOf(c.id) >= 0 ? "ran" : "did not fit"));
          });
          out.push("Tried as " + n.shapes.join(" and as ") + " (texts × tokens each).");
          return out;
        };
        row.setAttribute("role", "img");
        row.setAttribute("aria-label", say().join(" "));
        tell(row, say);
        add(row, name, sub, plot, val);
        chart.appendChild(row);
      });
    });

    var axis = el("div", "tune-row tune-axis");
    var scale = el("div", "tune-plot");
    A.ticks.forEach(function (t) {
      var label = el("span", "tune-tick", String(t));
      label.style.left = pct(t);
      scale.appendChild(label);
    });
    add(axis, el("div", "tune-name"), el("div", "tune-sub"), scale, el("div", "tune-val", "GB of memory"));
    axis.setAttribute("aria-hidden", "true");
    chart.appendChild(axis);

    /* where the 4-bit way needed less memory than LoRA, and where more */
    var lora = D.methods.filter(function (m) { return m.key === "lora"; })[0];
    var qlora = D.methods.filter(function (m) { return m.key === "qlora"; })[0];
    var less = [], more = [];
    lora.need.forEach(function (n, i) {
      var q = qlora.need[i];
      if (n.peak_gb == null || q.peak_gb == null) return;
      (q.peak_gb < n.peak_gb ? less : more).push(n.tokens_text);
    });
    var days = D.cards.map(function (c) { return c.day; }).filter(function (d, i, a) { return a.indexOf(d) === i; }).sort();
    $("fit-caption").textContent = "The memory is what the training program had in use at its highest point; the card needs a little more for the " +
      "software around it. For the same step it was the same on every card that ran it. QLoRA needed less memory than LoRA with " + list(less) +
      " tokens in a step" + (more.length ? " and more with " + list(more) + ", which was not looked into" : "") + ". A step with " + S.nowhere_text +
      " tokens ran out of memory on every card, in all three ways, so there is no bar for it. A card's memory is what its driver reports (" +
      D.cards.map(function (c) { return c.short + " " + c.memory_text + " GB"; }).join(", ") + "), in GB of 10^9 bytes, so it differs a little from the " +
      "round number in the card's name. Measured on " + list(days) + " (UTC). Source: " + D.sources.records + ".";
  }

  /* ---------- 3. how fast ---------- */
  function speedSection() {
    var S = D.say, A = D.speed_axis, P = D.plan;
    var pct = function (v) { return (100 * v / A.max) + "%"; };
    $("speed-finding").textContent = "With " + S.speed_tokens_text + " tokens in a step, the " + S.fast + " trained " + S.fast_over_slow_text +
      " times as fast as the " + S.slow + " with LoRA. Storing the model with 4 bits costs speed on every card: QLoRA ran at " +
      S.qlora_low_text + " to " + S.qlora_high_text + " % of LoRA's speed.";

    var chart = $("speed-chart");
    var rows = [];
    D.methods.forEach(function (m) {
      D.cards.forEach(function (c, i) {
        var row = el("div", "tune-row" + (i === 0 ? " first" : ""));
        var name = el("div", "tune-name");
        if (i === 0) name.appendChild(el("b", null, m.name));
        var sub = add(el("div", "tune-sub"), el("b", null, c.short), " " + c.vram_gb + " GB");
        var plot = el("div", "tune-plot");
        A.ticks.forEach(function (t) {
          var g = el("i", "tune-grid");
          g.style.left = pct(t);
          plot.appendChild(g);
        });
        var bar = el("i", "tune-bar");
        var none = el("span", "tune-none", "does not fit");
        add(plot, bar, none);
        var val = el("div", "tune-val");
        row.setAttribute("role", "img");
        add(row, name, sub, plot, val);
        chart.appendChild(row);
        var r = { m: m, c: c, row: row, bar: bar, none: none, val: val, cell: null };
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
    add(axis, el("div", "tune-name"), el("div", "tune-sub"), scale, el("div", "tune-val", "tokens trained per second"));
    axis.setAttribute("aria-hidden", "true");
    chart.appendChild(axis);

    function speedLines(r) {
      var c = r.cell;
      var out = [r.m.name + " on the " + r.c.short + ", " + texts(c.batch) + " of " + P.seq_text + " tokens in a step"];
      if (!c.ok) return out.concat(["Ran out of memory: the " + r.c.short + " has " + r.c.memory_text + " GB."]);
      out.push(c.tok_s_text + " tokens trained per second.");
      out.push(c.step_text + " s for one step.");
      out.push("Most memory in use: " + c.peak_text + " GB of " + r.c.memory_text + ".");
      if (c.busy_text != null) out.push("The card was busy " + c.busy_text + " % of the time.");
      return out;
    }

    function show(tokens) {
      rows.forEach(function (r) {
        var c = r.m.speed.filter(function (x) { return x.card === r.c.id && x.tokens === tokens && x.seq_len === P.seq; })[0];
        r.cell = c;
        r.bar.style.width = c.ok ? pct(c.tok_s) : "0";
        r.bar.hidden = !c.ok;
        r.none.hidden = c.ok;
        r.row.dataset.state = c.ok ? "ok" : "none";
        r.val.textContent = "";
        if (c.ok) add(r.val, el("b", null, c.tok_s_text), " tokens a second");
        else r.val.textContent = "ran out of memory";
        r.row.setAttribute("aria-label", speedLines(r).join(" "));
      });
      pick.querySelectorAll("button").forEach(function (b) { b.setAttribute("aria-pressed", String(Number(b.dataset.tokens) === tokens)); });
    }

    var pick = $("speed-pick");
    D.sizes.filter(function (s) { return D.speed_sizes.indexOf(s.tokens) >= 0; }).forEach(function (s) {
      var b = el("button", null, texts(s.texts));
      b.type = "button";
      b.dataset.tokens = s.tokens;
      b.addEventListener("click", function () { show(s.tokens); });
      pick.appendChild(b);
    });
    show(D.speed_default);

    $("speed-caption").textContent = "Every text here has " + P.seq_text + " tokens, so the three choices are steps of " +
      D.sizes.filter(function (s) { return D.speed_sizes.indexOf(s.tokens) >= 0; }).map(function (s) { return s.tokens_text; }).join(", ") +
      " tokens. Tokens trained per second is the tokens in one step divided by the time of the middle one of the " + P.timed + " timed steps. " +
      "In all, " + S.ran + " of the " + S.combinations + " combinations of card, way of training and step ran; the others ran out of memory. " +
      "The bars keep one scale when the choice changes. Source: " + D.sources.records + ".";

    /* every combination, as a table */
    var table = $("speed-table");
    var head = el("tr");
    ["Way of training", "Texts × tokens each"].concat(D.cards.map(function (c) { return c.short + ": tokens per second"; }), ["Most memory in use"])
      .forEach(function (h) { head.appendChild(el("th", null, h)); });
    table.appendChild(add(el("thead"), head));
    var body = el("tbody");
    D.methods.forEach(function (m) {
      var shapes = m.speed.filter(function (x) { return x.card === D.cards[0].id; });
      shapes.forEach(function (sh) {
        var tr = el("tr");
        var cells = D.cards.map(function (c) {
          return m.speed.filter(function (x) { return x.card === c.id && x.shape === sh.shape; })[0];
        });
        var ran = cells.filter(function (x) { return x.ok; });
        [m.name, sh.shape].concat(cells.map(function (x) { return x.ok ? x.tok_s_text : "does not fit"; }),
          [ran.length ? ran[ran.length - 1].peak_text + " GB" : "not measured"])
          .forEach(function (t) { tr.appendChild(el("td", null, t)); });
        body.appendChild(tr);
      });
    });
    table.appendChild(body);
  }

  /* ---------- 4. what is not shown ---------- */
  function openSection() {
    var S = D.say;
    add($("open-full"), el("b", null, "The settings used for full fine-tuning would not train a model well."),
      " After the warm-up steps the model's error stood at " + S.full_first_loss_text + ", where LoRA on the same text had " +
      S.lora_first_loss_text + ", and in " + S.full_ended_higher + " of its " + S.full_cells + " combinations the error was higher at the end " +
      "than at the start. The size of each correction was the one chosen for LoRA, so that the cost could be compared; it is probably too " +
      "large when every number is corrected, and that was not checked. The time and the memory are still what such a step costs.");
  }

  waysSection();
  fitSection();
  speedSection();
  openSection();
})();
