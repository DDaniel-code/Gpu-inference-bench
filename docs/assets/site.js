/* The page reads every number from window.SITE_DATA (docs/data/site-data.js), which
   scripts/build_site.py generates from results/summary/. Nothing is typed in here by hand. */
(function () {
  "use strict";
  var D = window.SITE_DATA;
  var doc = document;
  var params = new URLSearchParams(location.search);
  var root = doc.documentElement;

  // ?theme=light|dark overrides the system setting, ?embed=1 drops header and footer,
  // ?show=race|share|memory|picker|map|words keeps one part (for an iframe on another site).
  var theme = params.get("theme");
  if (theme === "light" || theme === "dark") root.dataset.theme = theme;
  if (params.get("embed") === "1") root.classList.add("embed");
  var only = params.get("show");
  if (only && doc.getElementById(only)) {
    doc.querySelectorAll("main > section").forEach(function (s) { s.hidden = s.id !== only; });
  }
  var reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function $(id) { return doc.getElementById(id); }
  function el(tag, cls, text) {
    var n = doc.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  }
  function add(parent) {
    for (var i = 1; i < arguments.length; i++) {
      var c = arguments[i];
      if (c != null) parent.appendChild(typeof c === "string" ? doc.createTextNode(c) : c);
    }
    return parent;
  }
  function whole(x) { return Math.round(x).toLocaleString("en-US"); }
  function secs(x) { return (x < 1 ? x.toFixed(2) : x < 10 ? x.toFixed(1) : x.toFixed(0)) + " s"; }
  function times(x) { return x >= 20 ? x.toFixed(0) : x.toFixed(1); }

  var cellIndex = {};
  D.cells.forEach(function (c) { cellIndex[c.gpu + "|" + c.prompt + "|" + c.concurrency] = c; });
  function cell(gpu, c) { return cellIndex[gpu + "|" + D.race.prompt + "|" + c]; }
  function where(g) { return g.site === "AWS" ? "AWS, rented" : "research cluster"; }
  function dates(g) { return g.measured_from === g.measured_to ? g.measured_from : g.measured_from + " to " + g.measured_to; }

  var MODES = D.race.concurrency;            // [1, 64]
  var ALONE = MODES[0], SHARED = MODES[MODES.length - 1];
  // Lanes from slowest to fastest with one user; the order is the same with 64.
  var lanes = D.gpus.slice().sort(function (a, b) { return cell(a.id, ALONE).tok_s - cell(b.id, ALONE).tok_s; });
  var modelName = D.model.repo.split("/")[1];
  var answerTokens = cell(lanes[0].id, ALONE).output_tokens;

  /* ---------- tooltip (extra detail; nothing essential lives only here) ---------- */
  var tip = $("tip");
  function showTip(lines, x, y) {
    tip.textContent = "";
    lines.forEach(function (l, i) { tip.appendChild(el(i === 0 ? "b" : "div", null, l)); });
    tip.hidden = false;
    var r = tip.getBoundingClientRect();
    var left = Math.min(Math.max(8, x + 14), window.innerWidth - r.width - 8);
    var top = y + 18;
    if (top + r.height > window.innerHeight - 8) top = Math.max(8, y - r.height - 12);
    tip.style.left = left + "px";
    tip.style.top = top + "px";
  }
  function hideTip() { tip.hidden = true; }
  function attachTip(node, lines) {
    node.addEventListener("pointermove", function (e) { if (e.pointerType !== "touch") showTip(lines(), e.clientX, e.clientY); });
    node.addEventListener("pointerleave", hideTip);
    node.addEventListener("focus", function () {
      var r = node.getBoundingClientRect();
      showTip(lines(), r.left + 90, r.bottom - 14);
    });
    node.addEventListener("blur", hideTip);
  }
  window.addEventListener("scroll", hideTip, { passive: true });

  /* ---------- 1 · the token race ---------- */
  var DURATION = 10;                         // seconds of real time
  var race = { mode: ALONE, t: 0, running: false, raf: 0, started: 0, rows: [] };
  var sampleText = D.sample.text.replace(/\s+/g, " ");
  var charsPerToken = sampleText.length / D.sample.tokens;

  function buildRace() {
    var box = $("race-lanes");
    lanes.forEach(function (g) {
      var row = el("div", "lane");
      row.tabIndex = 0;
      row.setAttribute("role", "group");
      var name = add(el("div", "lane-name"), el("b", null, g.short), el("span", null, g.vram_gb + " GB · " + (g.site === "AWS" ? "AWS" : "cluster")));
      var track = el("div", "track"), bar = el("div", "bar");
      track.appendChild(bar);
      var rateBox = el("div", "lane-rate"), rateNum = el("b");
      add(rateBox, rateNum, " tokens/s");
      var cost = el("div", "lane-cost");
      var ticker = el("div", "ticker");
      ticker.setAttribute("aria-hidden", "true");
      var count = el("div", "lane-count"), meter = el("div", "lane-meter");
      add(row, name, track, rateBox, cost, ticker, count, meter);
      box.appendChild(row);
      var r = { g: g, row: row, bar: bar, rateNum: rateNum, cost: cost, ticker: ticker, count: count, meter: meter, width: 60 };
      race.rows.push(r);
      attachTip(row, function () {
        var c = cell(g.id, race.mode);
        var lines = [g.short + " " + g.vram_gb + " GB, " + (race.mode === 1 ? "1 user" : race.mode + " users at once"),
          c.tok_s.toLocaleString("en-US") + " tokens/s: mean of " + c.repeats + " runs (lowest " + c.tok_s_min.toLocaleString("en-US") +
            ", highest " + c.tok_s_max.toLocaleString("en-US") + ")",
          "One user sees " + c.per_request_tok_s_text + " tokens/s",
          "First word after " + secs(c.ttft_p50_s) + " (median)",
          "Measured " + dates(g) + " · " + g.source];
        return lines;
      });
    });
    doc.querySelectorAll("#race .seg button").forEach(function (b) {
      b.addEventListener("click", function () { setMode(Number(b.dataset.mode)); startRace(); });
    });
    $("race-run").addEventListener("click", startRace);
    window.addEventListener("resize", measureTickers);
    measureTickers();
    setMode(ALONE);
    buildRaceTable();
    var first = cell(lanes[0].id, ALONE);
    $("race-caption").textContent = "Measured: " + modelName + " served with vLLM, prompts of about " + whole(first.prompt_tokens) +
      " tokens, answers of " + answerTokens + " tokens, mean of " + first.repeats + " runs per bar. The typed text is a stored answer from the L4 run (" +
      D.sample.tokens + " tokens, " + D.sample.words + " words); in all stored answers a token is " + D.words_per_token +
      " words on average. Prices: AWS on-demand, " + D.pricing.region + ", looked up " + D.pricing.checked +
      "; the cluster cards are not rented by the hour, so they have no price. Source: " + D.sources.cells + ".";

    // Start when the race scrolls into view; with reduced motion show the result at once.
    if (reducedMotion || !("IntersectionObserver" in window)) { race.t = DURATION; drawRace(); updateRunButton(); return; }
    var io = new IntersectionObserver(function (entries) {
      if (entries.some(function (e) { return e.isIntersecting; })) { io.disconnect(); startRace(); }
    }, { threshold: 0.35 });
    io.observe(box);
  }

  function measureTickers() {
    var probe = el("span", null, "0000000000");
    race.rows[0].ticker.appendChild(probe);
    var ch = probe.getBoundingClientRect().width / 10 || 7.2;
    probe.remove();
    race.rows.forEach(function (r) { r.width = Math.max(10, Math.floor(r.ticker.clientWidth / ch)); });
    if (!race.running) drawRace();
  }

  function setMode(mode) {
    race.mode = mode;
    doc.querySelectorAll("#race .seg button").forEach(function (b) {
      b.setAttribute("aria-pressed", String(Number(b.dataset.mode) === mode));
    });
    var slow = cell(lanes[0].id, mode), fast = cell(lanes[lanes.length - 1].id, mode);
    var f = $("race-finding");
    if (mode === ALONE) {
      f.textContent = "With one user, the fastest card (" + lanes[lanes.length - 1].short + ") writes " + times(fast.tok_s / slow.tok_s) +
        " times as fast as the slowest (" + lanes[0].short + "): " + fast.tok_s_text + " against " + slow.tok_s_text + " tokens per second.";
    } else {
      var ratios = lanes.map(function (g) { return cell(g.id, SHARED).tok_s / cell(g.id, ALONE).tok_s; });
      f.textContent = "With " + mode + " users at once, every card writes " + times(Math.min.apply(null, ratios)) + " to " +
        times(Math.max.apply(null, ratios)) + " times as much text as with one user. The order of the cards stays the same.";
    }
    race.rows.forEach(function (r) {
      var c = cell(r.g.id, mode);
      r.rateNum.textContent = c.tok_s_text;
      r.cost.textContent = "";
      if (c.usd_per_m_tokens != null) add(r.cost, el("b", null, c.usd_per_m_tokens_text), " per million tokens");
      else r.cost.textContent = "no price (" + where(r.g) + ")";
      r.row.setAttribute("aria-label", r.g.short + " " + r.g.vram_gb + " GB: " + c.tok_s_text + " tokens per second" +
        (c.usd_per_m_tokens != null ? ", " + c.usd_per_m_tokens_text + " per million tokens" : ", no price"));
    });
    race.t = race.t >= DURATION ? DURATION : 0;
    drawRace();
  }

  function drawRace() {
    var t = race.t, mode = race.mode;
    var best = cell(lanes[lanes.length - 1].id, mode).tok_s * DURATION;
    race.rows.forEach(function (r) {
      var c = cell(r.g.id, mode);
      var written = c.tok_s * t;
      r.bar.style.width = (100 * written / best).toFixed(3) + "%";
      r.count.textContent = whole(Math.floor(written)) + " tokens in " + t.toFixed(1) + " s";
      r.meter.textContent = r.g.usd_per_hour != null ? "rent so far " + (r.g.usd_per_hour / 36 * t).toFixed(2) + "¢" : "";
      // What one user sees: the stored answer, one token-sized step at a time, at that user's speed.
      var seen = Math.floor(c.per_request_tok_s * t) % D.sample.tokens;
      if (t >= DURATION && seen === 0) seen = D.sample.tokens;
      var text = sampleText.slice(0, Math.round(seen * charsPerToken));
      r.ticker.textContent = text.length > r.width ? text.slice(text.length - r.width) : text;
    });
    $("race-clock").textContent = t.toFixed(1) + " of " + DURATION + " seconds";
  }

  function updateRunButton() { $("race-run").textContent = race.running ? "Running…" : "Run again"; }

  function startRace() {
    cancelAnimationFrame(race.raf);
    if (reducedMotion) { race.t = DURATION; race.running = false; drawRace(); updateRunButton(); return; }
    race.running = true;
    race.started = performance.now();
    updateRunButton();
    var frame = function (now) {
      race.t = Math.min(DURATION, (now - race.started) / 1000);
      drawRace();
      if (race.t < DURATION) race.raf = requestAnimationFrame(frame);
      else { race.running = false; updateRunButton(); }
    };
    race.raf = requestAnimationFrame(frame);
  }

  function buildRaceTable() {
    var table = $("race-table");
    add(table, el("caption", null, "Output tokens per second of " + modelName + " on vLLM, short prompts. Mean of three runs."));
    var head = el("tr");
    ["Card", "Memory", "Where", "Tokens/s, 1 user", "Tokens/s, " + SHARED + " users", "One user sees, of " + SHARED,
      "First word, 1 user", "First word, " + SHARED + " users", "Per million tokens, 1 user", "Per million tokens, " + SHARED + " users", "Measured"
    ].forEach(function (h) { var th = el("th", null, h); th.scope = "col"; head.appendChild(th); });
    add(table, add(el("thead"), head));
    var body = el("tbody");
    lanes.forEach(function (g) {
      var a = cell(g.id, ALONE), s = cell(g.id, SHARED), tr = el("tr");
      var th = el("th", null, g.short); th.scope = "row";
      add(tr, th);
      [g.vram_gb + " GB", where(g), a.tok_s_text, s.tok_s_text, s.per_request_tok_s_text + " tokens/s", secs(a.ttft_p50_s), secs(s.ttft_p50_s),
        a.usd_per_m_tokens != null ? a.usd_per_m_tokens_text : "no price", s.usd_per_m_tokens != null ? s.usd_per_m_tokens_text : "no price", dates(g)
      ].forEach(function (v) { tr.appendChild(el("td", null, v)); });
      body.appendChild(tr);
    });
    table.appendChild(body);
  }

  /* ---------- 2 · sharing a card ---------- */
  var share = { gpu: null, rows: {} };

  function buildShare() {
    var seg = $("share-cards");
    D.gpus.forEach(function (g) {
      var b = el("button", null, g.short);
      b.type = "button";
      b.dataset.gpu = g.id;
      b.addEventListener("click", function () { setShare(g.id); });
      seg.appendChild(b);
    });
    var box = $("share-rows");
    MODES.forEach(function (m) {
      var row = el("div", "share-row");
      var label = el("div", "share-label", m === 1 ? "1 user" : m + " users");
      var dots = el("div", "dots");
      dots.setAttribute("aria-hidden", "true");
      for (var i = 0; i < SHARED; i++) dots.appendChild(el("i", i < m ? "on" : null));
      var track = el("div", "track"), bar = el("div", "bar");
      track.appendChild(bar);
      var rateBox = el("div", "lane-rate"), rateNum = el("b");
      add(rateBox, rateNum, " tokens/s");
      var cost = el("div", "lane-cost");
      add(row, label, dots, track, rateBox, cost);
      box.appendChild(row);
      share.rows[m] = { bar: bar, rateNum: rateNum, cost: cost };
    });
    $("share-caption").textContent = "Measured: " + modelName + " on vLLM, short prompts, " + answerTokens + "-token answers; each row is the mean of three runs. " +
      SHARED + " users was the largest number tried, and no card had reached its limit there. \"One user sees\" is the median speed of a single answer; " +
      "\"first word\" is the median time until the first token arrives. Source: " + D.sources.cells + ".";
    // Start with the cheapest rented card.
    var priced = D.gpus.filter(function (g) { return g.usd_per_hour != null; });
    priced.sort(function (a, b) { return a.usd_per_hour - b.usd_per_hour; });
    setShare((priced[0] || D.gpus[0]).id);
  }

  function tile(label, value, unit, note) {
    var t = el("div", "tile");
    var v = el("p", "tile-value", value);
    if (unit) add(v, " ", el("small", null, unit));
    add(t, el("p", "tile-label", label), v, note ? el("p", "tile-note", note) : null);
    return t;
  }

  function setShare(id) {
    share.gpu = id;
    var g = D.gpus.filter(function (x) { return x.id === id; })[0];
    var a = cell(id, ALONE), s = cell(id, SHARED);
    doc.querySelectorAll("#share-cards button").forEach(function (b) { b.setAttribute("aria-pressed", String(b.dataset.gpu === id)); });
    MODES.forEach(function (m) {
      var c = cell(id, m), r = share.rows[m];
      r.bar.style.width = (100 * c.tok_s / s.tok_s).toFixed(2) + "%";
      r.rateNum.textContent = c.tok_s_text;
      r.cost.textContent = "";
      if (c.usd_per_m_tokens != null) add(r.cost, el("b", null, c.usd_per_m_tokens_text), " per million tokens");
      else r.cost.textContent = "no price";
    });
    var ratio = s.tok_s / a.tok_s;
    var text = "The same " + g.short + " writes " + times(ratio) + " times as much text when " + SHARED + " people use it at once.";
    if (g.usd_per_hour != null) {
      text += " The rent stays $" + g.usd_per_hour.toFixed(2) + " per hour, so a million tokens cost " + s.usd_per_m_tokens_text +
        " instead of " + a.usd_per_m_tokens_text + ".";
    } else {
      text += " This card belongs to a research cluster and has no hourly price, so no cost is shown.";
    }
    $("share-finding").textContent = text;
    var tiles = $("share-tiles");
    tiles.textContent = "";
    add(tiles,
      tile("Speed one user sees", a.per_request_tok_s_text + " → " + s.per_request_tok_s_text, "tokens/s",
        "Each of the " + SHARED + " gets " + Math.round(100 * s.per_request_tok_s / a.per_request_tok_s) + " % of the speed of a user who is alone."),
      tile("Wait for the first word", secs(a.ttft_p50_s) + " → " + secs(s.ttft_p50_s), null, "The price of sharing: everybody waits a little longer."),
      g.usd_per_hour != null
        ? tile("Rent", "$" + g.usd_per_hour.toFixed(2), "per hour", "The same with 1 user or " + SHARED + " (AWS " + g.instance_type + ", " + D.pricing.region + ").")
        : tile("Rent", "no price", null, "A card of a shared research cluster, not rented by the hour."));
  }

  /* ---------- 3 · the big picture ---------- */
  var STATUS = { measured: "Measured", next: "Next", planned: "Planned" };

  function buildMap() {
    var list = $("map-stages");
    var stages = D.roadmap.stages;
    stages.forEach(function (st, i) {
      var li = el("li", "stage");
      li.dataset.status = st.status;
      var chip = el("span", "chip", STATUS[st.status]);
      chip.dataset.status = st.status;
      add(li, el("span", "stage-num", "Step " + (i + 1)), el("h3", null, st.title), chip, el("p", null, st.plain),
        el("p", "scope-label", st.status === "measured" ? "What was measured" : "What will be measured"), el("p", "scope", st.scope));
      if (st.counts) {
        var facts = el("ul", "stage-facts");
        add(facts, el("li", null, st.counts.gpus + " GPUs, " + st.counts.models + " models, " + st.counts.engines + " serving programs"),
          el("li", null, st.counts.cells + " combinations tried, " + st.counts.cells_ok + " completed"));
        var links = el("p", "stage-links"), a1 = el("a", null, "See the race"), a2 = el("a", null, "full report");
        a1.href = "#race";
        a2.href = "https://github.com/DDaniel-code/Gpu-inference-bench#findings";
        add(links, a1, " · ", a2);
        add(li, facts, links);
      } else if (st.facts) {
        var list2 = el("ul", "stage-facts");
        st.facts.forEach(function (f) { list2.appendChild(el("li", null, f)); });
        var more = el("p", "stage-links");
        st.links.forEach(function (l, k) {
          var a = el("a", null, l.text);
          a.href = l.href;
          add(more, k ? " · " : null, a);
        });
        add(li, list2, more);
      }
      list.appendChild(li);
    });
    var done = stages.filter(function (s) { return s.status === "measured"; }).map(function (s) { return s.title.toLowerCase(); });
    var next = stages.filter(function (s) { return s.status === "next"; }).map(function (s) { return s.title.toLowerCase(); });
    $("map-finding").textContent = "Measured so far: " + done.join(", ") + " (" + done.length + " of " + stages.length + " steps)." +
      (next.length ? " Next: " + next.join(", ") + "." : "");
    var also = $("map-also"), ul = el("ul");
    // Directions that are not one of the four steps: what has records first, then what is only planned.
    (D.roadmap.also_measured || []).forEach(function (m) {
      var box = el("div", "also-item"), facts = el("ul"), more = el("p", "stage-links");
      m.facts.forEach(function (f) { facts.appendChild(el("li", null, f)); });
      m.links.forEach(function (l, k) {
        var a = el("a", null, l.text);
        a.href = l.href;
        add(more, k ? " · " : null, a);
      });
      add(box, el("b", null, "Also measured: " + m.title.toLowerCase()), el("p", "scope", m.scope), facts, more);
      also.appendChild(box);
    });
    D.roadmap.also_planned.forEach(function (x) { ul.appendChild(el("li", null, x)); });
    add(also, el("b", null, "Also planned"), ul);
    $("map-caption").textContent = "A step is marked \"measured\" only when its results are in the repository. Source: " +
      D.sources.roadmap + " and " + D.sources.cells + ".";
  }

  /* ---------- shared pieces for the parts below ---------- */
  var PROMPTS = [];
  D.cells.forEach(function (c) { if (PROMPTS.indexOf(c.prompt) < 0) PROMPTS.push(c.prompt); });
  var USERS = [];
  D.cells.forEach(function (c) { if (USERS.indexOf(c.concurrency) < 0) USERS.push(c.concurrency); });
  USERS.sort(function (a, b) { return a - b; });
  var PROMPT_WORD = { short: "Short", medium: "Medium", long: "Long" };
  var PROMPT_TEXT = { short: "short", medium: "medium-length", long: "long" };
  function cellAt(gpu, prompt, users) { return cellIndex[gpu + "|" + prompt + "|" + users] || null; }
  function gpuById(id) { return D.gpus.filter(function (g) { return g.id === id; })[0]; }
  function roundTokens(x) { var p = Math.pow(10, Math.floor(Math.log10(x)) - 1); return whole(Math.round(x / p) * p); }
  function gb(x) { return (x >= 100 ? x.toFixed(0) : x.toFixed(1)) + " GB"; }
  function listNames(names) {
    if (names.length < 2) return names.join("");
    return names.slice(0, -1).join(", ") + " and " + names[names.length - 1];
  }
  function promptLabel(p) {
    var c = cellAt(lanes[0].id, p, USERS[0]);
    return (PROMPT_WORD[p] || p) + " · about " + roundTokens(c.prompt_tokens) + " tokens";
  }
  function segmented(box, options, current, onChange) {
    options.forEach(function (o) {
      var b = el("button", null, o.label);
      b.type = "button";
      b.setAttribute("aria-pressed", String(o.value === current));
      b.addEventListener("click", function () {
        box.querySelectorAll("button").forEach(function (x) { x.setAttribute("aria-pressed", String(x === b)); });
        onChange(o.value);
      });
      box.appendChild(b);
    });
  }
  function headRow(labels) {
    var tr = el("tr");
    labels.forEach(function (h) { var th = el("th", null, h); th.scope = "col"; tr.appendChild(th); });
    return add(el("thead"), tr);
  }

  /* ---------- 3 · memory ---------- */
  var mem = { prompt: "long", users: 32, rows: [] };

  function buildMemory() {
    if (PROMPTS.indexOf(mem.prompt) < 0) mem.prompt = PROMPTS[PROMPTS.length - 1];
    if (USERS.indexOf(mem.users) < 0) mem.users = USERS[USERS.length - 1];
    var weights = D.model.weights_gb;
    var widest = Math.max.apply(null, D.gpus.map(function (g) { return g.memory_gb; }));

    // Where the memory goes: one stacked bar per card, all on the same scale.
    var legend = $("mem-legend");
    [["w", "The model itself (" + gb(weights) + ", the same on every card)"], ["c", "Working memory for requests"],
      ["r", "Software and a safety margin"]].forEach(function (x) {
      add(legend, add(el("span", "key"), el("i", "sw sw-" + x[0]), x[1]));
    });
    var bars = $("mem-bars");
    lanes.forEach(function (g) {
      var rest = g.memory_gb - weights - g.cache_gb;
      var row = el("div", "mem-row");
      row.tabIndex = 0;
      row.setAttribute("role", "group");
      row.setAttribute("aria-label", g.short + ": " + gb(g.memory_gb) + " in total, " + gb(weights) + " model, " + gb(g.cache_gb) +
        " working memory, " + gb(rest) + " software and safety margin");
      var stack = el("div", "stack");
      [["w", weights], ["c", g.cache_gb], ["r", rest]].forEach(function (x) {
        var s = el("i", "sw-" + x[0]);
        s.style.width = (100 * x[1] / widest).toFixed(2) + "%";
        stack.appendChild(s);
      });
      var val = el("div", "mem-val");
      add(val, el("b", null, gb(g.cache_gb)), " working memory");
      add(row, add(el("div", "lane-name"), el("b", null, g.short), el("span", null, gb(g.memory_gb) + " in total")), stack, val);
      bars.appendChild(row);
      attachTip(row, function () {
        return [g.short + ": " + gb(g.memory_gb) + " in total",
          "The model: " + gb(weights),
          "Working memory: " + gb(g.cache_gb) + ", room for " + whole(g.cache_tokens) + " tokens",
          "Software and safety margin: " + gb(rest),
          "Measured " + dates(g) + " · " + g.source];
      });
    });

    // Try it: how full is the working memory for a chosen load?
    segmented($("mem-prompts"), PROMPTS.map(function (p) { return { value: p, label: promptLabel(p) }; }), mem.prompt,
      function (v) { mem.prompt = v; drawMemory(); });
    segmented($("mem-users"), USERS.map(function (u) { return { value: u, label: u === 1 ? "1 user" : u + " users" }; }), mem.users,
      function (v) { mem.users = v; drawMemory(); });
    var gauges = $("mem-gauges");
    lanes.forEach(function (g) {
      var row = el("div", "gauge-row");
      var track = el("div", "track"), bar = el("div", "bar");
      track.appendChild(bar);
      var state = el("div", "gauge-state"), wait = el("div", "gauge-wait");
      add(row, add(el("div", "lane-name"), el("b", null, g.short), el("span", null, "room for " + whole(g.cache_tokens) + " tokens")), track, state, wait);
      gauges.appendChild(row);
      mem.rows.push({ g: g, row: row, bar: bar, state: state, wait: wait });
    });
    $("mem-caption").textContent = "Measured: the working memory is the size of the key/value cache that vLLM reports when it starts with " + modelName +
      " (in tokens and in bytes); total memory is what the driver reports; waits are the median and the 95th percentile of the time to the first token, over " +
      "three runs. Calculated, not measured: the size of the model (" + D.model.params_b + " billion numbers of two bytes each) and how much a load needs " +
      "(tokens per request times users, with " + answerTokens + " tokens for the answer). Memory is in GB of 10^9 bytes, so the totals differ a little from the round " +
      "numbers in the cards' names. Sources: " + D.sources.stages + ", " + D.sources.env + ", " + D.sources.cells + ".";
    drawMemory();
  }

  function drawMemory() {
    var full = [], fits = [], measured = false;
    mem.rows.forEach(function (r) {
      var c = cellAt(r.g.id, mem.prompt, mem.users);
      r.state.textContent = "";
      r.wait.textContent = "";
      if (!c || c.status !== "ok") {
        r.bar.style.width = "0";
        r.row.dataset.state = "none";
        r.state.textContent = "not measured";
        return;
      }
      measured = true;
      var perRequest = c.prompt_tokens + c.output_tokens;
      var need = perRequest * mem.users;
      var share = need / r.g.cache_tokens;
      r.bar.style.width = Math.min(100, 100 * share).toFixed(2) + "%";
      if (share > 1) {
        r.row.dataset.state = "full";
        add(r.state, el("b", null, "Full"), ": about " + Math.floor(r.g.cache_tokens / perRequest) + " of " + mem.users + " fit, the rest wait");
        full.push({ g: r.g, c: c });
      } else {
        r.row.dataset.state = "ok";
        r.state.textContent = (share < 0.01 ? "under 1" : Math.round(100 * share)) + " % full: all " + (mem.users === 1 ? "of it fits" : mem.users + " fit");
        fits.push({ g: r.g, c: c });
      }
      add(r.wait, "first word after ", el("b", null, secs(c.ttft_p50_s)), " (slowest 5 %: " + secs(c.ttft_p95_s) + ")");
    });
    var f = $("mem-finding");
    var load = (mem.users === 1 ? "one user" : mem.users + " users") + " sending " + PROMPT_TEXT[mem.prompt] + " texts";
    if (!measured) {
      f.textContent = "This combination was not measured, so nothing is shown for it.";
    } else if (!full.length) {
      f.textContent = "With " + load + ", every card has working memory to spare. Nobody waits for memory; the differences in the wait come from the speed of the cards.";
    } else {
      var worst = full[0], ref = fits[0];
      var text = "With " + load + ", the " + listNames(full.map(function (x) { return x.g.short; })) + (full.length > 1 ? " run" : " runs") +
        " out of working memory and requests wait in line: the first word typically takes " + secs(worst.c.ttft_p50_s) + " on the " + worst.g.short + ".";
      if (ref) text += " On the " + ref.g.short + ", where everything fits, it takes " + secs(ref.c.ttft_p50_s) + ".";
      f.textContent = text;
    }
  }

  /* ---------- 4 · choosing a card ---------- */
  var pick = { prompt: "medium", users: 16, limit: 5 };
  var LIMITS = [1, 2, 5, 10, 30, null];        // seconds; choices offered to the reader, not measurements

  function buildPicker() {
    if (PROMPTS.indexOf(pick.prompt) < 0) pick.prompt = PROMPTS[0];
    if (USERS.indexOf(pick.users) < 0) pick.users = USERS[0];
    segmented($("pick-prompts"), PROMPTS.map(function (p) { return { value: p, label: promptLabel(p) }; }), pick.prompt,
      function (v) { pick.prompt = v; drawPicker(); });
    segmented($("pick-users"), USERS.map(function (u) { return { value: u, label: u === 1 ? "1 user" : u + " users" }; }), pick.users,
      function (v) { pick.users = v; drawPicker(); });
    segmented($("pick-limits"), LIMITS.map(function (s) { return { value: s, label: s == null ? "any wait" : s + " s" }; }), pick.limit,
      function (v) { pick.limit = v; drawPicker(); });
    $("pick-caption").textContent = "Measured: " + modelName + " on vLLM, answers of " + answerTokens + " tokens, three runs per combination. " +
      "The wait is the time to the first token that 95 % of the requests stayed under. Cost is the hourly on-demand price (AWS " + D.pricing.region + ", " +
      D.pricing.checked + ") divided by the tokens written per hour at this load; the cluster cards have no price. Only combinations that were run appear; " +
      "nothing is interpolated. Source: " + D.sources.cells + ".";
    drawPicker();
  }

  function drawPicker() {
    var table = $("pick-table");
    table.textContent = "";
    var load = (pick.users === 1 ? "1 user" : pick.users + " users at once") + ", " + PROMPT_TEXT[pick.prompt] + " texts";
    add(table, el("caption", null, "Every card at this load: " + load + ". \"First word within\" is the wait that 19 of 20 requests stayed under."));
    table.appendChild(headRow(["Card", "First word within", pick.limit == null ? "Limit" : "Limit of " + pick.limit + " s",
      "Tokens per second", "Per million tokens"]));
    var body = el("tbody"), ok = [], measured = false;
    lanes.forEach(function (g) {
      var c = cellAt(g.id, pick.prompt, pick.users), tr = el("tr");
      var th = el("th", null, g.short + " · " + g.vram_gb + " GB"); th.scope = "row";
      tr.appendChild(th);
      if (!c || c.status !== "ok") {
        ["not measured", "–", "–", "–"].forEach(function (v) { tr.appendChild(el("td", null, v)); });
      } else {
        measured = true;
        var pass = pick.limit == null || c.ttft_p95_s <= pick.limit;
        if (pass) ok.push({ g: g, c: c, tr: tr });
        [secs(c.ttft_p95_s), pick.limit == null ? "none set" : pass ? "✓ in time" : "✕ too slow", c.tok_s_text,
          c.usd_per_m_tokens != null ? c.usd_per_m_tokens_text : "no price"].forEach(function (v) { tr.appendChild(el("td", null, v)); });
        if (!pass) tr.className = "fail";
      }
      body.appendChild(tr);
    });
    table.appendChild(body);

    var f = $("pick-finding");
    var rented = ok.filter(function (x) { return x.c.usd_per_m_tokens != null; });
    rented.sort(function (a, b) { return a.c.usd_per_m_tokens - b.c.usd_per_m_tokens; });
    var free = ok.filter(function (x) { return x.c.usd_per_m_tokens == null; });
    var want = pick.limit == null ? "" : " and keeps the wait for the first word under " + pick.limit + " s";
    if (!measured) {
      f.textContent = "This combination was not measured, so there is no recommendation for it.";
    } else if (rented.length) {
      var best = rented[0];
      best.tr.className = "best";
      best.tr.firstChild.appendChild(el("span", "chip-best", "cheapest that fits"));
      f.textContent = "For " + load + ": the cheapest rented card that handles this" + want + " is the " + best.g.short + ", at " +
        best.c.usd_per_m_tokens_text + " per million tokens." +
        (pick.limit != null && free.length ? " Of the cluster cards, which have no price, the " + listNames(free.map(function (x) { return x.g.short; })) +
          (free.length > 1 ? " also stay" : " also stays") + " within the limit." : "");
    } else if (free.length) {
      f.textContent = "For " + load + ": none of the rented cards stayed under " + pick.limit + " s. Of the cluster cards, which have no price, the " +
        listNames(free.map(function (x) { return x.g.short; })) + (free.length > 1 ? " did." : " did.");
    } else {
      f.textContent = "For " + load + ": no card stayed under " + pick.limit + " s in the measurements. A longer wait, fewer users per card or a second card would be needed.";
    }
  }

  /* ---------- words ---------- */
  function buildWords() {
    var slow = lanes[0], fast = lanes[lanes.length - 1];
    var a = cell(slow.id, ALONE), s = cell(slow.id, SHARED), fa = cell(fast.id, ALONE);
    var items = [
      ["Token", "The small piece of text a model reads and writes: a short word, or a part of a longer one.",
        "The answer typed in the race is " + D.sample.tokens + " tokens, which is " + D.sample.words + " words."],
      ["Tokens per second", "How fast the text comes out, for the card as a whole or for one user's answer.",
        "One user gets " + a.tok_s_text + " tokens per second from the " + slow.short + " and " + fa.tok_s_text + " from the " + fast.short + "."],
      ["Time to first token", "The wait between sending a question and seeing the first word of the answer.",
        slow.short + ", short text, one user: " + secs(a.ttft_p50_s) + ". With " + SHARED + " users: " + secs(s.ttft_p50_s) + "."],
      ["GPU memory", "The card's own storage. The whole model has to fit in it, plus working memory for every request in progress.",
        "With this model loaded, the " + slow.short + " has " + gb(slow.cache_gb) + " of working memory left and the " + fast.short + " has " + gb(fast.cache_gb) + "."],
      ["Batching", "Answering many requests at the same moment instead of one after another. It is the reason a shared card is cheap.",
        slow.short + ": " + a.tok_s_text + " tokens per second with one user, " + s.tok_s_text + " with " + SHARED + "."]
    ];
    var box = $("words-list");
    items.forEach(function (it) {
      var d = el("div", "word");
      add(d, el("dt", null, it[0]), el("dd", null, it[1]), add(el("dd", "word-fact"), el("span", null, "Measured here"), it[2]));
      box.appendChild(d);
    });
  }

  buildRace();
  buildShare();
  buildMemory();
  buildPicker();
  buildMap();
  buildWords();
})();
