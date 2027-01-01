/* The slider of capacity.html. The build script puts the whole plan into the page (one line for
   every number of requests); this only shows another line of it. No arithmetic, no request.
   Without it the page keeps the line it was built with, and the slider stays hidden. */
(function () {
  "use strict";
  var input = document.getElementById("demand"), out = document.getElementById("demand-out");
  if (!input || !out) return;
  var cards = [].map.call(document.querySelectorAll("[data-plan]"), function (el) {
    return { plan: JSON.parse(el.getAttribute("data-plan")), units: el.querySelector(".units"), count: el.querySelector(".count-n"),
             used: el.querySelector(".count-used"), room: el.querySelector(".count-room") };
  });
  function show() {
    var n = Number(input.value);
    out.textContent = n;
    cards.forEach(function (c) {
      var line = c.plan[n - 1], need = line[0], all = line[1];
      while (c.units.firstChild) c.units.removeChild(c.units.firstChild);
      for (var i = 0; i < all; i++) {
        var box = document.createElement("i");
        box.className = i < need ? "box" : "box light";
        c.units.appendChild(box);
      }
      c.count.textContent = need + " + " + (all - need) + " spare = " + all + " cards";
      c.used.textContent = line[2];
      c.room.textContent = line[3];
    });
  }
  input.hidden = false;
  input.addEventListener("input", show);
  show();
})();
