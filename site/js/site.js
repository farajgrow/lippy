/* Lippy website: the hero pill's little loop, plus a few niceties. No dependencies. */
(function () {
  "use strict";
  var root = document.documentElement;
  var reduce = root.classList.contains("rm");

  // Header hairline once the page scrolls.
  var top = document.getElementById("top");
  function onScroll() { top.classList.toggle("scrolled", window.scrollY > 8); }
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  // Phones / non-Macs: "Send to my Mac" shares the link (AirDrop, Messages, Mail...), else copies it.
  var shareUrl = "https://lippy.dev/";
  Array.prototype.forEach.call(document.querySelectorAll(".send-mac"), function (b) {
    var label = b.lastChild;
    function said(t) {
      var old = label.nodeValue; label.nodeValue = t;
      setTimeout(function () { label.nodeValue = old; }, 2600);
    }
    b.addEventListener("click", function () {
      var data = { title: "Lippy", text: "Lippy: dictate on your Mac without making a sound. Open on your Mac to download:", url: shareUrl };
      if (navigator.share) {
        navigator.share(data).catch(function () {});
      } else if (navigator.clipboard) {
        navigator.clipboard.writeText(shareUrl).then(function () { said("Link copied: open it on your Mac"); },
                                                     function () { said(shareUrl); });
      } else {
        said(shareUrl);
      }
    });
  });

  // Demo video: no autoplay when the system asks for less motion; controls instead.
  var video = document.querySelector(".film video");
  if (video) {
        video.addEventListener("loadeddata", function () { video.closest(".film").classList.add("has-video"); });
  }

  // ---------------------------------------------------------------- the hero pill
  var pill = document.getElementById("hero-pill");
  if (!pill) return;
  var dock = pill.parentElement;
  var docLine = document.getElementById("doc-line");
  var pvText = document.getElementById("pv-text");
  var optA = document.getElementById("opt-a");
  var optB = document.getElementById("opt-b");

  var SCRIPT = [
    { kind: "preview", text: "Run the tests and tell me what fails." },
    { kind: "confirm", a: "Can we push standup to ten?", b: "Can we push stand up to two?" },
    { kind: "preview", text: "Running five minutes late, start without me." }
  ];

  // Height a wide layer needs at the dock's width (measured off-screen, so the spring has a target).
  var measurer = document.createElement("div");
  measurer.className = "pill";
  measurer.setAttribute("aria-hidden", "true");
  measurer.style.cssText = "position:absolute;visibility:hidden;left:-9999px;top:0;height:auto;transition:none";
  document.body.appendChild(measurer);
  function needH(layer, w) {
    var c = layer.cloneNode(true);
    c.style.cssText = "position:static;opacity:1;transform:none;height:auto;width:" + w + "px";
    c.querySelector(".pill-hint").style.marginTop = "12px";
    measurer.innerHTML = "";
    measurer.appendChild(c);
    return Math.ceil(c.offsetHeight);
  }

  function size(state) {
    var full = dock.clientWidth;
    if (state === "preview") return [full, needH(pill.querySelector(".l-preview"), full), 22];
    if (state === "confirm") return [full, needH(pill.querySelector(".l-confirm"), full), 22];
    if (state === "done") return [128, 44, 22];
    return [104, 44, 22];
  }

  function show(state) {
    var s = size(state);
    pill.style.setProperty("--w", s[0] + "px");
    pill.style.setProperty("--h", s[1] + "px");
    pill.style.setProperty("--r", Math.min(s[2], s[1] / 2) + "px");
    pill.dataset.state = state;
  }

  var timers = [], running = false, step = 0;
  function later(ms, fn) { timers.push(setTimeout(fn, ms)); }
  function clear() { timers.forEach(clearTimeout); timers = []; }

  function paste(text) {
    var span = document.createElement("span");
    span.className = "typed fresh";
    span.textContent = text;
    var p = document.createElement("p");
    p.className = "done";
    p.appendChild(span);
    docLine.parentNode.insertBefore(p, docLine);
    setTimeout(function () { span.classList.add("settled"); }, 60);
    // the note keeps its size: the oldest dictated line makes room
    var doc = docLine.parentNode, old;
    while (doc.scrollHeight > doc.clientHeight + 1 && (old = doc.querySelector("p.done")) && old !== p) old.remove();
  }

  function run() {
    if (!running) return;
    var item = SCRIPT[step % SCRIPT.length];
    step++;
    if (item.kind === "preview") pvText.textContent = item.text;
    else { optA.textContent = item.a; optB.textContent = item.b; optA.classList.add("on"); optB.classList.remove("on"); }
    show("listening");
    later(2600, function () { show("thinking"); });
    later(3500, function () { show(item.kind); });
    var decide = item.kind === "confirm" ? 6300 : 6100;
    if (item.kind === "confirm") {
      later(5100, function () { optA.classList.remove("on"); optB.classList.add("on"); });
      later(5600, function () { optB.classList.remove("on"); optA.classList.add("on"); });
    }
    later(decide, function () { show("done"); paste(item.kind === "confirm" ? item.a : item.text); });
    later(decide + 1500, run);
  }

  var held = false;
  function start() { if (running || reduce || held) return; running = true; root.classList.remove("paused"); run(); }
  function stop() { running = false; clear(); root.classList.add("paused"); }

  if (reduce) {
    pvText.textContent = SCRIPT[0].text;
    show("preview");
  } else {
    show("listening");
    var visible = true;
    if ("IntersectionObserver" in window) {
      new IntersectionObserver(function (entries) {
        visible = entries[0].isIntersecting;
        if (visible && !document.hidden) start(); else stop();
      }).observe(pill);
    } else start();
    document.addEventListener("visibilitychange", function () {
      if (document.hidden) stop(); else if (visible) start();
    });
  }
  window.addEventListener("resize", function () { show(pill.dataset.state); });

  // for screenshots and debugging: __lippyDemo.hold("confirm")
  window.__lippyDemo = { hold: function (state) { held = true; stop(); show(state); }, start: function () { held = false; start(); }, stop: stop };
})();
