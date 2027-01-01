(function () {
  var NS = "http://www.w3.org/2000/svg";
  function el(tag, attrs, text) {
    var node = document.createElementNS(NS, tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) { node.setAttribute(k, String(attrs[k])); });
    }
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function getQueryParams() {
    try { return new URLSearchParams(window.location.search); } catch (e) { return new URLSearchParams(); }
  }
  function setQueryParams(updates) {
    try {
      var url = new URL(window.location.href);
      Object.keys(updates).forEach(function (k) {
        if (updates[k] === null || updates[k] === undefined || updates[k] === "") {
          url.searchParams.delete(k);
        } else {
          url.searchParams.set(k, String(updates[k]));
        }
      });
      window.history.replaceState(null, "", url.pathname + (url.search ? url.search : "") + url.hash);
    } catch (e) {}
  }

  function showTooltip(wrap, tipEl, svgX, svgY, vbW, vbH, htmlContent) {
    if (!tipEl || !wrap) return;
    tipEl.innerHTML = htmlContent;
    tipEl.classList.remove("hidden");
    var pctX = Math.max(12, Math.min(88, (svgX / vbW) * 100));
    var pctY = Math.max(18, Math.min(92, (svgY / vbH) * 100));
    tipEl.style.left = pctX.toFixed(1) + "%";
    tipEl.style.top = pctY.toFixed(1) + "%";
  }
  function hideTooltip(tipEl) {
    if (tipEl) tipEl.classList.add("hidden");
  }

  var initialParams = getQueryParams();

  // The Python scorer supplies every state. Controls only select and display one.
  (function () {
    const source = document.getElementById("q-data");
    if (!source) return;
    const data = JSON.parse(source.textContent);
    const rows = Array.from(document.querySelectorAll(".q-row"));
    const choices = rows.map(() => 0);
    const percent = x => (100 * x).toFixed(1) + "%";
    function render() {
      const state = data.states[choices.join("")];
      document.querySelectorAll(".q-models output").forEach((node, i) => {
        node.textContent = percent(state.weights[i]);
      });
      document.querySelector(".q-meter span").style.width = percent(state.weights[0]);
      rows.forEach((row, i) => {
        const forecast = state.forecasts[i];
        row.querySelector("b").textContent = forecast ? percent(forecast.yes) : "Done";
        row.querySelector("output").textContent = forecast ? forecast.gain.toFixed(4) : "—";
        row.querySelector("i").style.width = forecast ? percent(forecast.gain / data.scale) : "0";
        row.querySelectorAll("button").forEach((button, j) => {
          button.setAttribute("aria-pressed", String(choices[i] === j + 1));
        });
      });
      const summary = state.next.length
        ? "Call back someone who said " + state.next.map(pair => "“" + pair + "”").join(" or ") + "."
        : "You’ve tried a third answer for each person.";
      document.querySelector(".q-next").textContent = summary;
    }
    rows.forEach((row, i) => {
      row.querySelectorAll("button").forEach((button, j) => {
        button.addEventListener("click", () => {
          choices[i] = choices[i] === j + 1 ? 0 : j + 1;
          render();
        });
      });
    });
    document.getElementById("q-reset").addEventListener("click", () => {
      choices.fill(0);
      render();
    });
    render();
  })();

  function showFitStage(id, series, index, pills) {
    var stage = series.stages[index];
    var start = series.withheld_start;
    var count = series.indices.length;
    var actual = series.target_values[start];
    var errors = stage.residual_bits == null ? stage.patch_bits : stage.residual_bits;
    var bits = stage.two_part_mdl_bits == null ? stage.total_bits : stage.two_part_mdl_bits;
    function whole(n) { return Math.round(n).toLocaleString("en-US"); }
    function field(name) { return document.getElementById(id + "-" + name); }
    pills.querySelectorAll("button").forEach(function (button, i) {
      button.hidden = i >= series.stages.length;
      button.setAttribute("aria-pressed", i === index ? "true" : "false");
    });
    field("holdout").textContent = stage.exact_withheld + " of " + (count - start);
    field("prediction").textContent = (actual - stage.residuals[start]).toFixed(2);
    field("actual").textContent = actual.toFixed(2);
    field("replay").textContent = stage.exact_total + "/" + count;
    field("replay-sub").textContent = stage.exact_visible + "/" + start;
    field("stage-name").textContent = stage.label;
    field("program-code").textContent = stage.program_source;
    field("mdl").textContent = whole(stage.program_bits) + " + " + whole(errors) + " = " + whole(bits) + " bits";
    field("literal").textContent = whole(stage.baseline_bits) + " bits";
    field("saved").textContent = whole(stage.baseline_bits - bits);
    field("rmse").textContent = stage.rmse.toFixed(4);
    field("nmse").textContent = stage.normalized_mse.toFixed(5);
    field("series-meta").textContent = series.target.id + "@v" + series.target.version;
    field("digest").title = series.target.digest;
    field("digest").textContent = series.target.digest.slice(0, 12);
    field("freeze").title = series.holdout.freeze_digest;
    field("freeze").textContent = series.holdout.freeze_digest.slice(0, 12);
  }

  // 3. Fit-to-Plant Showcase interactivity (hover tooltips + Play stages + URL deep links)
  var showcaseScript = document.getElementById("showcase-data");
  if (showcaseScript) {
    var showcase = JSON.parse(showcaseScript.textContent);
    var activeKey = "noisy_plant";
    var qMode = (initialParams.get("mode") || "").toLowerCase();
    if (qMode === "unresolved" || qMode === "unresolved_source") activeKey = "unresolved_source";
    else if (qMode === "plant" || qMode === "noisy_plant") activeKey = "noisy_plant";

    var activeStage = showcase.unresolved_source.stages.length - 1;
    var qStage = initialParams.get("stage");
    if (qStage !== null && /^\d+$/.test(qStage)) {
      var parsedStage = Number(qStage) - 1;
      if (parsedStage >= 0 && parsedStage < showcase[activeKey].stages.length) {
        activeStage = parsedStage;
      }
    }

    var btnNoisy = document.getElementById("btn-series-noisy");
    var btnUnres = document.getElementById("btn-series-unresolved");
    var pillsWrap = document.getElementById("stage-pills");
    var slider = document.getElementById("stage-slider");
    var counter = document.getElementById("stage-counter");
    var playBtn = document.getElementById("btn-play-stages");
    var seriesWrap = document.getElementById("showcase-series-wrap");
    var residWrap = document.getElementById("showcase-residuals-wrap");
    var seriesTip = document.getElementById("showcase-series-tip");
    var residTip = document.getElementById("showcase-residuals-tip");
    var playTimer = null;

    function stopPlay() {
      if (playTimer !== null) {
        clearInterval(playTimer);
        playTimer = null;
      }
      if (playBtn) {
        playBtn.setAttribute("aria-pressed", "false");
        playBtn.innerHTML = "&#9654; Play stages";
      }
    }

    function renderSeriesSvg(series, stage) {
      var indices = series.indices;
      var obs = series.target_values;
      var pred = stage.predicted_values;
      var res = stage.residuals;
      var wStart = series.withheld_start;
      var W = 760, H = 248, pL = 52, pR = 18, pT = 24, pB = 34;
      var pw = W - pL - pR, ph = H - pT - pB;
      var minX = indices[0], maxX = indices[indices.length - 1];
      var allY = obs.concat(pred);
      var minY = Math.min.apply(null, allY), maxY = Math.max.apply(null, allY);
      var span = Math.max(maxY - minY, 1.0);
      minY -= span * 0.08; maxY += span * 0.08;
      var sx = function (x) { return pL + (x - minX) / (maxX - minX) * pw; };
      var sy = function (y) { return pT + (1 - (y - minY) / (maxY - minY)) * ph; };
      var wx = sx(wStart - 0.5);

      var svg = el("svg", { id: "showcase-series-svg", viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Observed versus fitted series" });
      svg.appendChild(el("rect", { x: wx.toFixed(1), y: pT, width: Math.max(0, W - pR - wx).toFixed(1), height: ph, fill: "var(--withheld-bg)" }));
      svg.appendChild(el("line", { x1: wx.toFixed(1), y1: pT, x2: wx.toFixed(1), y2: pT + ph, stroke: "var(--info)", "stroke-width": 1.4, "stroke-dasharray": "5,4" }));
      svg.appendChild(el("text", { x: (wx + 6).toFixed(1), y: pT + 13, fill: "var(--info)", "font-size": "10.5", "font-weight": "600" }, "Hidden months " + (wStart + 1) + "\u2013" + (maxX + 1)));

      for (var i = 0; i <= 4; i++) {
        var val = minY + (maxY - minY) * (i / 4);
        var yy = sy(val);
        svg.appendChild(el("line", { x1: pL, y1: yy.toFixed(1), x2: W - pR, y2: yy.toFixed(1), stroke: "var(--line)", "stroke-width": 1 }));
        svg.appendChild(el("text", { x: pL - 8, y: (yy + 4).toFixed(1), "text-anchor": "end", fill: "var(--mut)", "font-size": "10.5" }, val.toFixed(1)));
      }
      [0, 24, 48, wStart, maxX].forEach(function (xv) {
        svg.appendChild(el("text", { x: sx(xv).toFixed(1), y: H - 12, "text-anchor": "middle", fill: "var(--mut)", "font-size": "10.5" }, String(xv + 1)));
      });

      var obsPts = indices.map(function (x, k) { return sx(x).toFixed(1) + "," + sy(obs[k]).toFixed(1); }).join(" ");
      var predPts = indices.map(function (x, k) { return sx(x).toFixed(1) + "," + sy(pred[k]).toFixed(1); }).join(" ");
      svg.appendChild(el("polyline", { fill: "none", stroke: "var(--mut)", "stroke-opacity": 0.45, "stroke-width": 1.2, points: obsPts }));
      svg.appendChild(el("polyline", { fill: "none", stroke: "var(--acc)", "stroke-width": 2.2, points: predPts }));

      for (var k = 0; k < indices.length; k++) {
        (function (idx) {
          var cx = sx(indices[idx]), cy = sy(obs[idx]);
          var c = el("circle", { cx: cx.toFixed(1), cy: cy.toFixed(1), r: 2.6, fill: "var(--fg)", "fill-opacity": 0.8 });
          svg.appendChild(c);
          var hit = el("circle", { cx: cx.toFixed(1), cy: cy.toFixed(1), r: 6.5, fill: "transparent", style: "cursor:pointer", "data-pt-idx": idx });
          var region = indices[idx] >= wStart ? "Hidden" : "Visible";
          var rVal = res[idx];
          hit.appendChild(el("title", null, "Month " + (indices[idx] + 1) + " (" + region + "): obs " + obs[idx].toFixed(2) + ", fit " + pred[idx].toFixed(2) + ", resid " + (rVal >= 0 ? "+" : "") + rVal.toFixed(2)));
          hit.addEventListener("mouseenter", function () {
            c.setAttribute("r", "4.8");
            c.setAttribute("fill", "var(--info)");
            showTooltip(
              seriesWrap, seriesTip, cx, cy, W, H,
              "<strong>Month " + (indices[idx] + 1) + "</strong> (" + region + ")<br>Observed: <strong>" + obs[idx].toFixed(2) +
              "</strong> &middot; Fitted: <strong>" + pred[idx].toFixed(2) + "</strong><br>Residual: <strong>" +
              (rVal >= 0 ? "+" : "") + rVal.toFixed(2) + "</strong>"
            );
          });
          hit.addEventListener("mouseleave", function () {
            c.setAttribute("r", "2.6");
            c.setAttribute("fill", "var(--fg)");
            hideTooltip(seriesTip);
          });
          svg.appendChild(hit);
        })(k);
      }
      svg.addEventListener("mouseleave", function () { hideTooltip(seriesTip); });
      var oldSvg = seriesWrap.querySelector("svg");
      if (oldSvg) seriesWrap.replaceChild(svg, oldSvg);
      else seriesWrap.insertBefore(svg, seriesTip);
    }

    function renderResidualsSvg(series, stage) {
      var indices = series.indices;
      var obs = series.target_values;
      var pred = stage.predicted_values;
      var res = stage.residuals;
      var wStart = series.withheld_start;
      var W = 760, H = 126, pL = 52, pR = 18, pT = 14, pB = 26;
      var pw = W - pL - pR, ph = H - pT - pB;
      var minX = indices[0], maxX = indices[indices.length - 1];
      var maxAbs = 0;
      for (var i = 0; i < res.length; i++) maxAbs = Math.max(maxAbs, Math.abs(res[i]));
      var lim = Math.max(maxAbs * 1.15, 0.5);
      var sx = function (x) { return pL + (x - minX) / (maxX - minX) * pw; };
      var sy = function (r) { return pT + (1 - (r + lim) / (2 * lim)) * ph; };
      var wx = sx(wStart - 0.5);
      var y0 = sy(0);

      var svg = el("svg", { id: "showcase-residuals-svg", viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Residuals strip plot" });
      svg.appendChild(el("rect", { x: wx.toFixed(1), y: pT, width: Math.max(0, W - pR - wx).toFixed(1), height: ph, fill: "var(--withheld-bg)" }));
      svg.appendChild(el("line", { x1: wx.toFixed(1), y1: pT, x2: wx.toFixed(1), y2: pT + ph, stroke: "var(--info)", "stroke-width": 1.2, "stroke-dasharray": "5,4" }));
      svg.appendChild(el("line", { x1: pL, y1: y0.toFixed(1), x2: W - pR, y2: y0.toFixed(1), stroke: "var(--line-strong)", "stroke-width": 1.2 }));

      [-lim, 0, lim].forEach(function (v) {
        svg.appendChild(el("text", { x: pL - 8, y: (sy(v) + 3.5).toFixed(1), "text-anchor": "end", fill: "var(--mut)", "font-size": "10" }, (v >= 0 ? "+" : "") + v.toFixed(2)));
      });
      for (var k = 0; k < indices.length; k++) {
        (function (idx) {
          var r = res[idx], xx = sx(indices[idx]), yy = sy(r), zero = Math.abs(r) < 1e-9;
          var col = zero ? "var(--acc)" : "var(--series-1)";
          if (!zero) {
            svg.appendChild(el("line", { x1: xx.toFixed(1), y1: y0.toFixed(1), x2: xx.toFixed(1), y2: yy.toFixed(1), stroke: col, "stroke-width": 1.6, "stroke-opacity": 0.75 }));
          }
          var dot = el("circle", { cx: xx.toFixed(1), cy: yy.toFixed(1), r: 2.5, fill: col });
          svg.appendChild(dot);
          var hit = el("circle", { cx: xx.toFixed(1), cy: yy.toFixed(1), r: 6.5, fill: "transparent", style: "cursor:pointer", "data-pt-idx": idx });
          var region = indices[idx] >= wStart ? "Hidden" : "Visible";
          hit.appendChild(el("title", null, "Month " + (indices[idx] + 1) + " (" + region + "): residual " + (r >= 0 ? "+" : "") + r.toFixed(2)));
          hit.addEventListener("mouseenter", function () {
            dot.setAttribute("r", "4.5");
            showTooltip(
              residWrap, residTip, xx, yy, W, H,
              "<strong>Month " + (indices[idx] + 1) + "</strong> (" + region + ") &middot; Residual: <strong>" +
              (r >= 0 ? "+" : "") + r.toFixed(2) + "</strong> (obs " + obs[idx].toFixed(2) + ", fit " + pred[idx].toFixed(2) + ")"
            );
          });
          hit.addEventListener("mouseleave", function () {
            dot.setAttribute("r", "2.5");
            hideTooltip(residTip);
          });
          svg.appendChild(hit);
        })(k);
      }
      [0, 24, 48, wStart, maxX].forEach(function (xv) {
        svg.appendChild(el("text", { x: sx(xv).toFixed(1), y: H - 8, "text-anchor": "middle", fill: "var(--mut)", "font-size": "10" }, String(xv + 1)));
      });
      svg.addEventListener("mouseleave", function () { hideTooltip(residTip); });
      var oldSvg = residWrap.querySelector("svg");
      if (oldSvg) residWrap.replaceChild(svg, oldSvg);
      else residWrap.insertBefore(svg, residTip);
    }

    function updateShowcase(syncUrl) {
      var series = showcase[activeKey];
      var stages = series.stages;
      if (activeStage >= stages.length) activeStage = stages.length - 1;
      var st = stages[activeStage];
      btnNoisy.setAttribute("aria-pressed", activeKey === "noisy_plant" ? "true" : "false");
      btnUnres.setAttribute("aria-pressed", activeKey === "unresolved_source" ? "true" : "false");

      showFitStage("sc", series, activeStage, pillsWrap);
      slider.max = String(stages.length - 1);
      slider.value = String(activeStage);
      counter.textContent = (activeStage + 1) + "/" + stages.length;

      renderSeriesSvg(series, st);
      renderResidualsSvg(series, st);
      if (syncUrl) {
        setQueryParams({ mode: activeKey === "noisy_plant" ? "plant" : "unresolved", stage: activeStage + 1 });
      }
    }

    btnNoisy.addEventListener("click", function () {
      stopPlay();
      activeKey = "noisy_plant";
      updateShowcase(true);
    });
    btnUnres.addEventListener("click", function () {
      stopPlay();
      activeKey = "unresolved_source";
      updateShowcase(true);
    });
    pillsWrap.addEventListener("click", function (ev) {
      var btn = ev.target.closest("[data-stage-idx]");
      if (!btn) return;
      stopPlay();
      activeStage = Number(btn.getAttribute("data-stage-idx"));
      updateShowcase(true);
    });
    slider.addEventListener("input", function () {
      stopPlay();
      activeStage = Number(slider.value);
      updateShowcase(true);
    });
    if (playBtn) {
      playBtn.addEventListener("click", function () {
        if (playTimer !== null) {
          stopPlay();
          return;
        }
        var maxIdx = showcase[activeKey].stages.length - 1;
        if (activeStage >= maxIdx - 1) activeStage = 0;
        updateShowcase(true);
        playBtn.setAttribute("aria-pressed", "true");
        playBtn.innerHTML = "&#9208; Pause";
        playTimer = setInterval(function () {
          var limit = showcase[activeKey].stages.length - 1;
          if (activeStage >= limit) {
            stopPlay();
            return;
          }
          activeStage += 1;
          updateShowcase(true);
          if (activeStage >= limit) stopPlay();
        }, 1250);
      });
    }
    updateShowcase(false);
  }

  // 4. R set.seed Shifted-Origin Explorer (BigInt mod 2^32)
  var originInput = document.getElementById("origin-seed-input");
  var originBody = document.getElementById("origin-table-body");
  var originRscript = document.getElementById("origin-rscript");
  var originCopy = document.querySelector('[data-copy-target="origin-rscript"]');
  var originErr = document.getElementById("origin-error");
  if (originInput && originBody && originRscript && typeof BigInt !== "undefined") {
    var MASK32 = BigInt("0xffffffff");
    var MOD32 = BigInt("0x100000000");
    var SIGN32 = BigInt("0x80000000");
    var A_LCG = BigInt(69069);
    var A_INV = BigInt(2783094533);

    function stepSeed(seedBig, steps) {
      var x = ((seedBig % MOD32) + MOD32) & MASK32;
      var count = Math.abs(steps);
      for (var i = 0; i < count; i++) {
        if (steps > 0) x = (A_LCG * x + BigInt(1)) & MASK32;
        else x = (A_INV * ((x - BigInt(1) + MOD32) & MASK32)) & MASK32;
      }
      return x;
    }
    function asSigned32(u) {
      return u >= SIGN32 ? u - MOD32 : u;
    }

    function updateOrigins(rawStr, syncUrl) {
      var trimmed = String(rawStr || "").trim();
      originCopy.disabled = true;
      originRscript.textContent = "";
      originBody.replaceChildren();
      if (!/^-?\d+$/.test(trimmed)) {
        originErr.textContent = "Enter a 32-bit integer between -2147483648 and 4294967295.";
        originErr.classList.remove("hidden");
        return;
      }
      var val = BigInt(trimmed);
      if (val < BigInt(-2147483648) || val > BigInt(4294967295)) {
        originErr.textContent = "Seed out of 32-bit range (-2147483648 to 4294967295).";
        originErr.classList.remove("hidden");
        return;
      }
      originErr.classList.add("hidden");
      var s0 = asSigned32(((val % MOD32) + MOD32) & MASK32);
      var shifts = [-2, -1, 0, 1, 2, 3];
      shifts.forEach(function (k) {
        var u = stepSeed(val, k);
        var s = asSigned32(u);
        var eq = "";
        if (s === -SIGN32 || s0 === -SIGN32) eq = "R reserves this signed seed for NA_integer_";
        else if (k === 0) eq = "<code>set.seed(" + s0 + ")</code> skip 0 (reference)";
        else if (k > 0) eq = "<code>set.seed(" + s0 + ")</code> skip " + k + " &equiv; <code>set.seed(" + s + ")</code> skip 0";
        else eq = "<code>set.seed(" + s + ")</code> skip " + (-k) + " &equiv; <code>set.seed(" + s0 + ")</code> skip 0";
        var tr = document.createElement("tr");
        tr.innerHTML =
          '<td class="num"><code>' + (k >= 0 ? "+" + k : String(k)) + "</code></td>" +
          '<td class="num"><code>' + s + "</code></td>" +
          '<td class="num"><code>' + u + "</code></td>" +
          "<td>" + eq + "</td>";
        originBody.appendChild(tr);
      });
      var s1 = asSigned32(stepSeed(val, 1));
      originCopy.disabled = s0 === -SIGN32 || s1 === -SIGN32;
      originRscript.textContent = originCopy.disabled ?
        "R reserves −2147483648 for missing integers. Choose another seed for this check." :
        "Rscript -e 'set.seed(" + s0 + "); a <- runif(227); set.seed(" + s1 + "); identical(a[-1], runif(226))'";
      if (syncUrl) setQueryParams({ seed: String(s0) });
    }

    var qSeed = initialParams.get("seed");
    if (qSeed !== null && /^-?\d+$/.test(qSeed.trim())) {
      originInput.value = qSeed.trim();
      updateOrigins(qSeed.trim(), false);
    }
    originInput.addEventListener("input", function () { updateOrigins(originInput.value, true); });
    document.addEventListener("click", function (ev) {
      var btn = ev.target.closest("[data-origin-preset]");
      if (!btn) return;
      var preset = btn.getAttribute("data-origin-preset");
      originInput.value = preset;
      updateOrigins(preset, true);
    });
  }

  // 5. Proof Inspector interactivity (2D scatter + 2-col table + URL deep link + tamper demo)
  var certsScript = document.getElementById("certs-data");
  if (certsScript) {
    var certs = JSON.parse(certsScript.textContent);
    var certIdx = 0;
    var qCert = (initialParams.get("cert") || "").trim().toLowerCase();
    if (qCert) {
      for (var ci = 0; ci < certs.length; ci++) {
        if (
          certs[ci].id.toLowerCase() === qCert ||
          certs[ci].slug.toLowerCase() === qCert ||
          certs[ci].target.id.toLowerCase() === qCert
        ) {
          certIdx = ci;
          break;
        }
      }
    }

    var showAllRows = false;
    var changedTarget = false;
    var substituteButton = document.getElementById("demo-substitute");
    var tabs = document.getElementById("cert-tabs");
    var demoBanner = document.getElementById("demo-banner");
    var toggleRowsBtn = document.getElementById("insp-toggle-rows");
    var scatterCard = document.getElementById("insp-scatter-card");
    var scatterWrap = document.getElementById("insp-scatter-wrap");
    var scatterMeta = document.getElementById("insp-scatter-meta");
    var replayHead = document.getElementById("insp-replay-head");

    function codeElement(text) {
      const code = document.createElement("code");
      code.textContent = text;
      return code;
    }

    function badgeElement(cls, text, title) {
      const span = document.createElement("span");
      span.className = "badge " + cls;
      if (title) span.title = title;
      span.textContent = text;
      return span;
    }

    function formatSignedBits(value) {
      const num = Number(value);
      if (!Number.isFinite(num)) return "+0.0";
      const clean = Math.abs(num) < 0.05 ? 0 : num;
      return (clean >= 0 ? "+" : "") + clean.toFixed(1);
    }

    function replayBadgeElement(kind) {
      if (kind === "exact_values") {
        return badgeElement("b-exact", "exact_values", "Every pinned value reproduced numerically without patches");
      }
      if (kind === "patched") {
        return badgeElement("b-order", "patched", "Every pinned value reproduced numerically using explicit patches");
      }
      if (kind === "order_only") {
        return badgeElement("b-order", "order_only", "Relative order only; numeric values were NOT replayed");
      }
      return badgeElement("b-none", "none", "Replay or target binding failed");
    }

    function marginBadgeElement(c) {
      const outcome = String(c.outcome || "");
      if (outcome === "mismatch") {
        return badgeElement("b-none", "mismatch");
      }
      const m = c.score_metrics || {};
      const isMdl = c.score_mode === "mdl";
      const margin = isMdl ? m.bits_saved : m.excess_bits;
      if (outcome === "weak") {
        return badgeElement("b-order", "weak (" + formatSignedBits(margin) + " bits)");
      }
      if (outcome === "strong" || outcome === "match") {
        const unit = isMdl ? "bits saved" : "excess bits";
        return badgeElement("b-info", formatSignedBits(margin) + " " + unit);
      }
      return badgeElement("b-mut", outcome);
    }

    function renderScatterSvg(c) {
      if (!scatterCard || !scatterWrap) return;
      var pts = c.scatter_points || [];
      if (!pts.length) {
        scatterCard.classList.add("hidden");
        return;
      }
      scatterCard.classList.remove("hidden");
      if (scatterMeta) {
        scatterMeta.textContent =
          pts.length + " pairs" + (c.scatter_corr !== null && c.scatter_corr !== undefined ? " · r = " + Number(c.scatter_corr).toFixed(3) : "");
      }
      var W = 500, H = 264, pL = 58, pR = 24, pT = 26, pB = 46;
      var pw = W - pL - pR, ph = H - pT - pB;
      var xs = pts.map(function (p) { return p.x_num; });
      var ys = pts.map(function (p) { return p.y_num; });
      var minX = Math.min.apply(null, xs), maxX = Math.max.apply(null, xs);
      var minY = Math.min.apply(null, ys), maxY = Math.max.apply(null, ys);
      var padX = Math.max((maxX - minX) * 0.1, 0.5);
      var padY = Math.max((maxY - minY) * 0.1, 0.5);
      minX -= padX; maxX += padX; minY -= padY; maxY += padY;
      var sx = function (x) { return pL + (x - minX) / (maxX - minX) * pw; };
      var sy = function (y) { return pT + (1 - (y - minY) / (maxY - minY)) * ph; };

      var svg = el("svg", { id: "insp-scatter-svg", viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "2-column joint scatter plot of col 0 versus col 1" });
      for (var i = 0; i <= 4; i++) {
        var yv = minY + (maxY - minY) * (i / 4);
        var yy = sy(yv);
        svg.appendChild(el("line", { x1: pL, y1: yy.toFixed(1), x2: W - pR, y2: yy.toFixed(1), stroke: "var(--line)", "stroke-width": 1 }));
        svg.appendChild(el("text", { x: pL - 8, y: (yy + 4).toFixed(1), "text-anchor": "end", fill: "var(--mut)", "font-size": "10.5" }, yv.toFixed(1)));
        var xv = minX + (maxX - minX) * (i / 4);
        var xx = sx(xv);
        svg.appendChild(el("line", { x1: xx.toFixed(1), y1: pT, x2: xx.toFixed(1), y2: pT + ph, stroke: "var(--line)", "stroke-width": 0.7, "stroke-dasharray": "2,3" }));
        svg.appendChild(el("text", { x: xx.toFixed(1), y: (pT + ph + 18).toFixed(1), "text-anchor": "middle", fill: "var(--mut)", "font-size": "10.5" }, xv.toFixed(1)));
      }
      svg.appendChild(el("text", { x: pL, y: 14, "text-anchor": "start", fill: "var(--mut)", "font-size": "10.5", "font-weight": "600" }, "Col 1 (y)"));
      svg.appendChild(el("text", { x: (pL + pw / 2).toFixed(1), y: H - 6, "text-anchor": "middle", fill: "var(--mut)", "font-size": "10.5", "font-weight": "600" }, "Col 0 (x)"));

      pts.forEach(function (p) {
        var cx = sx(p.x_num), cy = sy(p.y_num);
        var ring = el("circle", { cx: cx.toFixed(1), cy: cy.toFixed(1), r: 5.5, fill: "var(--acc-bg)", stroke: "var(--acc)", "stroke-width": 1.8 });
        ring.appendChild(el("title", null, "row " + p.row + ": x=" + p.x + ", y=" + p.y + " (" + p.status + ")"));
        svg.appendChild(ring);
        svg.appendChild(el("circle", { cx: cx.toFixed(1), cy: cy.toFixed(1), r: 2.3, fill: "var(--acc)" }));
      });
      scatterWrap.replaceChildren(svg);
    }

    function renderCert(resetBanner, syncUrl) {
      var c = certs[certIdx];
      var tabBtns = tabs.querySelectorAll("[data-cert-idx]");
      tabBtns.forEach(function (b, i) {
        b.setAttribute("aria-selected", i === certIdx ? "true" : "false");
      });
      if (resetBanner) {
        changedTarget = false;
        demoBanner.className = "alert-box hidden";
        demoBanner.textContent = "";
      }
      substituteButton.disabled = changedTarget;

      // Contributors choose these names. Never read one as HTML.
      document.getElementById("insp-cert-id").replaceChildren(codeElement(c.id));
      document.getElementById("insp-badges").replaceChildren(
        replayBadgeElement(c.replay_kind),
        " ",
        marginBadgeElement(c)
      );
      document.getElementById("insp-detail").textContent = c.detail;
      document.getElementById("insp-target-id").replaceChildren(
        codeElement(c.target.id), " @v" + c.target.version
      );
      document.getElementById("insp-digest").innerHTML =
        '<code title="' + c.target.digest + '">' + c.target.digest.slice(0, 16) + "&hellip;</code>";
      document.getElementById("insp-rule").innerHTML =
        "<code>" + c.target.shape + "</code> &middot; <code>" + c.target.rounding + "</code> / " + c.target.precision;
      document.getElementById("insp-selection").textContent = c.target.selection;
      document.getElementById("insp-links").innerHTML =
        '<a href="' + c.target_href + '">target JSON</a> &middot; <a href="' + c.cert_href + '">certificate JSON</a>';
      document.getElementById("insp-claim-kind").textContent = c.claim_kind;
      document.getElementById("insp-source").textContent = c.source_code;

      var sBox = document.getElementById("insp-score-box");
      var m = c.score_metrics;
      if (c.score_mode === "mdl") {
        var pct = Math.min(100, Math.max(4, (m.total_bits / Math.max(m.baseline_bits, 1)) * 100));
        sBox.innerHTML =
          '<div><strong class="strong">' + (m.bits_saved >= 0 ? "+" : "") + m.bits_saved.toFixed(1) +
          ' MDL bits saved</strong> <span class="sub">(' + Math.round(m.total_bits) + "b program+patch vs " +
          Math.round(m.baseline_bits) + "b packed baseline)</span></div>" +
          '<div class="bar-track"><div class="bar-fill" style="width:' + pct.toFixed(1) + '%"></div></div>';
      } else {
        sBox.innerHTML =
          "<div><strong>" + (m.excess_bits >= 0 ? "+" : "") + m.excess_bits.toFixed(1) +
          ' excess bits</strong> <span class="sub">(evidence ' + m.evidence_bits.toFixed(1) +
          "b &minus; search " + m.search_bits.toFixed(1) + "b)</span></div>";
      }

      if (changedTarget) scatterCard.classList.add("hidden");
      else renderScatterSvg(c);
      sBox.hidden = changedTarget;

      var replayWrap = document.getElementById("insp-replay-wrap");
      replayWrap.classList.toggle("wrap-tampered", changedTarget);

      var tbody = document.getElementById("insp-replay-body");
      tbody.innerHTML = "";
      var is2Col = c.scatter_points && c.scatter_points.length > 0;
      if (changedTarget) {
        // Read the exact decimal strings that were used to compute the new fingerprint.
        const values = JSON.parse(c.substitute_demo.canonical_json).values;
        const width = is2Col ? 2 : 1;
        const count = values.length / width;
        const shown = showAllRows ? count : Math.min(12, count);
        document.getElementById("insp-row-count").textContent = "showing " + shown + " of " + count;
        document.getElementById("insp-badges").replaceChildren(
          badgeElement("b-none", "Different target")
        );
        document.getElementById("insp-detail").textContent = "The certificate refers to the original table. Replay stopped before comparing any values.";
        toggleRowsBtn.textContent = showAllRows ? "Show first 12" : "Show all " + count + " rows";
        toggleRowsBtn.style.display = count > 12 ? "" : "none";
        replayHead.innerHTML = '<tr><th class="num">Row</th><th class="num">Original</th>' +
          '<th class="num">With 1,000 added</th><th>Check</th></tr>';
        for (let i = 0; i < shown; i++) {
          const start = i * width;
          const original = c.replay_rows.slice(start, start + width).map(row => row.target);
          const replacement = values.slice(start, start + width);
          const tr = tbody.insertRow();
          for (const value of [i, original.join(", "), replacement.join(", ")]) {
            const cell = tr.insertCell();
            cell.className = "num";
            cell.textContent = value;
          }
          tr.insertCell().innerHTML = '<span class="badge b-none">blocked</span>';
        }
      } else if (is2Col) {
        var rows2 = showAllRows ? c.scatter_points : c.scatter_points.slice(0, 12);
        document.getElementById("insp-row-count").textContent =
          "showing " + rows2.length + " of " + c.scatter_points.length + " rows";
        toggleRowsBtn.textContent = showAllRows ? "Show first 12 rows" : "Show all " + c.scatter_points.length + " rows";
        toggleRowsBtn.style.display = c.scatter_points.length > 12 ? "" : "none";
        if (replayHead) {
          replayHead.innerHTML =
            '<tr><th class="num">Row</th><th class="num">Col 0 (x)</th><th class="num">Col 1 (y)</th>' +
            '<th class="num">Replayed (x, y)</th><th>Check</th></tr>';
        }
        rows2.forEach(function (p) {
          var tr = document.createElement("tr");
          var cls = p.status === "exact" ? "b-exact" : (p.status === "rank_only" ? "b-order" : "b-none");
          tr.innerHTML =
            '<td class="num">' + p.row + "</td>" +
            '<td class="num"><code>' + p.x + "</code></td>" +
            '<td class="num"><code>' + p.y + "</code></td>" +
            '<td class="num"><code>(' + p.x_pred + ", " + p.y_pred + ")</code></td>" +
            '<td><span class="badge ' + cls + '">' + p.status + "</span></td>";
          tbody.appendChild(tr);
        });
      } else {
        var rows = showAllRows ? c.replay_rows : c.replay_rows.slice(0, 12);
        document.getElementById("insp-row-count").textContent =
          "showing " + rows.length + " of " + c.replay_rows.length;
        toggleRowsBtn.textContent = showAllRows ? "Show first 12" : "Show all " + c.replay_rows.length + " values";
        toggleRowsBtn.style.display = c.replay_rows.length > 12 ? "" : "none";
        if (replayHead) {
          replayHead.innerHTML =
            '<tr><th class="num">#</th><th class="num">Pinned Target</th><th class="num">Replayed</th>' +
            '<th class="num">Residual</th><th>Check</th></tr>';
        }
        rows.forEach(function (r) {
          var tr = document.createElement("tr");
          var cls = r.status === "exact" ? "b-exact" : (r.status === "rank_only" ? "b-order" : "b-none");
          tr.innerHTML =
            '<td class="num">' + r.i + "</td>" +
            '<td class="num"><code>' + r.target + "</code></td>" +
            '<td class="num"><code>' + r.predicted + "</code></td>" +
            '<td class="num"><code>' + r.residual + "</code></td>" +
            '<td><span class="badge ' + cls + '">' + r.status + "</span></td>";
          tbody.appendChild(tr);
        });
      }
      if (syncUrl) setQueryParams({ cert: c.slug });
    }

    tabs.addEventListener("click", function (ev) {
      var btn = ev.target.closest("[data-cert-idx]");
      if (!btn) return;
      certIdx = Number(btn.getAttribute("data-cert-idx"));
      showAllRows = false;
      renderCert(true, true);
    });

    toggleRowsBtn.addEventListener("click", function () {
      showAllRows = !showAllRows;
      renderCert(false, false);
    });

    function sha256Hex(str, fallback) {
      if (window.crypto && window.crypto.subtle && window.TextEncoder) {
        return window.crypto.subtle.digest("SHA-256", new TextEncoder().encode(str)).then(function (buf) {
          return Array.from(new Uint8Array(buf)).map(function (b) {
            return b.toString(16).padStart(2, "0");
          }).join("");
        }).catch(function () { return fallback; });
      }
      return Promise.resolve(fallback);
    }

    substituteButton.addEventListener("click", function () {
      const cert = certs[certIdx];
      const sub = cert.substitute_demo;
      changedTarget = true;
      renderCert(false, false);
      demoBanner.className = "alert-box alert-err";
      demoBanner.innerHTML =
        "<strong>Different table. Replay stopped.</strong> Adding 1,000 leaves every rank unchanged, " +
        "but the fingerprint changes from <code>" + cert.target.digest.slice(0, 16) +
        "&hellip;</code> to <code></code>. Even a claim about ranks applies only to the original table. " +
        "Choose Reset to restore it.";
      // A late digest must never overwrite a newer verdict after Reset or a tab change.
      const digest = demoBanner.querySelector("code:last-of-type");
      digest.textContent = sub.mutated_digest.slice(0, 16) + "…";
      sha256Hex(sub.canonical_json, sub.mutated_digest).then(function (hex) {
        digest.textContent = hex.slice(0, 16) + "…";
      });
    });

    document.getElementById("demo-rank-compare").addEventListener("click", function () {
      const rankCert = certs.find(c => c.replay_kind === "order_only");
      const exactCert = rankCert && certs.find(c => c.replay_kind === "exact_values" &&
        c.target.digest === rankCert.target.digest && c.claim_kind === "recipe");
      if (!exactCert || !rankCert) return;
      certIdx = certs.indexOf(rankCert);
      showAllRows = false;
      renderCert(true, true);
      demoBanner.className = "alert-box alert-info";
      demoBanner.innerHTML =
        "<strong>Two claims about the same " + rankCert.target.n_values + " values.</strong> The recipe in " +
        "<strong></strong> reproduces every printed value. " +
        "The selected claim, <strong></strong>, checks which values " +
        "are larger or smaller. Its raw draws can differ from the target values.";
      const labels = demoBanner.querySelectorAll("strong");
      labels[1].textContent = exactCert.short_label;
      labels[2].textContent = rankCert.short_label;
    });

    document.getElementById("demo-reset").addEventListener("click", function () {
      showAllRows = false;
      renderCert(true, false);
    });

    renderCert(true, false);
  }

  // 6. Empirical Mauna Loa CO2 vs. Fit-to-Plant Seeded Twin interactive controls
  var empEl = document.getElementById("empirical-data");
  if (empEl) {
    var empirical = JSON.parse(empEl.textContent || "{}");
    var eKey = "real_empirical";
    var eStage = empirical[eKey].stages.length - 1;
    var btnEmpReal = document.getElementById("btn-emp-real");
    var btnEmpTwin = document.getElementById("btn-emp-twin");
    var ePills = document.getElementById("emp-stage-pills");
    var eSlider = document.getElementById("emp-stage-slider");
    var eCounter = document.getElementById("emp-stage-counter");
    var eSeriesWrap = document.getElementById("emp-series-wrap");
    var eResidWrap = document.getElementById("emp-residuals-wrap");

    var monthFormat = new Intl.DateTimeFormat("en-US", {month: "short", year: "numeric", timeZone: "UTC"});
    function monthName(index) { return monthFormat.format(Date.UTC(1959, index)); }

    function renderEmpSeries(series, stage) {
      var indices = series.indices, obs = series.target_values, pred = stage.predicted_values;
      var wStart = series.withheld_start;
      var W = 760, H = 248, pL = 52, pR = 18, pT = 18, pB = 34;
      var pw = W - pL - pR, ph = H - pT - pB;
      var minX = indices[0], maxX = indices[indices.length - 1];
      var minY = Infinity, maxY = -Infinity;
      for (var i = 0; i < obs.length; i++) {
        minY = Math.min(minY, obs[i], pred[i]);
        maxY = Math.max(maxY, obs[i], pred[i]);
      }
      var pad = Math.max((maxY - minY) * 0.08, 0.5);
      minY -= pad; maxY += pad;
      var sx = function (x) { return pL + (x - minX) / (maxX - minX) * pw; };
      var sy = function (y) { return pT + (1 - (y - minY) / (maxY - minY)) * ph; };
      var wx = sx(wStart - 0.5);
      var svg = el("svg", { id: "emp-series-svg", viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": series.title + " compared with predictions" });
      svg.appendChild(el("rect", { x: wx.toFixed(1), y: pT, width: Math.max(0, W - pR - wx).toFixed(1), height: ph, fill: "var(--withheld-bg)" }));
      svg.appendChild(el("line", { x1: wx.toFixed(1), y1: pT, x2: wx.toFixed(1), y2: pT + ph, stroke: "var(--info)", "stroke-width": 1.4, "stroke-dasharray": "5,4" }));
      svg.appendChild(el("text", { x: (wx + 6).toFixed(1), y: pT + 13, fill: "var(--info)", "font-size": "10.5", "font-weight": "600" }, "1992–1997"));
      for (var g = 0; g < 5; g++) {
        var v = minY + (maxY - minY) * (g / 4), yy = sy(v);
        svg.appendChild(el("line", { x1: pL, y1: yy.toFixed(1), x2: W - pR, y2: yy.toFixed(1), stroke: "var(--line)", "stroke-width": 1 }));
        svg.appendChild(el("text", { x: pL - 8, y: (yy + 4).toFixed(1), "text-anchor": "end", fill: "var(--mut)", "font-size": "10.5" }, v.toFixed(1)));
      }
      [0, Math.floor(maxX / 4), Math.floor(maxX / 2), wStart, maxX].forEach(function (xv) {
        svg.appendChild(el("text", { x: sx(xv).toFixed(1), y: H - 12, "text-anchor": "middle", fill: "var(--mut)", "font-size": "10.5" }, String(1959 + Math.floor(xv / 12))));
      });
      var obsPts = [], predPts = [];
      for (var j = 0; j < indices.length; j++) {
        obsPts.push(sx(indices[j]).toFixed(1) + "," + sy(obs[j]).toFixed(1));
        predPts.push(sx(indices[j]).toFixed(1) + "," + sy(pred[j]).toFixed(1));
      }
      svg.appendChild(el("polyline", { fill: "none", stroke: "var(--mut)", "stroke-opacity": 0.45, "stroke-width": 1.2, points: obsPts.join(" ") }));
      svg.appendChild(el("polyline", { fill: "none", stroke: "var(--acc)", "stroke-width": 2.2, points: predPts.join(" ") }));
      for (var k = 0; k < indices.length; k++) {
        var c = el("circle", { cx: sx(indices[k]).toFixed(1), cy: sy(obs[k]).toFixed(1), r: 1.6, fill: "var(--fg)", "fill-opacity": 0.72 });
        c.appendChild(el("title", null, monthName(indices[k]) + ": obs " + obs[k].toFixed(2) + ", fit " + pred[k].toFixed(2) + ", res " + stage.residuals[k].toFixed(2)));
        svg.appendChild(c);
      }
      eSeriesWrap.innerHTML = "";
      eSeriesWrap.appendChild(svg);
    }

    function renderEmpResiduals(series, stage) {
      var indices = series.indices, res = stage.residuals, wStart = series.withheld_start;
      var W = 760, H = 126, pL = 52, pR = 18, pT = 14, pB = 26;
      var pw = W - pL - pR, ph = H - pT - pB;
      var minX = indices[0], maxX = indices[indices.length - 1];
      var maxAbs = 0;
      for (var i = 0; i < res.length; i++) maxAbs = Math.max(maxAbs, Math.abs(res[i]));
      var lim = Math.max(maxAbs * 1.15, 0.5);
      var sx = function (x) { return pL + (x - minX) / (maxX - minX) * pw; };
      var sy = function (r) { return pT + (1 - (r + lim) / (2 * lim)) * ph; };
      var wx = sx(wStart - 0.5), y0 = sy(0);
      var svg = el("svg", { id: "emp-residuals-svg", viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": series.title + " residuals" });
      svg.appendChild(el("rect", { x: wx.toFixed(1), y: pT, width: Math.max(0, W - pR - wx).toFixed(1), height: ph, fill: "var(--withheld-bg)" }));
      svg.appendChild(el("line", { x1: wx.toFixed(1), y1: pT, x2: wx.toFixed(1), y2: pT + ph, stroke: "var(--info)", "stroke-width": 1.2, "stroke-dasharray": "5,4" }));
      svg.appendChild(el("line", { x1: pL, y1: y0.toFixed(1), x2: W - pR, y2: y0.toFixed(1), stroke: "var(--line-strong)", "stroke-width": 1.2 }));
      [-lim, 0, lim].forEach(function (v) {
        svg.appendChild(el("text", { x: pL - 8, y: (sy(v) + 3.5).toFixed(1), "text-anchor": "end", fill: "var(--mut)", "font-size": "10" }, (v >= 0 ? "+" : "") + v.toFixed(2)));
      });
      for (var k = 0; k < indices.length; k++) {
        var r = res[k], xx = sx(indices[k]), yy = sy(r), zero = Math.abs(r) < 1e-9;
        var col = zero ? "var(--acc)" : "var(--series-1)";
        if (!zero) {
          svg.appendChild(el("line", { x1: xx.toFixed(1), y1: y0.toFixed(1), x2: xx.toFixed(1), y2: yy.toFixed(1), stroke: col, "stroke-width": 0.9, "stroke-opacity": 0.72 }));
        }
        var d = el("circle", { cx: xx.toFixed(1), cy: yy.toFixed(1), r: 1.4, fill: col });
        d.appendChild(el("title", null, monthName(indices[k]) + ": residual " + (r >= 0 ? "+" : "") + r.toFixed(2)));
        svg.appendChild(d);
      }
      [0, Math.floor(maxX / 4), Math.floor(maxX / 2), wStart, maxX].forEach(function (xv) {
        svg.appendChild(el("text", { x: sx(xv).toFixed(1), y: H - 8, "text-anchor": "middle", fill: "var(--mut)", "font-size": "10" }, String(1959 + Math.floor(xv / 12))));
      });
      eResidWrap.innerHTML = "";
      eResidWrap.appendChild(svg);
    }

    function updateEmpirical() {
      var series = empirical[eKey];
      var stages = series.stages;
      if (eStage >= stages.length) eStage = stages.length - 1;
      var st = stages[eStage];

      btnEmpReal.setAttribute("aria-pressed", eKey === "real_empirical" ? "true" : "false");
      btnEmpTwin.setAttribute("aria-pressed", eKey === "seeded_twin" ? "true" : "false");

      showFitStage("emp", series, eStage, ePills);
      eSlider.max = String(stages.length - 1);
      eSlider.value = String(eStage);
      eCounter.textContent = (eStage + 1) + "/" + stages.length;

      renderEmpSeries(series, st);
      renderEmpResiduals(series, st);
    }

    btnEmpReal.addEventListener("click", function () {
      eKey = "real_empirical";
      updateEmpirical();
    });
    btnEmpTwin.addEventListener("click", function () {
      eKey = "seeded_twin";
      updateEmpirical();
    });
    ePills.addEventListener("click", function (ev) {
      var btn = ev.target.closest("[data-emp-stage]");
      if (!btn) return;
      eStage = Number(btn.getAttribute("data-emp-stage"));
      updateEmpirical();
    });
    eSlider.addEventListener("input", function () {
      eStage = Number(eSlider.value);
      updateEmpirical();
    });
    updateEmpirical();
  }
})();
