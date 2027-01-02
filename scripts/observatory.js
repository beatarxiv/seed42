// Seed42 Observatory: Hero 3-Specimen Switcher, Dataset Frontier Mosaic,
// Momentum Leaderboard Tabs, Zero-Backend Your Lab Mode, and ?lab= link sync.
(function () {
  "use strict";

  const LAB_KEY = "seed42-lab-handle";
  const HANDLE_RE = /^[A-Za-z0-9][A-Za-z0-9_-]{0,38}$/;
  const SVG_NS = "http://www.w3.org/2000/svg";

  function cleanHandle(raw) {
    return String(raw || "").trim().replace(/^@+/, "");
  }

  function isSafeHandle(handle) {
    return HANDLE_RE.test(handle);
  }

  function fmtNum(n) {
    if (typeof n !== "number" || !Number.isFinite(n)) return "—";
    return n.toLocaleString("en-US");
  }

  function svgEl(tag, attrs, text) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        node.setAttribute(k, String(v));
      }
    }
    if (text !== undefined) node.textContent = text;
    return node;
  }

  /** Deterministic geometric Lab sigil (100% offline, theme-aware). */
  function createLabSigil(seed, size) {
    let hash = 2166136261;
    const str = String(seed || "lab").toLowerCase();
    for (let i = 0; i < str.length; i++) {
      hash ^= str.charCodeAt(i);
      hash = Math.imul(hash, 16777619);
    }
    const svg = svgEl("svg", {
      class: "lab-sigil",
      width: size,
      height: size,
      viewBox: "0 0 36 36",
      "aria-hidden": "true",
      focusable: "false",
    });
    svg.appendChild(svgEl("rect", {
      x: 1, y: 1, width: 34, height: 34, rx: 8,
      fill: "var(--surface-2)", stroke: "var(--line-strong)", "stroke-width": 1.2,
    }));
    const c1 = (hash & 1) ? "var(--acc)" : "var(--series-1)";
    const c2 = (hash & 1) ? "var(--series-1)" : "var(--acc)";
    const coords = [8.2, 15.4, 22.6];
    let bits = (hash >>> 1) & 0x3f;
    if (!bits) bits = 0x1b;
    const rows = [
      [(bits >> 0) & 1, (bits >> 3) & 1, (bits >> 0) & 1],
      [(bits >> 1) & 1, (bits >> 4) & 1, (bits >> 1) & 1],
      [(bits >> 2) & 1, (bits >> 5) & 1, (bits >> 2) & 1],
    ];
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        if (rows[r][c]) {
          svg.appendChild(svgEl("rect", {
            x: coords[c], y: coords[r], width: 5.2, height: 5.2, rx: 1.2,
            fill: c === 1 ? c1 : c2,
          }));
        }
      }
    }
    return svg;
  }

  /* =========================================================================
   * Module A: Cross-Project ?lab= Link Propagation & Header Lab Pill
   * ========================================================================= */

  function readInitialLab() {
    try {
      const fromUrl = cleanHandle(new URLSearchParams(location.search).get("lab") || "");
      if (fromUrl && isSafeHandle(fromUrl)) {
        try { localStorage.setItem(LAB_KEY, fromUrl); } catch (_) {}
        return fromUrl;
      }
    } catch (_) {}
    try {
      const saved = cleanHandle(localStorage.getItem(LAB_KEY) || "");
      if (saved && isSafeHandle(saved)) return saved;
    } catch (_) {}
    return "";
  }

  function syncPreserveLabLinks(handle) {
    const links = document.querySelectorAll('a[data-preserve-lab="true"]');
    for (const a of links) {
      if (!a.dataset.baseHref) {
        a.dataset.baseHref = a.getAttribute("href") || "";
      }
      const raw = a.dataset.baseHref;
      if (!raw) continue;
      try {
        const isAbs = /^https?:\/\//i.test(raw);
        const url = new URL(raw, location.href);
        if (handle && isSafeHandle(handle)) {
          url.searchParams.set("lab", handle);
        } else {
          url.searchParams.delete("lab");
        }
        if (isAbs) {
          a.href = url.toString();
        } else {
          const query = url.search || "";
          const hash = url.hash || "";
          const pathPart = raw.split(/[?#]/)[0];
          a.setAttribute("href", pathPart + query + hash);
        }
      } catch (_) {}
    }
  }

  const labNavBtn = document.getElementById("lab-nav-btn");
  function updateHeaderLabPill(handle) {
    if (!labNavBtn) return;
    labNavBtn.hidden = false;
    labNavBtn.classList.toggle("is-pinned", Boolean(handle));
    const labelEl = document.getElementById("lab-nav-label");
    if (labelEl) {
      labelEl.textContent = handle ? "@" + handle + " · Lab" : "Your Lab";
    }
  }

  /* =========================================================================
   * Module B: 3-Specimen User-Stepped Hero Switcher (No Auto-Rotate)
   * ========================================================================= */

  const showcase = document.getElementById("specimen-showcase");
  if (showcase) {
    const slides = Array.from(showcase.querySelectorAll(".specimen-slide"));
    const tabs = Array.from(showcase.querySelectorAll("[data-specimen-tab]"));
    const prevBtn = document.getElementById("specimen-prev");
    const nextBtn = document.getElementById("specimen-next");
    const counter = document.getElementById("specimen-counter");
    const kicker = document.getElementById("specimen-kicker");
    let current = 0;

    function showSlide(idx) {
      if (!slides.length) return;
      current = ((idx % slides.length) + slides.length) % slides.length;
      slides.forEach((slide, i) => {
        slide.hidden = i !== current;
      });
      tabs.forEach((tab, i) => {
        const on = i === current;
        tab.classList.toggle("active", on);
        tab.setAttribute("aria-selected", String(on));
        tab.tabIndex = on ? 0 : -1;
      });
      if (counter) counter.textContent = (current + 1) + " / " + slides.length;
      if (kicker) kicker.textContent = slides[current].dataset.specimenKicker || "";
    }

    prevBtn?.addEventListener("click", () => showSlide(current - 1));
    nextBtn?.addEventListener("click", () => showSlide(current + 1));
    tabs.forEach((tab, i) => {
      tab.addEventListener("click", () => showSlide(i));
      tab.addEventListener("keydown", (ev) => {
        if (ev.key === "ArrowRight") {
          ev.preventDefault();
          showSlide(current + 1);
          tabs[current]?.focus();
        } else if (ev.key === "ArrowLeft") {
          ev.preventDefault();
          showSlide(current - 1);
          tabs[current]?.focus();
        }
      });
    });
    showSlide(0);
  }

  /* =========================================================================
   * Module D: Tabbed Momentum Leaderboards (All-Time / Biggest Savings / Next Targets)
   * ========================================================================= */

  const lbSection = document.getElementById("leaderboards");
  if (lbSection) {
    const lbTabs = Array.from(lbSection.querySelectorAll("[data-lb-tab]"));
    const panelMap = {
      "all-time": document.getElementById("lb-all-time"),
      "savings": document.getElementById("lb-savings"),
      "targets": document.getElementById("lb-targets"),
    };

    function activateLbTab(key) {
      if (!panelMap[key]) return;
      for (const tab of lbTabs) {
        const on = tab.dataset.lbTab === key;
        tab.classList.toggle("active", on);
        tab.setAttribute("aria-selected", String(on));
        tab.tabIndex = on ? 0 : -1;
      }
      for (const [k, panel] of Object.entries(panelMap)) {
        if (panel) panel.hidden = k !== key;
      }
    }

    lbTabs.forEach((tab, i) => {
      tab.addEventListener("click", () => activateLbTab(tab.dataset.lbTab || "all-time"));
      tab.addEventListener("keydown", (ev) => {
        if (ev.key === "ArrowRight" || ev.key === "ArrowLeft") {
          ev.preventDefault();
          const step = ev.key === "ArrowRight" ? 1 : -1;
          const next = lbTabs[(i + step + lbTabs.length) % lbTabs.length];
          activateLbTab(next.dataset.lbTab || "all-time");
          next.focus();
        }
      });
    });

    if (location.hash === "#lb-targets" || location.hash === "#next-targets") {
      activateLbTab("targets");
    } else if (location.hash === "#lb-savings" || location.hash === "#biggest-savings") {
      activateLbTab("savings");
    }
  }

  /* =========================================================================
   * Modules C & E: Frontier Mosaic + Velocity Sparkline + Zero-Backend Your Lab
   * ========================================================================= */

  const dataEl = document.getElementById("seed42-observatory-data");
  if (!dataEl || !dataEl.textContent) {
    // Subpage: sync header pill and ?lab= links only.
    const initial = readInitialLab();
    updateHeaderLabPill(initial);
    syncPreserveLabLinks(initial);
    window.addEventListener("storage", (ev) => {
      if (ev.key !== LAB_KEY) return;
      const next = cleanHandle(ev.newValue || "");
      const valid = isSafeHandle(next) ? next : "";
      updateHeaderLabPill(valid);
      syncPreserveLabLinks(valid);
    });
    return;
  }

  let DATA;
  try {
    DATA = JSON.parse(dataEl.textContent);
  } catch (_) {
    return;
  }

  const datasets = Array.isArray(DATA.datasets) ? DATA.datasets : [];
  const labs = Array.isArray(DATA.labs) ? DATA.labs : [];
  const labBySlug = new Map(labs.map((l) => [l.handle.toLowerCase(), l]));

  // Velocity sparkline dot readout interactivity.
  const velSvg = document.getElementById("velocity-svg");
  const velReadout = document.getElementById("velocity-readout");
  if (velSvg && velReadout) {
    const defaultReadout = velReadout.textContent || "";
    const dots = velSvg.querySelectorAll(".vel-dot");
    dots.forEach((dot) => {
      const show = () => {
        const d = dot.getAttribute("data-vel-date") || "";
        const cum = dot.getAttribute("data-vel-cum") || "";
        const day = dot.getAttribute("data-vel-day") || "";
        velReadout.textContent = d + " · " + cum + " total (+" + day + ")";
      };
      dot.addEventListener("mouseenter", show);
      dot.addEventListener("focus", show);
    });
    velSvg.addEventListener("mouseleave", () => {
      velReadout.textContent = defaultReadout;
    });
  }

  // Frontier Mosaic state & renderer.
  const mosaic = document.getElementById("frontier-mosaic");
  const inspector = document.getElementById("frontier-inspector");
  const groupBtns = Array.from(document.querySelectorAll(".fgroup-btn"));
  const labHighlightWrap = document.getElementById("lab-highlight-wrap");
  const labHighlightToggle = document.getElementById("lab-highlight-toggle");

  let activeGroup = "all";
  let activeLabHandle = "";
  let activeLabSlug = "";
  let labLedSlugs = new Set();
  let labOutrankedSlugs = new Set();

  const STATUS_ORDER = {
    model_leads: 0,
    challenge_solved: 1,
    baseline_leads: 2,
    needs_model: 3,
    challenge_open: 4,
    recipe_only: 5,
  };

  function fillHeightPct(pct) {
    const clamped = Math.max(0, Math.min(100, Number(pct) || 0));
    if (clamped <= 0) return 0;
    return Math.max(18, Math.min(100, Math.round(Math.sqrt(clamped / 100) * 100)));
  }

  function inspectDataset(ds) {
    if (!inspector) return;
    inspector.replaceChildren();

    const badge = document.createElement("span");
    badge.className = "insp-badge insp-" + ds.status;
    badge.textContent = ds.status_label;

    const titleLink = document.createElement("a");
    titleLink.className = "insp-title";
    titleLink.href = ds.href;
    titleLink.textContent = ds.title;

    const metric = document.createElement("span");
    metric.className = "insp-vals";
    if (ds.status === "model_leads") {
      metric.textContent =
        fmtNum(ds.best_bits) + " vs " + fmtNum(ds.baseline_bits) +
        " bits (-" + Number(ds.savings_pct).toFixed(1) + "% vs baseline)";
    } else if (ds.status === "challenge_solved") {
      metric.textContent =
        ds.withheld_verified + " hidden exact · " + fmtNum(ds.program_bits) +
        " code bits (-" + Number(ds.savings_pct).toFixed(1) + "%)";
    } else if (ds.status === "baseline_leads") {
      metric.textContent =
        ds.baseline_id + " " + fmtNum(ds.baseline_bits) +
        " bits (closest model " + fmtNum(ds.best_bits) + ")";
    } else {
      metric.textContent = ds.baseline_id + " " + fmtNum(ds.baseline_bits) + " bits · " + ds.count;
    }

    const holder = document.createElement("span");
    holder.className = "insp-holder";
    if (ds.status === "model_leads" || ds.status === "challenge_solved") {
      holder.append("Led by ");
      if (ds.leader_anchor && ds.leader_name) {
        const a = document.createElement("a");
        a.href = "activity.html#" + ds.leader_anchor;
        a.textContent = ds.leader_handle ? "@" + ds.leader_handle : ds.leader_name;
        holder.appendChild(a);
      } else if (ds.leader_name) {
        holder.append(ds.leader_name);
      }
    } else if (ds.status === "challenge_open") {
      holder.textContent = "Open challenge";
    } else {
      holder.textContent = "Automatic baseline leads";
    }

    inspector.append(badge, titleLink, metric, holder);
  }

  function createTileEl(ds) {
    const a = document.createElement("a");
    a.href = ds.href;
    a.dataset.slug = ds.slug;
    let cls = "ftile ftile-" + ds.status;
    if (ds.origin === "measured") cls += " ftile-measured";
    const highlightOn = Boolean(activeLabSlug && (!labHighlightToggle || labHighlightToggle.checked));
    if (highlightOn && labLedSlugs.has(ds.slug)) {
      cls += " ftile-mine";
    } else if (highlightOn && labOutrankedSlugs.has(ds.slug)) {
      cls += " ftile-outranked";
    }
    a.className = cls;

    const detail =
      ds.status === "model_leads"
        ? fmtNum(ds.best_bits) + " vs " + fmtNum(ds.baseline_bits) + " bits (-" + ds.savings_pct + "%)"
        : ds.status === "challenge_solved"
          ? ds.withheld_verified + " hidden exact (-" + ds.savings_pct + "%)"
          : ds.baseline_id + " " + fmtNum(ds.baseline_bits) + " bits";
    a.setAttribute("aria-label", ds.title + ", " + ds.status_label + ", " + detail);
    a.title = ds.title + " · " + detail;

    if ((ds.status === "model_leads" || ds.status === "challenge_solved") && ds.savings_pct > 0) {
      const fill = document.createElement("span");
      fill.className = "ftile-fill";
      fill.style.height = fillHeightPct(ds.savings_pct) + "%";
      a.appendChild(fill);
    }

    a.addEventListener("mouseenter", () => inspectDataset(ds));
    a.addEventListener("focus", () => inspectDataset(ds));
    return a;
  }

  function renderMosaic() {
    if (!mosaic) return;
    mosaic.replaceChildren();
    const list = datasets.slice();

    if (activeGroup === "all") {
      list.sort(
        (a, b) =>
          (STATUS_ORDER[a.status] ?? 9) - (STATUS_ORDER[b.status] ?? 9) ||
          (a.origin === "measured" ? 0 : 1) - (b.origin === "measured" ? 0 : 1) ||
          b.savings_pct - a.savings_pct ||
          a.title.localeCompare(b.title)
      );
      const grid = document.createElement("div");
      grid.className = "ftile-grid";
      for (const ds of list) grid.appendChild(createTileEl(ds));
      mosaic.appendChild(grid);
      return;
    }

    const groups = [];
    if (activeGroup === "origin") {
      const measured = list.filter((d) => d.origin === "measured");
      const synthetic = list.filter((d) => d.origin !== "measured");
      if (measured.length) groups.push({ title: "Measured Datasets", items: measured });
      if (synthetic.length) groups.push({ title: "Synthetic Datasets & Challenges", items: synthetic });
    } else {
      const buckets = [
        { title: "Model Beats Baseline (#1)", items: list.filter((d) => d.status === "model_leads") },
        { title: "Challenges Solved (Exact)", items: list.filter((d) => d.status === "challenge_solved") },
        { title: "Baseline Still Leading", items: list.filter((d) => d.status === "baseline_leads") },
        { title: "Ready for First Model", items: list.filter((d) => d.status === "needs_model") },
        { title: "Open Challenges", items: list.filter((d) => d.status === "challenge_open") },
        { title: "Recipe or Order Only", items: list.filter((d) => d.status === "recipe_only") },
      ];
      for (const b of buckets) {
        if (b.items.length) groups.push(b);
      }
    }

    const wrap = document.createElement("div");
    wrap.className = "fgroup-list";
    for (const g of groups) {
      const block = document.createElement("div");
      block.className = "fgroup-block";
      const head = document.createElement("div");
      head.className = "fgroup-head";
      const nm = document.createElement("span");
      nm.className = "fgroup-name";
      nm.textContent = g.title;
      const meta = document.createElement("span");
      meta.className = "fgroup-meta";
      const beaten = g.items.filter((d) => d.status === "model_leads" || d.status === "challenge_solved").length;
      meta.textContent = activeGroup === "origin" ? beaten + "/" + g.items.length + " beaten or solved" : String(g.items.length);
      head.append(nm, meta);
      const grid = document.createElement("div");
      grid.className = "ftile-grid";
      for (const ds of g.items) grid.appendChild(createTileEl(ds));
      block.append(head, grid);
      wrap.appendChild(block);
    }
    mosaic.appendChild(wrap);
  }

  for (const btn of groupBtns) {
    btn.addEventListener("click", () => {
      activeGroup = btn.getAttribute("data-fgroup") || "all";
      for (const b of groupBtns) {
        const on = b === btn;
        b.classList.toggle("active", on);
        b.setAttribute("aria-pressed", String(on));
      }
      renderMosaic();
    });
  }
  labHighlightToggle?.addEventListener("change", renderMosaic);

  // Zero-Backend Your Lab Modal & Pinned Strip.
  const labStrip = document.getElementById("lab-strip");
  const labModal = document.getElementById("lab-modal");
  const labModalClose = document.getElementById("lab-modal-close");
  const labForm = document.getElementById("lab-handle-form");
  const labInput = document.getElementById("lab-handle-input");
  const labError = document.getElementById("lab-handle-error");
  const labPicker = document.getElementById("lab-picker-list");
  const labUnpinBtn = document.getElementById("lab-unpin-btn");

  function setLabError(msg) {
    if (!labError) return;
    labError.textContent = msg;
    labError.hidden = !msg;
  }

  function renderLabStrip() {
    if (!labStrip) return;
    if (!activeLabSlug) {
      labStrip.hidden = true;
      labStrip.replaceChildren();
      return;
    }
    labStrip.hidden = false;
    labStrip.replaceChildren();

    const known = labBySlug.get(activeLabSlug);
    const displayName = known ? known.name : "@" + activeLabHandle;

    const top = document.createElement("div");
    top.className = "lab-strip-top";

    const who = document.createElement("div");
    who.className = "lab-strip-who";
    who.appendChild(createLabSigil(activeLabHandle, 38));

    const titles = document.createElement("div");
    titles.className = "lab-strip-titles";
    const kicker = document.createElement("span");
    kicker.className = "lab-strip-kicker";
    kicker.textContent = "Pinned Lab";
    const nameRow = document.createElement("div");
    nameRow.className = "lab-strip-name";
    if (known) {
      const a = document.createElement("a");
      a.href = "activity.html#" + known.anchor;
      a.textContent = displayName;
      nameRow.appendChild(a);
    } else {
      nameRow.textContent = displayName;
    }
    const handleSpan = document.createElement("span");
    handleSpan.className = "lab-strip-handle";
    handleSpan.textContent = "@" + activeLabHandle;
    nameRow.append(" ", handleSpan);
    titles.append(kicker, nameRow);
    who.appendChild(titles);

    const actions = document.createElement("div");
    actions.className = "lab-strip-actions";

    const wallBtn = document.createElement("button");
    wallBtn.type = "button";
    wallBtn.className = "lab-action-btn";
    wallBtn.textContent = "Highlight on Frontier";
    wallBtn.addEventListener("click", () => {
      if (labHighlightToggle) {
        labHighlightToggle.checked = true;
        renderMosaic();
      }
      document.getElementById("frontier")?.scrollIntoView({ behavior: "smooth", block: "start" });
    });
    actions.appendChild(wallBtn);

    if (known) {
      const hubLink = document.createElement("a");
      hubLink.className = "lab-action-btn lab-action-primary";
      hubLink.href = known.profile_url;
      hubLink.textContent = "BeatArXiv Lab ↗";
      actions.appendChild(hubLink);

      const obLink = document.createElement("a");
      obLink.className = "lab-action-btn";
      obLink.href = "https://onebetter.beatarxiv.org/?lab=" + encodeURIComponent(activeLabHandle);
      obLink.textContent = "OneBetter ↗";
      actions.appendChild(obLink);
    } else {
      const startLink = document.createElement("a");
      startLink.className = "lab-action-btn lab-action-primary";
      startLink.href = "datasets/";
      startLink.textContent = "Pick a dataset →";
      actions.appendChild(startLink);
    }

    const switchBtn = document.createElement("button");
    switchBtn.type = "button";
    switchBtn.className = "lab-action-btn lab-action-ghost";
    switchBtn.textContent = "Switch";
    switchBtn.addEventListener("click", openLabModal);
    actions.appendChild(switchBtn);

    top.append(who, actions);
    labStrip.appendChild(top);

    const statsRow = document.createElement("div");
    statsRow.className = "lab-strip-stats";
    if (known) {
      const metrics = [
        { k: "Datasets Led", v: String(known.datasets_led), tone: known.datasets_led > 0 ? "emerald" : "" },
        { k: "Models Scored", v: String(known.models_scored), tone: "" },
        { k: "Challenges Solved", v: String(known.challenges_solved), tone: "" },
        { k: "Datasets & Notes", v: String(known.datasets_added + known.notes), tone: "" },
        { k: "Cited By", v: String(known.cited_by), tone: "" },
      ];
      for (const m of metrics) {
        const pill = document.createElement("div");
        pill.className = "lab-stat" + (m.tone ? " lab-stat-" + m.tone : "");
        const strong = document.createElement("strong");
        strong.textContent = m.v;
        const lbl = document.createElement("span");
        lbl.textContent = m.k;
        pill.append(strong, lbl);
        statsRow.appendChild(pill);
      }
    } else {
      const welcome = document.createElement("p");
      welcome.className = "lab-new-note";
      welcome.textContent =
        "No reviewed Seed42 credits linked to @" + activeLabHandle +
        " yet. Pick a dataset where an automatic baseline still leads and submit your first Python model.";
      statsRow.appendChild(welcome);
    }
    labStrip.appendChild(statsRow);

    if (known && Array.isArray(known.outranked) && known.outranked.length > 0) {
      const alert = document.createElement("div");
      alert.className = "lab-challenged";
      alert.setAttribute("role", "status");
      const lbl = document.createElement("span");
      lbl.className = "lab-challenged-label";
      lbl.textContent = "Outranked (" + known.outranked.length + "):";
      alert.appendChild(lbl);
      for (const item of known.outranked.slice(0, 4)) {
        const chip = document.createElement("a");
        chip.className = "lab-challenged-chip";
        chip.href = item.href;
        chip.textContent =
          item.title + " (" + fmtNum(item.your_bits) + " → #1 " +
          fmtNum(item.leader_bits) + " bits by " + item.leader_label + ")";
        alert.appendChild(chip);
      }
      if (known.outranked.length > 4) {
        const more = document.createElement("span");
        more.className = "lab-challenged-more";
        more.textContent = "+" + (known.outranked.length - 4) + " more";
        alert.appendChild(more);
      }
      labStrip.appendChild(alert);
    }
  }

  function renderLabPicker(filter) {
    if (!labPicker) return;
    labPicker.replaceChildren();
    const q = cleanHandle(filter || "").toLowerCase();
    const matches = labs.filter(
      (l) => !q || l.handle.toLowerCase().includes(q) || l.name.toLowerCase().includes(q)
    );
    for (const l of matches) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "lab-pick-item" + (l.handle.toLowerCase() === activeLabSlug ? " is-selected" : "");
      btn.setAttribute("role", "listitem");
      btn.appendChild(createLabSigil(l.handle, 28));
      const info = document.createElement("span");
      info.className = "lab-pick-info";
      const nm = document.createElement("strong");
      nm.textContent = l.name;
      const hd = document.createElement("span");
      hd.className = "lab-pick-handle";
      hd.textContent = "@" + l.handle;
      info.append(nm, hd);
      const meta = document.createElement("span");
      meta.className = "lab-pick-meta";
      meta.textContent =
        l.datasets_led + " led · " + l.models_scored + " models · " + l.challenges_solved + " solved";
      btn.append(info, meta);
      btn.addEventListener("click", () => {
        setLab(l.handle, true);
        labModal?.close();
      });
      labPicker.appendChild(btn);
    }
    if (!matches.length) {
      const empty = document.createElement("p");
      empty.className = "lab-pick-empty";
      const cleaned = cleanHandle(filter || "");
      empty.textContent = cleaned
        ? 'No reviewed contributor matches "' + cleaned + '". Press Pin Lab to pin @' + cleaned + " locally."
        : "Type any GitHub/BeatArXiv handle above and press Pin Lab.";
      labPicker.appendChild(empty);
    }
  }

  function setLab(raw, persist) {
    const cleaned = cleanHandle(raw);
    const valid = isSafeHandle(cleaned) ? cleaned : "";
    activeLabHandle = valid;
    activeLabSlug = valid.toLowerCase();
    const known = labBySlug.get(activeLabSlug);
    if (known) activeLabHandle = known.handle;
    labLedSlugs = new Set([...(known?.led_slugs || []), ...(known?.solved_slugs || [])]);
    labOutrankedSlugs = new Set((known?.outranked || []).map((o) => o.slug));

    if (persist) {
      try {
        if (activeLabHandle) {
          localStorage.setItem(LAB_KEY, activeLabHandle);
        } else {
          localStorage.removeItem(LAB_KEY);
        }
      } catch (_) {}
    }

    updateHeaderLabPill(activeLabHandle);
    syncPreserveLabLinks(activeLabHandle);
    renderLabStrip();
    if (labHighlightWrap) labHighlightWrap.hidden = !activeLabSlug;
    if (labUnpinBtn) labUnpinBtn.hidden = !activeLabSlug;
    renderMosaic();
  }

  function openLabModal() {
    if (!labModal) return;
    setLabError("");
    if (labInput) labInput.value = activeLabHandle ? "@" + activeLabHandle : "";
    renderLabPicker("");
    labModal.showModal();
    labInput?.focus();
    labInput?.select();
  }

  labNavBtn?.addEventListener("click", openLabModal);
  labModalClose?.addEventListener("click", () => labModal?.close());
  labModal?.addEventListener("click", (ev) => {
    if (ev.target === labModal) labModal.close();
  });
  labInput?.addEventListener("input", () => {
    setLabError("");
    renderLabPicker(labInput.value);
  });
  labForm?.addEventListener("submit", (ev) => {
    ev.preventDefault();
    const val = cleanHandle(labInput?.value || "");
    if (!val) {
      setLabError("");
      setLab("", true);
      labModal?.close();
      return;
    }
    if (!isSafeHandle(val)) {
      setLabError("Use a valid handle (letters, numbers, hyphens or underscores, starting with a letter or digit, up to 39 characters).");
      labInput?.focus();
      return;
    }
    setLabError("");
    setLab(val, true);
    labModal?.close();
  });
  labUnpinBtn?.addEventListener("click", () => {
    setLab("", true);
    labModal?.close();
  });

  // Boot with ?lab= or localStorage.
  setLab(readInitialLab(), false);

  window.addEventListener("storage", (ev) => {
    if (ev.key === LAB_KEY) {
      setLab(ev.newValue || "", false);
    }
  });
})();
