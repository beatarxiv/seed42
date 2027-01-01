(function () {
  // 1. Theme toggle (persisted in localStorage)
  var THEME_KEY = "seed42-theme";
  var themeBtn = document.getElementById("theme-toggle");
  function isDarkTheme() {
    var cur = document.documentElement.getAttribute("data-theme");
    return cur ? cur === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
  }
  function syncThemeBtn() {
    if (!themeBtn) return;
    var dark = isDarkTheme();
    themeBtn.setAttribute("aria-pressed", String(dark));
    themeBtn.setAttribute("title", dark ? "Switch to light theme" : "Switch to dark theme");
  }
  if (themeBtn) {
    themeBtn.hidden = false;
    syncThemeBtn();
    themeBtn.addEventListener("click", function () {
      var next = isDarkTheme() ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      try {
        localStorage.setItem(THEME_KEY, next);
      } catch (e) {}
      syncThemeBtn();
    });
    window.addEventListener("storage", function (ev) {
      if (ev.key !== THEME_KEY) return;
      if (ev.newValue === "light" || ev.newValue === "dark") {
        document.documentElement.setAttribute("data-theme", ev.newValue);
      } else {
        document.documentElement.removeAttribute("data-theme");
      }
      syncThemeBtn();
    });
  }

  // Local reviews can try a draft with an agent before its public URL exists.
  const local = ["127.0.0.1", "localhost", "[::1]"].includes(location.hostname);
  if (local) {
    // Keep the public address copyable. Test prompts against this checkout's scorer.
    document.querySelectorAll(".agent-invite").forEach(invite => {
      const address = invite.querySelector("code").textContent;
      const prompt = invite.querySelector("details p");
      const origin = new URL(address).origin;
      prompt.textContent = prompt.textContent.replaceAll(origin, location.origin);
      const promptBtn = invite.querySelector('[data-copy-target$="-prompt"]');
      const urlBtn = invite.querySelector('[data-copy-target$="-url"]');
      if (promptBtn) promptBtn.textContent = "Copy local prompt";
      if (urlBtn) urlBtn.textContent = "Copy public URL";
    });
  }
  const permalink = document.getElementById("public-link");
  if (local && permalink) {
    const source = new URL(".", permalink.textContent).href;
    const preview = new URL(".", location.href).href;
    for (const id of ["public-link", "writing-prompt"]) {
      const text = document.getElementById(id);
      text.textContent = text.textContent.replaceAll(source, preview);
    }
    document.querySelector('[data-copy-target="public-link"]').textContent = "Copy local link";
  }

  // Copy the displayed text, with a selectable fallback when clipboard access fails.
  document.querySelectorAll(".invite-actions").forEach(function (row) {
    row.hidden = false;
  });

  document.addEventListener("click", function (ev) {
    var btn = ev.target.closest("[data-copy-target]");
    if (!btn) return;
    var targetEl = document.getElementById(btn.getAttribute("data-copy-target"));
    if (!targetEl) return;
    var text = targetEl.textContent || "";
    function feedback(message) {
      if (!btn.dataset.label) btn.dataset.label = btn.textContent;
      btn.textContent = message;
      setTimeout(function () { btn.textContent = btn.dataset.label; }, 1800);
    }
    function selectForCopy() {
      targetEl.classList.remove("hidden");
      const details = targetEl.closest("details");
      if (details) details.open = true;
      const range = document.createRange();
      range.selectNodeContents(targetEl);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      feedback("Text selected");
      // The citation may be inside a disclosure well below its copy button.
      targetEl.scrollIntoView({ block: "nearest", inline: "nearest", behavior: "instant" });
    }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(function () { feedback("Copied!"); }, selectForCopy);
    } else {
      selectForCopy();
    }
  });
})();

// All public results remain visible without scripts. Searches stay on the page.
(function () {
  const search = document.querySelector("#find-work input");
  if (!search) return;
  const table = document.querySelector("#leaderboards table");
  const body = table.tBodies[0];
  const rows = Array.from(body.rows);
  const noResults = document.querySelector(".empty-board");
  function filter() {
    const query = search.value.trim().normalize().toLowerCase().split(/\s+/);
    let count = 0;
    for (const row of rows) {
      const names = row.dataset.names.normalize().toLowerCase();
      row.hidden = !query.every(word => names.includes(word));
      if (!row.hidden) count++;
    }
    noResults.hidden = count !== 0;
  }
  search.parentElement.hidden = false;
  search.addEventListener("input", filter);
  window.addEventListener("pageshow", filter);
  const headings = Array.from(table.tHead.rows[0].cells).slice(1);
  const ranking = document.querySelector("#sort-work select");
  function sort(index, ascending) {
    headings.forEach(cell => cell.removeAttribute("aria-sort"));
    headings[index].setAttribute("aria-sort", ascending ? "ascending" : "descending");
    ranking.selectedIndex = index;
    for (const row of rows) {
      const cell = row.cells[index + 1];
      const rank = row.querySelector(".category-rank");
      rank.textContent = cell.dataset.rank ? "#" + cell.dataset.rank : "";
      rank.title = "Rank by " + cell.dataset.label.toLowerCase();
    }
    const value = row => Number(row.cells[index + 1].dataset.count);
    const ordered = rows.slice().sort((a, b) => (ascending ? 1 : -1) * (value(a) - value(b)));
    body.append(...ordered);
  }
  headings.forEach((heading, i) => {
    ranking.add(new Option(heading.textContent));
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = heading.textContent;
    heading.replaceChildren(button);
    if (i === 0) heading.setAttribute("aria-sort", "descending");
    button.addEventListener("click", () => sort(i, heading.getAttribute("aria-sort") === "descending"));
  });
  ranking.addEventListener("change", () => sort(ranking.selectedIndex, false));
  ranking.parentElement.hidden = false;
})();
