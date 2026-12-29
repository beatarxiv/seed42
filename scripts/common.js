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

  // Copy the text shown in the invitation, including its public URL.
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
      feedback("Selected for copying");
    }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(function () { feedback("Copied!"); }, selectForCopy);
    } else {
      selectForCopy();
    }
  });
})();
