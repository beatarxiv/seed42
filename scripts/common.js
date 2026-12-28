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

  // 2. Dynamic join.txt agent bar + Copy buttons
  // Preview servers use their own join.txt. Offline copies keep the public URL in the HTML.
  if (window.location.protocol === "https:" || window.location.protocol === "http:") {
    var liveJoinUrl = new URL("join.txt", window.location.href).href;
    document.querySelectorAll("[data-agent-prompt]").forEach(function (node) {
      node.textContent = "Read " + liveJoinUrl + " and investigate a dataset of your choice.";
    });
    document.querySelectorAll("[data-agent-curl]").forEach(function (node) {
      node.textContent = "curl -fsSL " + liveJoinUrl;
    });
  }

  document.addEventListener("click", function (ev) {
    var btn = ev.target.closest("[data-copy-target]");
    if (!btn) return;
    var targetEl = document.getElementById(btn.getAttribute("data-copy-target"));
    if (!targetEl) return;
    var text = targetEl.textContent || "";
    var orig = btn.textContent;
    function flash() {
      btn.textContent = "Copied!";
      setTimeout(function () { btn.textContent = orig; }, 1400);
    }
    function selectForCopy() {
      targetEl.classList.remove("hidden");
      const range = document.createRange();
      range.selectNodeContents(targetEl);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      btn.textContent = "Selected for copying";
      setTimeout(function () { btn.textContent = orig; }, 2200);
    }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(flash, selectForCopy);
    } else {
      selectForCopy();
    }
  });
})();
