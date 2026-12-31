// A link from Recent work should show the individual results immediately.
function revealSolutions() {
  const item = document.getElementById(location.hash.slice(1));
  const list = item?.matches(".work-item") && item.querySelector("details");
  if (list) list.open = true;
}
revealSolutions();
window.addEventListener("hashchange", revealSolutions);

// Published results are static. Ask GitHub only for work that is still open.
(async function () {
  const feed = document.getElementById("open-pulls");
  if (!feed) return;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 6500);
  try {
    const response = await fetch("https://api.github.com/repos/beatarxiv/seed42/pulls?state=open&per_page=5", {
      credentials: "omit", referrerPolicy: "no-referrer", signal: controller.signal
    });
    if (!response.ok) return;
    const pulls = await response.json();
    if (!Array.isArray(pulls)) return;
    if (!pulls.length) {
      feed.textContent = "No open pull requests right now.";
      return;
    }
    const list = document.createElement("ul");
    for (const pr of pulls) {
      if (!Number.isSafeInteger(pr?.number) || pr.number < 1 || typeof pr.title !== "string") continue;
      const item = document.createElement("li");
      const link = document.createElement("a");
      link.href = "https://github.com/beatarxiv/seed42/pull/" + pr.number;
      link.textContent = pr.title;
      item.append(link);
      if (typeof pr.user?.login === "string") {
        const credit = document.createElement("span");
        credit.className = "work-detail";
        credit.textContent = (pr.draft ? "Draft by @" : "Submitted by @") + pr.user.login;
        item.append(credit);
      }
      list.append(item);
    }
    feed.append(list);
  } catch {
    // The link to GitHub works even if this browser cannot read its API.
  } finally {
    clearTimeout(timer);
  }
})();

// The credit index ships with the page. Search phrases stay in the browser.
(function () {
  const finder = document.querySelector(".credit-finder");
  if (!finder) return;
  const input = finder.querySelector('input[type="search"]');
  const category = finder.querySelector("select");
  const matches = finder.querySelector(".matches");
  const heading = matches.querySelector("h2");
  const all = matches.querySelector(".more-link");
  const directory = document.querySelector(".activity-layout");
  const fold = value => value.normalize("NFKC").toLowerCase();
  const rows = Array.from(finder.querySelectorAll("li[data-terms]"), row => ({
    row, terms: fold(row.dataset.terms), kind: row.dataset.kind, handle: fold(row.dataset.handle), pr: row.dataset.pr
  }));

  function pullNumber(text) {
    const short = /^(?:pr\s*#?\s*|#)([1-9]\d*)$/.exec(text);
    if (short) return short[1];
    try {
      const url = new URL(text);
      if (url.origin !== "https://github.com") return "";
      const path = /^\/beatarxiv\/seed42\/pull\/([1-9]\d*)(?:\/|$)/.exec(url.pathname);
      return path ? path[1] : "";
    } catch {
      return "";
    }
  }

  function filter() {
    const text = fold(input.value.trim());
    const active = Boolean(text || category.value);
    matches.hidden = !active;
    directory.hidden = active;
    if (!active) return;
    const pr = pullNumber(text);
    const terms = text.split(/\s+/);
    const names = terms.filter(term => term.startsWith("@"));
    const words = terms.filter(term => !term.startsWith("@"));
    let count = 0;
    let submission;
    for (const item of rows) {
      // Only a reviewed account can be found with @handle. Free-text bylines
      // still match ordinary name searches, even when they resemble a handle.
      const found = pr ? item.pr === pr :
        names.every(term => item.handle && item.handle.startsWith(term.slice(1))) &&
        words.every(term => item.terms.includes(term));
      if (pr && found && !submission) submission = item.row.querySelector(".pr-results");
      item.row.hidden = !found || Boolean(category.value && category.value !== item.kind);
      if (!item.row.hidden) count++;
    }
    heading.textContent = count + (count === 1 ? " credit" : " credits") + (pr ? " from PR #" + pr : "");
    all.hidden = !submission;
    if (submission) {
      all.href = submission.href;
      all.textContent = "Share all credits from this PR →";
    }
    matches.querySelector(".no-matches").hidden = count > 0;
  }

  // A contributor may open several citations in turn. Restore the lookup on
  // Back without putting names or search phrases into the URL or referrer.
  function remember() {
    history.replaceState({ lookup: input.value, category: category.value }, "");
  }
  function restore() {
    input.value = history.state?.lookup || "";
    category.value = history.state?.category || "";
    filter();
  }
  function clear() {
    input.value = "";
    category.value = "";
    filter();
  }
  finder.querySelector("button").addEventListener("click", () => {
    clear();
    remember();
    input.focus();
  });
  // Reveal the destination first, including when the same fragment is clicked twice.
  finder.addEventListener("click", e => {
    const link = e.target.closest("a");
    if (!link || e.ctrlKey || e.metaKey) return;
    if (link.pathname === location.pathname && link.hash) clear();
  });
  input.addEventListener("input", filter);
  category.addEventListener("change", filter);
  input.addEventListener("change", remember);
  category.addEventListener("change", remember);
  window.addEventListener("pageshow", restore);
  window.addEventListener("popstate", restore);
  finder.hidden = false;
  restore();
})();
