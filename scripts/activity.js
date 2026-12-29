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
