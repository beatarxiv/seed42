// The chart, an example and a link to every row work without scripting.
// The server has already rounded the program on each observation's grid.
(async function () {
  const figure = document.querySelector(".corrections");
  if (!figure) return;
  let rows;
  try {
    const response = await fetch(figure.querySelector(".correction-file").href);
    if (!response.ok) return;
    rows = (await response.json()).rows;
  } catch {
    return;
  }
  const slider = figure.querySelector('input[type="range"]');
  if (!Array.isArray(rows) || rows.length !== Number(slider.max) || rows.length < 2) return;
  const label = figure.querySelector(".reading-label");
  const [model, correction, reported] = figure.querySelectorAll("dd");
  const plot = figure.querySelector(".plot-area");
  const cursor = figure.querySelector(".plot-cursor");
  const [prev, next] = figure.querySelectorAll("[data-move]");
  function select(index) {
    index = Math.min(rows.length - 1, Math.max(0, index));
    const row = rows[index];
    slider.value = index + 1;
    prev.disabled = index === 0;
    next.disabled = index === rows.length - 1;
    cursor.style.left = ((index + .5) * 100 / rows.length) + "%";
    label.textContent = row ? row.label : "Value " + (index + 1) + " · withheld";
    model.textContent = row ? row.model : "—";
    reported.textContent = row ? row.reported : "—";
    correction.textContent = row ? row.correction : "—";
    slider.setAttribute("aria-valuetext", label.textContent + (row
      ? ", program " + row.model + ", correction " + correction.textContent + ", recorded " + row.reported : ""));
  }
  slider.addEventListener("input", () => select(slider.valueAsNumber - 1));
  plot.addEventListener("click", e => {
    const bounds = plot.getBoundingClientRect();
    select(Math.floor(rows.length * (e.clientX - bounds.left) / bounds.width));
  });
  for (const button of [prev, next]) {
    button.addEventListener("click", () => select(slider.valueAsNumber - 1 + Number(button.dataset.move)));
  }
  figure.querySelector("button[data-largest]").addEventListener("click", () => select(Number(figure.dataset.largest)));
  select(Number(figure.dataset.first));
  slider.hidden = cursor.hidden = figure.querySelector(".plot-controls").hidden = false;
  plot.classList.add("selectable");
})();
