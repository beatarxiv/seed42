// A small stand-in for the browser. It runs the page script on every certificate,
// reports any assignment to innerHTML that contains the planted tag, and captures
// the text badges rendered into #insp-badges on each tab switch.
const [source, data] = JSON.parse(require("fs").readFileSync(0, "utf8"));
const found = [], handlers = {}, cache = {};
function textOf(child) {
  if (typeof child === "string") return child;
  if (child && typeof child.textContent === "string") return child.textContent;
  return "";
}
function node(id) {
  const state = {
    id, value: "42", style: {}, dataset: {}, textContent: id === "certs-data" ? data : "",
    children: [],
    classList: { add() {}, remove() {}, toggle() {} }, append() {}, appendChild: x => x,
    replaceChildren(...items) {
      state.children = items;
      state.textContent = items.map(textOf).join("");
    },
    setAttribute() {}, querySelectorAll: () => [], querySelector: () => node("child"),
    insertRow: () => node("tr"), insertCell: () => node("td"),
    addEventListener(type, fn) { handlers[id + ":" + type] = fn; },
  };
  return new Proxy(state, {
    set(o, k, v) { if (k === "innerHTML" && String(v).includes("<img")) found.push(id); o[k] = v; return true; },
  });
}
const wanted = /^(certs-data|cert-tabs|insp-|demo-)/;
const document = { getElementById: id => wanted.test(id) ? (cache[id] ||= node(id)) : null,
  createElement: node, createElementNS: (ns, tag) => node(tag), querySelectorAll: () => [],
  querySelector: () => null, addEventListener() {}, body: node("body"), documentElement: node("html") };
const location = { href: "https://example.org/inspector.html", search: "" };
const window = { location, addEventListener() {}, matchMedia: () => ({}), history: { replaceState() {} } };
new Function("document", "window", "location", "history", source)(document, window, location, window.history);
const badges = [];
JSON.parse(data).forEach((cert, i) => {
  handlers["cert-tabs:click"]({ target: { closest: () => ({ getAttribute: () => String(i) }) } });
  badges.push((cache["insp-badges"]?.children || [])
    .filter(item => typeof item !== "string")
    .map(item => ({ className: item.className || "", text: item.textContent || "" })));
});
console.log(JSON.stringify({ clicked: JSON.parse(data).length, found, badges }));
