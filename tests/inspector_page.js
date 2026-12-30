// A small stand-in for the browser. It runs the page script on every certificate and
// reports any assignment to innerHTML that contains the planted tag.
const [source, data] = JSON.parse(require("fs").readFileSync(0, "utf8"));
const found = [], handlers = {}, cache = {};
function node(id) {
  return new Proxy({
    id, value: "42", style: {}, dataset: {}, textContent: id === "certs-data" ? data : "",
    classList: { add() {}, remove() {}, toggle() {} }, append() {}, appendChild: x => x,
    replaceChildren() {}, setAttribute() {}, querySelectorAll: () => [], querySelector: () => node("child"),
    insertRow: () => node("tr"), insertCell: () => node("td"),
    addEventListener(type, fn) { handlers[id + ":" + type] = fn; },
  }, { set(o, k, v) { if (k === "innerHTML" && String(v).includes("<img")) found.push(id); o[k] = v; return true; } });
}
const wanted = /^(certs-data|cert-tabs|insp-|demo-)/;
const document = { getElementById: id => wanted.test(id) ? (cache[id] ||= node(id)) : null,
  createElement: node, createElementNS: (ns, tag) => node(tag), querySelectorAll: () => [],
  querySelector: () => null, addEventListener() {}, body: node("body"), documentElement: node("html") };
const location = { href: "https://example.org/inspector.html", search: "" };
const window = { location, addEventListener() {}, matchMedia: () => ({}), history: { replaceState() {} } };
new Function("document", "window", "location", "history", source)(document, window, location, window.history);
JSON.parse(data).forEach((cert, i) =>
  handlers["cert-tabs:click"]({ target: { closest: () => ({ getAttribute: () => String(i) }) } }));
console.log(JSON.stringify({ clicked: JSON.parse(data).length, found }));
