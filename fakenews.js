(async () => {
const $ = id => document.getElementById(id);
const box = $("news"), btn = $("detect"), status = $("status");
const out = $("out"), verdict = $("verdict"), why = $("why");
let M, terms;

try {
  const r = await fetch("models/fakenews.json");
  if (!r.ok) throw new Error("HTTP " + r.status);
  M = await r.json();
  terms = new Map(Object.entries(M.terms));
  status.textContent = "Model ready.";
  btn.disabled = false;
} catch (e) {
  status.textContent = "Couldn’t load the model: " + e.message;
}

const stop = () => new Set(M.stop_words);

function tokenize(text) {
  const t = M.lowercase ? text.toLowerCase() : text;
  const words = t.match(/[\p{L}\p{N}_]{2,}/gu) || [];   // same as sklearn's \b\w\w+\b
  const sw = stop();
  return words.filter(w => !sw.has(w));
}

function ngrams(tokens) {
  const [lo, hi] = M.ngram_range, res = [];
  for (let n = lo; n <= hi; n++)
    for (let i = 0; i + n <= tokens.length; i++) res.push(tokens.slice(i, i + n).join(" "));
  return res;
}

function analyze(text) {
  const counts = new Map();
  for (const g of ngrams(tokenize(text))) if (terms.has(g)) counts.set(g, (counts.get(g) || 0) + 1);
  if (!counts.size) return null;

  const feats = [];
  let sq = 0;
  for (const [g, c] of counts) {
    const [idf, coef] = terms.get(g);
    const tf = M.sublinear_tf ? 1 + Math.log(c) : c;
    const w = M.use_idf ? tf * idf : tf;
    feats.push({ g, w, coef });
    sq += w * w;
  }
  const norm = M.norm === "l2" ? Math.sqrt(sq) : 1;
  let score = M.intercept;
  for (const f of feats) { f.v = (f.w / norm) * f.coef; score += f.v; }
  return { score, feats };
}

function list(items) {
  return items.length ? items.map(f => f.g).join(", ") : "none";
}

function run() {
  const text = box.value.trim();
  out.hidden = false;
  why.textContent = "";
  verdict.className = "";
  if (!text) { verdict.textContent = "Please enter some text to analyze."; return; }

  const r = analyze(text);
  if (!r) { verdict.textContent = "The model doesn’t recognise enough words in this text. Try a longer article."; return; }

  const real = r.score > 0;
  let label = real ? "This article appears to be REAL." : "This article is likely FAKE.";
  if (M.model === "logreg") {
    const p = 1 / (1 + Math.exp(-r.score));
    label += ` (${((real ? p : 1 - p) * 100).toFixed(1)}% confidence)`;
  }
  verdict.textContent = label;
  verdict.className = real ? "ok" : "bad";

  const sorted = [...r.feats].sort((a, b) => a.v - b.v);
  const fake = sorted.filter(f => f.v < 0).slice(0, 6);
  const real_ = sorted.filter(f => f.v > 0).reverse().slice(0, 6);
  why.innerHTML = `<p class="note"><b>Words pushing toward fake:</b> ${list(fake).replace(/[&<>]/g, "")}</p>
                   <p class="note"><b>Words pushing toward real:</b> ${list(real_).replace(/[&<>]/g, "")}</p>`;
}

btn.addEventListener("click", run);
$("clear").addEventListener("click", () => { box.value = ""; out.hidden = true; box.focus(); });
})();