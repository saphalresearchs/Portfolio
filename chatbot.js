(async () => {
/* ---------- Settings ---------- */
const DATA_URL = "data/personal_qa.txt";
const CHAT_API_URL = "";   // optional: your own LLM backend (see notes), leave empty for now
const DOB = new Date(2002, 11, 27);   // keeps the "How old are you?" answer current

/* ---------- Page elements ---------- */
const $ = id => document.getElementById(id);
const log = $("log"), chatForm = $("chatForm"), chatQ = $("chatQ");

/* ---------- Text processing ---------- */
const STOP = new Set(("a an the is are was were am be been do does did you your yours i me my we our to of in on at for and or " +
  "with about what which who whom how when where why can could would should please tell it its this that there any have has had " +
  "if so as by from he his him saphal saphalya know use most many much").split(" "));

const SYN = {
  job:"work", jobs:"work", employer:"work", employment:"work", career:"work", company:"work", experience:"work",
  occupation:"work", profession:"work", position:"work",
  mail:"email", gmail:"email", reach:"contact", whatsapp:"contact",
  call:"phone", number:"phone", mobile:"phone", cell:"phone",
  reside:"live", located:"live", location:"live", address:"live", city:"live", home:"live", based:"live",
  degree:"education", qualification:"education", qualifications:"education",
  birth:"born", birthday:"born", dob:"born", old:"age",
  expertise:"skill", skills:"skill", strengths:"skill",
  built:"project", made:"project", portfolio:"project",
  brother:"sibling", sister:"sibling", siblings:"sibling",
  single:"married", wife:"married", girlfriend:"married", relationship:"married",
  kids:"children", child:"children",
  certification:"certificate", certifications:"certificate", certificates:"certificate", courses:"certificate", course:"certificate",
  ngo:"nonprofit", volunteer:"nonprofit", volunteering:"nonprofit", charity:"nonprofit", csitan:"nonprofit",
  now:"currently", country:"nationality", citizen:"nationality"
};

function stem(w) {
  if (w.length > 4 && w.endsWith("ies")) return w.slice(0, -3) + "y";
  if (w.length > 4 && w.endsWith("ing")) return w.slice(0, -3);
  if (w.length > 4 && w.endsWith("ed")) return w.slice(0, -2);
  if (w.length > 3 && w.endsWith("s") && !w.endsWith("ss")) return w.slice(0, -1);
  return w;
}
function tokens(text) {
  const t = text.toLowerCase()
    .replace(/non[-\s]?profit/g, "nonprofit")
    .replace(/fine[-\s]?tuning/g, "finetuning")
    .replace(/\bwhere are you from\b/g, "born nationality live")
    .replace(/[’']s\b/g, "");
  return (t.match(/[a-z0-9]+/g) || [])
    .map(w => SYN[w] || w)
    .filter(w => w.length > 1 && !STOP.has(w))
    .map(stem);
}

/* ---------- Load and index the dataset ---------- */
function parse(txt) {
  const out = []; let cur = null;
  for (const raw of txt.split(/\r?\n/)) {
    const l = raw.trim();
    if (l.startsWith("### ")) { if (cur) cur.a += (cur.a ? " " : "") + l.slice(4).trim(); }
    else if (l.startsWith("## ")) { cur = { q: l.slice(3).trim(), a: "" }; out.push(cur); }
    else if (l && cur && cur.a) cur.a += " " + l;
  }
  return out.filter(i => i.q && i.a);
}

let items = [], docs = [], df = new Map(), avgLen = 1;
const K1 = 1.4, B = 0.6;

const ready = (async () => {
  try {
    const r = await fetch(DATA_URL);
    if (!r.ok) throw new Error("HTTP " + r.status);
    items = parse(await r.text());
    const age = Math.floor((Date.now() - DOB) / 31557600000);
    items.forEach(i => { if (/how old are you/i.test(i.q)) i.a = `I am ${age} years old.`; });

    docs = items.map(i => {
      const toks = tokens(i.q + " " + i.q + " " + i.a);   // question counted twice = more weight
      const tf = new Map();
      toks.forEach(t => tf.set(t, (tf.get(t) || 0) + 1));
      return { tf, len: toks.length };
    });
    avgLen = docs.reduce((s, d) => s + d.len, 0) / docs.length;
    docs.forEach(d => d.tf.forEach((_, t) => df.set(t, (df.get(t) || 0) + 1)));
    return true;
  } catch (e) {
    console.error(e);
    return false;
  }
})();

/* ---------- Retrieval (BM25) ---------- */
const idf = t => Math.log(1 + (docs.length - df.get(t) + 0.5) / (df.get(t) + 0.5));

function search(q) {
  const qt = [...new Set(tokens(q))];
  const known = qt.filter(t => df.has(t));
  const coverage = qt.length ? known.length / qt.length : 0;
  const hits = docs.map((d, i) => {
    let s = 0;
    for (const t of known) {
      const f = d.tf.get(t) || 0;
      if (f) s += idf(t) * f * (K1 + 1) / (f + K1 * (1 - B + B * d.len / avgLen));
    }
    return { i, s };
  }).filter(h => h.s > 0).sort((a, b) => b.s - a.s);
  return { hits, coverage };
}

const byQ = re => items.find(i => re.test(i.q));
const sample = () => [/top technical skills/i, /projects have you built/i, /best way and best time/i]
  .map(re => byQ(re)?.q).filter(Boolean);

/* ---------- Decide on a reply ---------- */
async function reply(q) {
  const low = q.toLowerCase().trim();
  if (/^(hi|hello|hey|namaste|good (morning|afternoon|evening))\b/.test(low))
    return { text: "Hello! Ask me about my education, skills, work experience, projects or how to contact me.", chips: sample() };
  if (/\bthank/.test(low)) return { text: "You’re welcome! Ask me anything else about my background." };
  if (/yourself|who are you|introduce/.test(low)) {
    const parts = [/full name/i, /highest level of education/i, /top technical skills/i, /deepest expertise/i]
      .map(re => byQ(re)?.a).filter(Boolean);
    if (parts.length) return { text: parts.join(" "), chips: sample() };
  }

  const { hits, coverage } = search(q);
  if (!hits.length || coverage < 0.6)
    return { text: "I don’t have an answer for that yet. Try asking about my education, skills, work experience, projects or contact details.", chips: sample() };

  const related = hits.slice(1, 4).filter(h => h.s >= hits[0].s * 0.4).map(h => items[h.i].q);

  if (CHAT_API_URL) {
    try {
      const r = await fetch(CHAT_API_URL, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q, context: hits.slice(0, 3).map(h => items[h.i]) })
      });
      if (r.ok) { const j = await r.json(); if (j.answer) return { text: j.answer, chips: related }; }
    } catch (e) { console.warn("LLM backend unavailable, using local answer"); }
  }
  return { text: items[hits[0].i].a, chips: related };
}

/* ---------- Chat UI ---------- */
function addMsg(text, who) {
  const d = document.createElement("div");
  d.className = "msg " + who; d.textContent = text;
  log.appendChild(d); log.scrollTop = log.scrollHeight;
  return d;
}
function addChips(div, qs) {
  if (!qs || !qs.length) return;
  const w = document.createElement("div"); w.className = "chips";
  qs.forEach(q => {
    const b = document.createElement("button");
    b.type = "button"; b.className = "chip"; b.textContent = q;
    b.addEventListener("click", () => ask(q));
    w.appendChild(b);
  });
  div.appendChild(w);
}

async function ask(q) {
  q = q.trim(); if (!q) return;
  addMsg(q, "user");
  const wait = addMsg("Thinking…", "bot");
  if (!(await ready)) {
    wait.textContent = "I couldn’t load my data. Check that data/personal_qa.txt exists and the site is opened through a web server.";
    return;
  }
  const r = await reply(q);
  wait.textContent = r.text;
  addChips(wait, r.chips);
  log.scrollTop = log.scrollHeight;
}

addMsg("Hi! I’m Saphalya’s portfolio assistant. Ask me about his background, skills, projects or how to contact him.", "bot");

chatForm.addEventListener("submit", e => { e.preventDefault(); ask(chatQ.value); chatQ.value = ""; });

const heroAsk = $("heroAsk");
if (heroAsk) heroAsk.addEventListener("submit", e => {
  e.preventDefault();
  const i = $("heroQ"), q = i.value; i.value = "";
  $("chat").scrollIntoView(); ask(q);
});
document.querySelectorAll("[data-q]").forEach(b => b.addEventListener("click", () => {
  $("chat").scrollIntoView(); ask(b.dataset.q);
}));
})();