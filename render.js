const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));

function ytId(url){
  const m = url.match(/(?:youtu\.be\/|v=|embed\/|shorts\/)([\w-]{11})/);
  return m ? m[1] : null;
}

const renderers = {
  projects: p => {
  const href = p.page || p.url;
  return `<a class="card" href="${esc(href)}" target="_blank" rel="noopener">
    <h3>${esc(p.title)}</h3><p>${esc(p.text)}</p>
    <div class="tags">${p.tags.map(t => `<span>${esc(t)}</span>`).join("")}</div>
  </a>`;
},

  certs: c => {
    const link = c.file ? encodeURI(c.file) : c.url;
    const title = link
      ? `<a href="${esc(link)}" target="_blank" rel="noopener">${esc(c.name)}</a>`
      : `<span style="color:var(--ink);font-weight:500">${esc(c.name)}</span>`;
    return `<li>${title}<span>${esc(c.org)}, ${esc(c.year)}</span></li>`;
  },

  videos: v => {
    const id = ytId(v.url);
    const thumb = id
      ? `<img class="thumb" src="https://img.youtube.com/vi/${id}/hqdefault.jpg" alt="Thumbnail for ${esc(v.title)}" loading="lazy">`
      : `<div class="thumb" aria-hidden="true">▶</div>`;
    return `<a class="card" href="${esc(v.url)}" target="_blank" rel="noopener">${thumb}<h3>${esc(v.title)}</h3><p>${esc(v.text)}</p></a>`;
  }
};

/* list: the data array, key: which renderer, targetId: element to fill,
   limit: how many to show (omit to show all), moreUrl: page for "See more" */
function render(list, key, targetId, limit, moreUrl){
  const el = document.getElementById(targetId);
  const items = limit ? list.slice(0, limit) : list;
  el.innerHTML = items.map(renderers[key]).join("");

  if (limit && list.length > limit) {
    const a = document.createElement("a");
    a.className = "more";
    a.href = moreUrl;
    a.textContent = `See all ${list.length}`;
    el.insertAdjacentElement("afterend", a);
  }
}