// A small Markdown renderer for model answers. It never parses text as HTML: every node is created with
// createElement and filled with textContent, so model output can format itself but cannot inject markup.
// Links are shown as text (no clickable href from model output). Supports: headings, paragraphs, fenced code
// with a copy button, inline code, bold, italic, strike, block quotes, ordered/unordered lists (one nesting
// level by indent), tables, horizontal rules.
"use strict";

window.MD = (() => {
  const make = (tag, cls, text) => {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  };

  // ---------------------------------------------------------------- inline
  const INLINE = /(`+)([^`]+?)\1|\*\*(.+?)\*\*|__(.+?)__|~~(.+?)~~|\*([^*\s][^*]*?)\*|\[([^\]]+)\]\(([^)\s]+)\)|(https?:\/\/[^\s<>()]+)/g;

  function inline(parent, text) {
    // A fresh regex per call: nested calls (bold inside a line) must not share lastIndex with the caller.
    const re = new RegExp(INLINE.source, "g");
    let last = 0;
    let m;
    while ((m = re.exec(text)) !== null) {
      if (m.index > last) parent.append(document.createTextNode(text.slice(last, m.index)));
      if (m[2] !== undefined) parent.append(make("code", "", m[2]));
      else if (m[3] !== undefined || m[4] !== undefined) { const b = make("strong"); inline(b, m[3] ?? m[4]); parent.append(b); }
      else if (m[5] !== undefined) { const s = make("s"); inline(s, m[5]); parent.append(s); }
      else if (m[6] !== undefined) { const i = make("em"); inline(i, m[6]); parent.append(i); }
      else if (m[7] !== undefined) { parent.append(document.createTextNode(m[7] + " ")); parent.append(make("span", "url", "(" + m[8] + ")")); }
      else if (m[9] !== undefined) parent.append(make("span", "url", m[9]));
      last = m.index + m[0].length;
      if (m[0].length === 0) re.lastIndex += 1;
    }
    if (last < text.length) parent.append(document.createTextNode(text.slice(last)));
  }

  // ---------------------------------------------------------------- blocks
  const isTableSep = (line) => /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(line);
  const cells = (line) => line.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
  const LIST = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/;

  function codeBlock(lang, lines) {
    const box = make("div", "codeblock");
    const bar = make("div", "cb-bar");
    bar.append(make("span", "", lang || "text"));
    const copy = make("button", "", "Copy");
    copy.type = "button";
    const code = lines.join("\n");
    copy.addEventListener("click", () => {
      navigator.clipboard?.writeText(code).then(() => { copy.textContent = "Copied"; setTimeout(() => { copy.textContent = "Copy"; }, 1200); });
    });
    bar.append(copy);
    const pre = make("pre");
    pre.append(make("code", "", code));
    box.append(bar, pre);
    return box;
  }

  function list(lines, start) {
    const first = lines[start].match(LIST);
    const ordered = /\d/.test(first[2]);
    const indent = first[1].length;
    const root = make(ordered ? "ol" : "ul");
    if (ordered) root.start = parseInt(first[2], 10) || 1;
    let i = start;
    let item = null;
    while (i < lines.length) {
      const m = lines[i].match(LIST);
      if (m && m[1].length === indent && /\d/.test(m[2]) === ordered) {
        item = make("li");
        inline(item, m[3]);
        root.append(item);
        i += 1;
      } else if (m && m[1].length > indent && item) {
        const [sub, next] = list(lines, i);
        item.append(sub);
        i = next;
      } else if (!m && item && lines[i].trim() && /^\s{2,}/.test(lines[i])) {
        item.append(document.createTextNode(" "));
        inline(item, lines[i].trim());
        i += 1;
      } else break;
    }
    return [root, i];
  }

  function render(text) {
    const root = make("div", "md");
    const lines = String(text || "").replace(/\r\n?/g, "\n").split("\n");
    let i = 0;
    let para = [];
    const flush = () => {
      if (!para.length) return;
      const p = make("p");
      para.forEach((line, k) => { if (k) p.append(make("br")); inline(p, line); });
      root.append(p);
      para = [];
    };
    while (i < lines.length) {
      const line = lines[i];
      const fence = line.match(/^\s*(```+|~~~+)\s*([\w+#.-]*)\s*$/);
      if (fence) {
        flush();
        const body = [];
        i += 1;
        while (i < lines.length && !lines[i].trim().startsWith(fence[1])) { body.push(lines[i]); i += 1; }
        root.append(codeBlock(fence[2], body));
        i += 1;
        continue;
      }
      if (!line.trim()) { flush(); i += 1; continue; }
      const heading = line.match(/^(#{1,6})\s+(.*?)\s*#*\s*$/);
      if (heading) {
        flush();
        const h = make("h" + Math.min(4, heading[1].length));
        inline(h, heading[2]);
        root.append(h);
        i += 1;
        continue;
      }
      if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) { flush(); root.append(make("hr")); i += 1; continue; }
      if (/^\s*>/.test(line)) {
        flush();
        const quote = [];
        while (i < lines.length && /^\s*>/.test(lines[i])) { quote.push(lines[i].replace(/^\s*>\s?/, "")); i += 1; }
        const bq = make("blockquote");
        bq.append(...render(quote.join("\n")).childNodes);
        root.append(bq);
        continue;
      }
      if (line.includes("|") && i + 1 < lines.length && isTableSep(lines[i + 1])) {
        flush();
        const table = make("table");
        const thead = make("thead");
        const tr = make("tr");
        cells(line).forEach((c) => { const th = make("th"); inline(th, c); tr.append(th); });
        thead.append(tr);
        table.append(thead);
        const tbody = make("tbody");
        i += 2;
        while (i < lines.length && lines[i].includes("|") && lines[i].trim()) {
          const row = make("tr");
          cells(lines[i]).forEach((c) => { const td = make("td"); inline(td, c); row.append(td); });
          tbody.append(row);
          i += 1;
        }
        table.append(tbody);
        root.append(table);
        continue;
      }
      if (LIST.test(line)) {
        flush();
        const [node, next] = list(lines, i);
        root.append(node);
        i = next;
        continue;
      }
      para.push(line);
      i += 1;
    }
    flush();
    return root;
  }

  return { render };
})();
