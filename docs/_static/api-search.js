/* Filter the Sphinx-generated inventory; source summaries remain authoritative. */
document.addEventListener("DOMContentLoaded", () => {
  const root = document.querySelector(".xtft-api-index");
  if (!root) return;
  const tools = root.querySelector(".xtft-api-tools");
  const search = root.querySelector("#xtft-api-search");
  const category = root.querySelector("#xtft-api-category");
  const status = root.querySelector(".xtft-api-results");
  const empty = root.querySelector(".xtft-api-empty");
  const groups = [...root.querySelectorAll(":scope > section")].map((section) => {
    const table = section.querySelector("table.autosummary");
    if (!table) return null;
    const title = section.querySelector("h2").childNodes[0].textContent.trim();
    const option = document.createElement("option");
    option.value = section.id;
    option.textContent = title;
    category.append(option);
    const head = table.createTHead();
    const header = head.insertRow();
    ["Object", "Description"].forEach((label) => {
      const cell = document.createElement("th");
      cell.scope = "col";
      cell.textContent = label;
      header.append(cell);
    });
    table.setAttribute("aria-label", `${title} API entries`);
    const rows = [...table.tBodies[0].rows].map((row) => ({
      element: row,
      text: `${title} ${row.textContent} ${row.querySelector('a')?.title || ''}`.normalize("NFKC").toLowerCase()
    }));
    const count = document.createElement("span");
    count.className = "xtft-api-group-count";
    section.querySelector("h2").append(count);
    return { section, rows, count };
  }).filter(Boolean);
  const total = groups.reduce((sum, group) => sum + group.rows.length, 0);
  const update = () => {
    const words = search.value.normalize("NFKC").toLowerCase().trim().split(/\s+/).filter(Boolean);
    let found = 0;
    groups.forEach(({ section, rows, count }) => {
      let visible = 0;
      rows.forEach(({ element, text }) => {
        const matches = (!category.value || category.value === section.id) && words.every((word) => text.includes(word));
        element.hidden = !matches;
        if (matches) visible++;
      });
      section.hidden = visible === 0;
      count.textContent = String(visible);
      found += visible;
    });
    status.textContent = `${found} of ${total} API entries`;
    empty.hidden = found !== 0;
  };
  const reset = () => { search.value = ""; category.value = ""; update(); search.focus(); };
  search.addEventListener("input", update);
  search.addEventListener("keydown", (event) => { if (event.key === "Escape") { event.preventDefault(); reset(); } });
  category.addEventListener("change", update);
  root.querySelector(".xtft-api-clear").addEventListener("click", reset);
  root.querySelector(".xtft-api-reset").addEventListener("click", reset);
  tools.hidden = false;
  update();
});
