/* Prompts are a separate, unselectable gutter: copied code stays runnable. */
document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll("div.highlight-python, div.highlight-python3, div.highlight-pycon, div.highlight-default").forEach((block) => {
    const pre = block.querySelector(".highlight pre");
    if (!pre || block.querySelector(".linenos")) return;
    if (pre.querySelector(".gp")) {
      const toolbar = document.createElement("div");
      toolbar.className = "xh-code-toolbar";
      const button = document.createElement("button");
      button.type = "button";
      button.className = "xh-prompt-toggle";
      button.textContent = ">>>";
      button.setAttribute("aria-pressed", "true");
      button.setAttribute("title", button.getAttribute("aria-pressed") === "true" ? "Hide Python prompts" : "Show Python prompts");
      button.setAttribute("aria-label", "Hide Python prompts");
      button.addEventListener("click", () => {
        const hidden = block.classList.toggle("xh-native-prompts-hidden");
        button.setAttribute("aria-pressed", String(!hidden));
        button.setAttribute("title", button.getAttribute("aria-pressed") === "true" ? "Hide Python prompts" : "Show Python prompts");
      button.setAttribute("aria-label", `${hidden ? "Show" : "Hide"} Python prompts`);
        button.textContent = ">>>";
      });
      toolbar.append(button);
      block.prepend(toolbar);
      return;
    }
    // Default-language blocks are only enhanced when Sphinx identified Python.
    if (block.classList.contains("highlight-default") && !pre.querySelector(".kn, .k, .nb")) return;
    block.classList.add("xh-code-prompts", "xh-prompts-visible");
    const toolbar = document.createElement("div");
    toolbar.className = "xh-code-toolbar";
    const button = document.createElement("button");
    button.type = "button";
    button.className = "xh-prompt-toggle";
    button.textContent = ">>>";
    button.setAttribute("aria-pressed", "true");
    button.setAttribute("title", button.getAttribute("aria-pressed") === "true" ? "Hide Python prompts" : "Show Python prompts");
      button.setAttribute("aria-label", "Hide Python prompts");
    const gutter = document.createElement("div");
    gutter.className = "xh-prompt-gutter";
    gutter.setAttribute("aria-hidden", "true");
    const lines = pre.textContent.replace(/\n$/, "").split("\n");
    gutter.textContent = lines.map((line) => !line.trim() ? "" : /^\s/.test(line) ? "..." : ">>>").join("\n");
    const style = getComputedStyle(pre);
    gutter.style.fontSize = style.fontSize;
    gutter.style.lineHeight = style.lineHeight;
    gutter.style.paddingTop = style.paddingTop;
    pre.parentElement.append(gutter);
    button.addEventListener("click", () => {
      const visible = block.classList.toggle("xh-prompts-visible");
      button.setAttribute("aria-pressed", String(visible));
      button.setAttribute("title", button.getAttribute("aria-pressed") === "true" ? "Hide Python prompts" : "Show Python prompts");
      button.setAttribute("aria-label", `${visible ? "Hide" : "Show"} Python prompts`);
      button.textContent = ">>>";
    });
    toolbar.append(button);
    block.prepend(toolbar);
  });
});
