document.addEventListener("DOMContentLoaded", () => {
  const button = document.querySelector(".xh-animation-toggle");
  if (!button) return;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  let paused = reduced.matches;
  const update = () => {
    document.documentElement.classList.toggle("xh-animations-paused", paused);
    button.setAttribute("aria-pressed", String(paused));
    button.textContent = paused ? "Resume animations" : "Pause animations";
  };
  button.addEventListener("click", () => { paused = !paused; update(); });
  reduced.addEventListener("change", () => { paused = reduced.matches; update(); });
  update();
});

/* Homepage entrances: reveal once, preserve reading order and normal scrolling. */
document.addEventListener("DOMContentLoaded", () => {
  if (!document.querySelector(".xh-hero") || !("IntersectionObserver" in window)) return;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  if (reduced.matches) return;
  const selectors = [
    ".xh-hero-text > *", ".xh-hero-art", ".xh-workflow-label",
    ".xh-flow > a", ".xh-document-title > section > h2",
    ".xh-document-title > section > p", ".xh-motion-card",
    ".xh-features .sd-col", ".xh-gallery-card", ".xh-next > a", ".xh-footnote"
  ];
  const items = [...document.querySelectorAll(selectors.join(","))];
  const reveal = (element) => {
    element.classList.add("xh-revealed");
    observer.unobserve(element);
  };
  const observer = new IntersectionObserver((entries) => {
    entries.forEach((entry) => { if (entry.isIntersecting) reveal(entry.target); });
  }, { threshold: 0.06, rootMargin: "0px 0px -20px 0px" });
  items.forEach((element) => {
    // Small groups cascade left to right, without delaying the whole page.
    const siblings = [...element.parentElement.children].filter((child) => items.includes(child));
    const delay = Math.min(siblings.indexOf(element) % 4, 3) * 75;
    element.style.setProperty("--xh-reveal-delay", `${delay}ms`);
    element.classList.add("xh-reveal");
    observer.observe(element);
  });
  // Keyboard navigation and in-page links reveal their destination immediately.
  document.addEventListener("focusin", (event) => {
    const element = event.target.closest(".xh-reveal");
    if (element) reveal(element);
  });
  const revealAnchor = () => {
    const target = document.getElementById(decodeURIComponent(location.hash.slice(1)));
    if (!target) return;
    items.filter((item) => target.contains(item) || item.contains(target)).forEach(reveal);
  };
  window.addEventListener("hashchange", revealAnchor);
  revealAnchor();
  reduced.addEventListener("change", () => {
    if (reduced.matches) { observer.disconnect(); items.forEach(reveal); }
  });
});

/* Copy the command only, with accessible confirmation and reset feedback. */
document.addEventListener("DOMContentLoaded", () => {
  const button = document.querySelector(".xh-install-copy");
  if (!button) return;
  const code = document.querySelector(".xh-install code");
  const status = document.querySelector(".xh-install-feedback");
  const icon = button.innerHTML;
  let reset;
  button.addEventListener("click", async () => {
    clearTimeout(reset);
    try {
      await navigator.clipboard.writeText(code.textContent);
      button.innerHTML = '<svg viewBox="0 0 20 20" width="15" height="15" aria-hidden="true"><path d="m4 10 4 4 8-8"/></svg>';
      button.setAttribute("data-copied", "");
      button.setAttribute("aria-label", "Install command copied");
      button.title = "Copied!";
      status.textContent = "Copied!";
    } catch {
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(code);
      selection.removeAllRanges();
      selection.addRange(range);
      status.textContent = "Press Ctrl+C or Command+C";
    }
    reset = setTimeout(() => {
      button.innerHTML = icon;
      button.removeAttribute("data-copied");
      button.setAttribute("aria-label", "Copy install command");
      button.title = "Copy install command";
      status.textContent = "";
    }, 2200);
  });
});
