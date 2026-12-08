// @vitest-environment happy-dom
import { describe, expect, it } from "vitest";

import { OperatorDrawer } from "./drawer";

function setup(debug = true) {
  document.body.innerHTML = `<button id="toggle"></button><aside id="drawer"></aside>`;
  const toggle = document.getElementById("toggle") as HTMLButtonElement;
  const root = document.getElementById("drawer") as HTMLElement;
  const changes: boolean[] = [];
  const drawer = new OperatorDrawer({
    toggle,
    root,
    tabs: [
      { id: "model", label: "Modello" },
      { id: "image", label: "Immagine" },
      { id: "look", label: "Aspetto" },
    ],
    footerTabs: ["model", "image"],
    isDebug: () => debug,
    onOpenChange: (open) => changes.push(open),
  });
  const visible = () =>
    Array.from(root.querySelectorAll<HTMLElement>(".drawer-panel"))
      .filter((panel) => !panel.hidden)
      .map((panel) => panel.dataset.tab);
  const key = (k: string, target: EventTarget = window) =>
    target.dispatchEvent(new KeyboardEvent("keydown", { key: k, bubbles: true }));
  return { drawer, toggle, root, changes, visible, key };
}

describe("OperatorDrawer", () => {
  it("opens from its button with one tab visible and closes with Escape", () => {
    const { toggle, root, changes, visible, key } = setup();
    expect(root.hidden).toBe(true);
    expect(toggle.getAttribute("aria-controls")).toBe("drawer");

    toggle.click();
    expect(root.hidden).toBe(false);
    expect(toggle.getAttribute("aria-expanded")).toBe("true");
    expect(visible()).toEqual(["model"]);

    key("Escape");
    expect(root.hidden).toBe(true);
    expect(toggle.getAttribute("aria-expanded")).toBe("false");
    expect(changes).toEqual([true, false]);
  });

  it("shows one panel per tab and the footer only on the calibration tabs", () => {
    const { drawer, root, visible } = setup();
    const footer = root.querySelector(".drawer-footer") as HTMLElement;
    drawer.setOpen(true);
    expect(footer.hidden).toBe(false);

    (root.querySelector('[data-tab="look"][role="tab"]') as HTMLButtonElement).click();
    expect(visible()).toEqual(["look"]);
    expect(footer.hidden).toBe(true);
    const selected = Array.from(root.querySelectorAll('[role="tab"]')).map((tab) =>
      tab.getAttribute("aria-selected"),
    );
    expect(selected).toEqual(["false", "false", "true"]);
  });

  it("moves between tabs with the arrow keys, wrapping around", () => {
    const { drawer, root, key } = setup();
    drawer.setOpen(true);
    const tab = (id: string) => root.querySelector(`[data-tab="${id}"][role="tab"]`) as HTMLElement;

    key("ArrowLeft", tab("model"));
    expect(drawer.activeTab).toBe("look");
    key("ArrowRight", tab("look"));
    expect(drawer.activeTab).toBe("model");
    key("End", tab("model"));
    expect(drawer.activeTab).toBe("look");
  });

  it("toggles with c only in debug mode", () => {
    const debug = setup(true);
    debug.key("c");
    expect(debug.drawer.isOpen).toBe(true);

    const presentation = setup(false);
    presentation.key("c");
    expect(presentation.drawer.isOpen).toBe(false);
  });

  it("hands each tab's container to the module that fills it", () => {
    const { drawer } = setup();
    expect(drawer.panel("image").dataset.tab).toBe("image");
    expect(() => drawer.panel("nope")).toThrow();
  });
});
