// @vitest-environment happy-dom
import { describe, expect, it } from "vitest";

import { DEFAULT_THEME, THEME_STORAGE_KEY, ThemePicker, initialTheme } from "./theme";

function memory(initial: Record<string, string> = {}) {
  const data = new Map(Object.entries(initial));
  return {
    data,
    getItem: (key: string) => data.get(key) ?? null,
    setItem: (key: string, value: string) => void data.set(key, value),
  };
}

describe("initialTheme", () => {
  it("takes ?theme= first, then the stored choice, then the neon sign", () => {
    const stored = memory({ [THEME_STORAGE_KEY]: "arcade" });
    expect(initialTheme("?theme=synthwave", stored)).toBe("synthwave");
    expect(initialTheme("", stored)).toBe("arcade");
    expect(initialTheme("", memory())).toBe(DEFAULT_THEME);
    expect(initialTheme("", null)).toBe("neon");
  });

  it("ignores unknown names and a storage that throws", () => {
    expect(initialTheme("?theme=vaporwave", memory({ [THEME_STORAGE_KEY]: "pastel" }))).toBe(
      "neon",
    );
    const broken = {
      getItem: () => {
        throw new Error("blocked");
      },
    };
    expect(initialTheme("", broken)).toBe("neon");
  });
});

describe("ThemePicker", () => {
  it("applies and stores the pressed theme", () => {
    document.body.innerHTML = `<div id="look"></div>`;
    const storage = memory();
    const applied: string[] = [];
    const picker = new ThemePicker({
      root: document.getElementById("look") as HTMLElement,
      current: "neon",
      storage,
      apply: (theme) => applied.push(theme),
    });
    const buttons = Array.from(document.querySelectorAll<HTMLButtonElement>(".theme-choice"));
    expect(buttons.map((b) => b.dataset.theme)).toEqual(["neon", "synthwave", "arcade"]);
    expect(buttons.map((b) => b.getAttribute("aria-pressed"))).toEqual(["true", "false", "false"]);

    buttons[2].click();
    expect(picker.current).toBe("arcade");
    expect(applied).toEqual(["arcade"]);
    expect(storage.data.get(THEME_STORAGE_KEY)).toBe("arcade");
    expect(buttons.map((b) => b.getAttribute("aria-pressed"))).toEqual(["false", "false", "true"]);
  });
});
