/**
 * The three retro-neon looks of the dashboard and the picker that switches
 * between them (the "Aspetto" tab of the operator drawer).
 *
 * A theme is only `<html data-theme>`: styles.css keeps the layout and every
 * theme re-tunes the same tokens (colours, display face, radius) and adds its
 * one decoration. The choice is kept in localStorage; `?theme=` forces one for
 * a single load (screenshots) without storing it.
 */

import "./themes.css";

import { el } from "./dom";

export const THEMES = [
  {
    id: "neon",
    label: "Insegna al neon",
    hint: "Tubi rosa e ciano su un muro indaco",
  },
  {
    id: "synthwave",
    label: "Synthwave",
    hint: "Tramonto anni Ottanta su una griglia",
  },
  {
    id: "arcade",
    label: "Arcade CRT",
    hint: "Schermo a fosfori con le righe di scansione",
  },
] as const;

export type ThemeId = (typeof THEMES)[number]["id"];

export const DEFAULT_THEME: ThemeId = "neon";
export const THEME_STORAGE_KEY = "cpsa.dashboard.theme.v1";

export function isTheme(value: unknown): value is ThemeId {
  return THEMES.some((theme) => theme.id === value);
}

/** `?theme=` for this load, else the stored choice, else the neon sign. */
export function initialTheme(search: string, storage: Pick<Storage, "getItem"> | null): ThemeId {
  const forced = new URLSearchParams(search).get("theme");
  if (isTheme(forced)) {
    return forced;
  }
  let stored: string | null = null;
  try {
    stored = storage?.getItem(THEME_STORAGE_KEY) ?? null;
  } catch {
    stored = null;
  }
  return isTheme(stored) ? stored : DEFAULT_THEME;
}

export function applyTheme(theme: ThemeId, root: HTMLElement = document.documentElement): void {
  root.dataset.theme = theme;
}

export interface ThemePickerOptions {
  root: HTMLElement;
  current: ThemeId;
  storage?: Pick<Storage, "setItem"> | null;
  apply?: (theme: ThemeId) => void;
}

/** One button per theme, with a swatch of its tubes; the pressed one is live. */
export class ThemePicker {
  private readonly buttons: HTMLButtonElement[] = [];
  private readonly storage: Pick<Storage, "setItem"> | null;
  private readonly apply: (theme: ThemeId) => void;
  private theme: ThemeId;

  constructor(options: ThemePickerOptions) {
    this.theme = options.current;
    this.storage = options.storage ?? null;
    this.apply = options.apply ?? ((theme) => applyTheme(theme));

    const list = el("div", "theme-choices");
    list.setAttribute("role", "group");
    list.setAttribute("aria-label", "Stile della dashboard");
    for (const theme of THEMES) {
      const button = el("button", "theme-choice");
      button.type = "button";
      button.dataset.theme = theme.id;
      const swatch = el("span", "theme-swatch");
      swatch.setAttribute("aria-hidden", "true");
      button.append(
        swatch,
        el("span", "theme-name", theme.label),
        el("span", "theme-hint", theme.hint),
      );
      button.addEventListener("click", () => this.select(theme.id));
      this.buttons.push(button);
      list.append(button);
    }
    options.root.append(list);
    this.render();
  }

  get current(): ThemeId {
    return this.theme;
  }

  select(theme: ThemeId): void {
    this.theme = theme;
    this.apply(theme);
    try {
      this.storage?.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // Private mode or a full quota: the theme still applies to this load.
    }
    this.render();
  }

  private render(): void {
    for (const button of this.buttons) {
      button.setAttribute("aria-pressed", String(button.dataset.theme === this.theme));
    }
  }
}
