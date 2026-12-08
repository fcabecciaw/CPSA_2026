/**
 * The operator drawer of the debug mode: every setting in one place.
 *
 * One button in the top bar (or `c`) slides a drawer in from the right, over
 * ARI's panel and never over the camera. Its tabs show one section at a time
 * ("Modello", "Soglie", "Immagine", "Voce", "Aspetto"), so nothing stacks;
 * the footer under the tabs carries what concerns every calibration tab (the
 * connection note and "Ripristina"). `Esc` or the close button shuts it.
 *
 * The drawer only lays out what other modules build: `CalibrationPanel`,
 * the voice picker and the theme picker mount into `panel(id)`.
 */

import "./drawer.css";

import { el } from "./dom";
import { isBareKey } from "./uimode";

export interface DrawerTab {
  id: string;
  label: string;
}

export interface OperatorDrawerOptions {
  /** The top-bar button that opens and closes the drawer. */
  toggle: HTMLButtonElement;
  /** Empty `<aside>`; the drawer builds its header, tabs and footer in it. */
  root: HTMLElement;
  tabs: readonly DrawerTab[];
  /** Tabs that show the footer (the calibration ones); all when omitted. */
  footerTabs?: readonly string[];
  /** `c` only opens the drawer in debug mode. */
  isDebug?: () => boolean;
  onOpenChange?: (open: boolean) => void;
}

let drawerCount = 0;

export class OperatorDrawer {
  readonly footer: HTMLElement;
  private readonly root: HTMLElement;
  private readonly toggleButton: HTMLButtonElement;
  private readonly closeButton: HTMLButtonElement;
  private readonly tabButtons = new Map<string, HTMLButtonElement>();
  private readonly panels = new Map<string, HTMLElement>();
  private readonly footerTabs: ReadonlySet<string> | null;
  private readonly isDebug: () => boolean;
  private readonly onOpenChange: (open: boolean) => void;
  private open = false;
  private active: string;

  constructor(options: OperatorDrawerOptions) {
    if (options.tabs.length === 0) {
      throw new Error("OperatorDrawer: at least one tab");
    }
    this.root = options.root;
    this.toggleButton = options.toggle;
    this.isDebug = options.isDebug ?? (() => true);
    this.onOpenChange = options.onOpenChange ?? (() => undefined);
    this.footerTabs = options.footerTabs === undefined ? null : new Set(options.footerTabs);
    this.active = options.tabs[0].id;

    drawerCount += 1;
    const prefix = `drawer-${drawerCount}`;
    this.root.id ||= prefix;
    this.root.classList.add("drawer");
    this.root.setAttribute("aria-label", "Pannello operatore");
    this.root.hidden = true;

    const header = el("header", "drawer-header");
    header.append(el("h2", "drawer-title", "Pannello operatore"));
    this.closeButton = el("button", "drawer-close");
    this.closeButton.type = "button";
    this.closeButton.setAttribute("aria-label", "Chiudi il pannello (Esc)");
    this.closeButton.append(closeIcon());
    this.closeButton.addEventListener("click", () => {
      this.setOpen(false);
      this.toggleButton.focus();
    });
    header.append(this.closeButton);

    const tablist = el("div", "drawer-tabs");
    tablist.setAttribute("role", "tablist");
    tablist.setAttribute("aria-label", "Sezioni del pannello");
    const body = el("div", "drawer-body");
    for (const tab of options.tabs) {
      const button = el("button", "drawer-tab", tab.label);
      button.type = "button";
      button.id = `${prefix}-tab-${tab.id}`;
      button.dataset.tab = tab.id;
      button.setAttribute("role", "tab");
      button.setAttribute("aria-controls", `${prefix}-panel-${tab.id}`);
      button.addEventListener("click", () => this.select(tab.id));
      button.addEventListener("keydown", (event) => this.onTabKey(event, tab.id));
      tablist.append(button);
      this.tabButtons.set(tab.id, button);

      const panel = el("section", "drawer-panel");
      panel.id = `${prefix}-panel-${tab.id}`;
      panel.dataset.tab = tab.id;
      panel.setAttribute("role", "tabpanel");
      panel.setAttribute("aria-labelledby", button.id);
      panel.tabIndex = 0;
      body.append(panel);
      this.panels.set(tab.id, panel);
    }

    this.footer = el("footer", "drawer-footer");
    this.root.replaceChildren(header, tablist, body, this.footer);

    this.toggleButton.setAttribute("aria-controls", this.root.id);
    this.toggleButton.setAttribute("aria-expanded", "false");
    this.toggleButton.addEventListener("click", () => this.toggle());

    window.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && this.open) {
        this.setOpen(false);
        this.toggleButton.focus();
      } else if (isBareKey(event, "c") && this.isDebug()) {
        event.preventDefault();
        this.toggle();
      }
    });
    this.render();
  }

  get isOpen(): boolean {
    return this.open;
  }

  get activeTab(): string {
    return this.active;
  }

  /** The container of tab `id`, for the module that fills it. */
  panel(id: string): HTMLElement {
    const panel = this.panels.get(id);
    if (panel === undefined) {
      throw new Error(`OperatorDrawer: no tab "${id}"`);
    }
    return panel;
  }

  toggle(): void {
    this.setOpen(!this.open);
  }

  setOpen(open: boolean): void {
    if (open === this.open) {
      return;
    }
    this.open = open;
    this.root.hidden = !open;
    this.toggleButton.setAttribute("aria-expanded", String(open));
    document.documentElement.classList.toggle("drawer-open", open);
    if (open) {
      this.tabButtons.get(this.active)?.focus();
    }
    this.onOpenChange(open);
  }

  select(id: string): void {
    if (!this.panels.has(id)) {
      return;
    }
    this.active = id;
    this.render();
  }

  /** Arrows, Home and End move between tabs (WAI-ARIA tabs pattern). */
  private onTabKey(event: KeyboardEvent, id: string): void {
    const ids = [...this.tabButtons.keys()];
    const index = ids.indexOf(id);
    const next =
      event.key === "ArrowRight"
        ? ids[(index + 1) % ids.length]
        : event.key === "ArrowLeft"
          ? ids[(index - 1 + ids.length) % ids.length]
          : event.key === "Home"
            ? ids[0]
            : event.key === "End"
              ? ids[ids.length - 1]
              : null;
    if (next === null) {
      return;
    }
    event.preventDefault();
    this.select(next);
    this.tabButtons.get(next)?.focus();
  }

  private render(): void {
    for (const [id, button] of this.tabButtons) {
      const selected = id === this.active;
      button.setAttribute("aria-selected", String(selected));
      button.tabIndex = selected ? 0 : -1;
    }
    for (const [id, panel] of this.panels) {
      panel.hidden = id !== this.active;
    }
    this.footer.hidden = this.footerTabs !== null && !this.footerTabs.has(this.active);
  }
}

function closeIcon(): SVGSVGElement {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("class", "icon");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(ns, "path");
  path.setAttribute("d", "M6 6l12 12M18 6L6 18");
  svg.append(path);
  return svg;
}
