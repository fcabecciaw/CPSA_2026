/**
 * The calibration controls of the operator drawer, and the dashed outline of
 * the region YOLOX analyses.
 *
 * The panel builds four groups and a footer and mounts each where it is told
 * (the drawer's tabs, `drawer.ts`): the object detector (YOLOX-nano or
 * YOLOv5-nano) with zoom and centre of the YOLOX crop; the detection
 * thresholds and the laptop-side "Distanza persone" gate; orientation, gain,
 * exposure and saturation of the camera; and "Ripristina" to go back to
 * `config/showcase.yaml`. Every change is shown at once and sent to the board
 * after a short debounce; the board stores it, so the calibration survives a
 * restart. While the drawer is open (`setOpen`) the video shows the crop as a
 * thin dashed rectangle. Presentation mode hides all of it (`.debug-only`).
 */

import "./calibration.css";

import {
  CENTRE_RANGE,
  CalibrationController,
  DETECTOR_CHOICES,
  EXPOSURES,
  FACE_WIDTH_RANGE,
  ROTATION_CHOICES,
  PERSON_HEIGHT_RANGE,
  GAIN_SLIDER,
  SATURATION_RANGE,
  THRESHOLD_RANGE,
  ZOOM_RANGE,
  analysisRect,
  containRect,
  gainToSlider,
  sliderToGain,
  snapPresence,
  type SliderRange,
} from "./calibration";
import type { PresenceThresholds, TrackedPerson } from "./cognitive/presence";
import { el } from "./dom";
import type { CalibrationStatus, CalibrationValues } from "./protocol";

/** Where each part of the panel goes; one element may take several parts. */
export interface CalibrationMounts {
  /** Detector, zoom and centre of the crop. */
  analysis: HTMLElement;
  /** "Soglie di rilevamento", then "Distanza persone". */
  thresholds: HTMLElement;
  /** Orientation, gain, exposure, saturation. */
  image: HTMLElement;
  /** Connection note and "Ripristina". */
  footer: HTMLElement;
}

export interface CalibrationPanelOptions {
  mount: CalibrationMounts;
  /** The dashed outline, a child of the video frame. */
  rect: HTMLElement;
  /** The video frame the outline is laid over (`object-fit: contain`). */
  frame: HTMLElement;
  send: (values: Partial<CalibrationValues>) => void;
  reset: () => void;
  /**
   * The laptop-side presence gate ("Distanza persone"): read and set live,
   * persisted by the presence module, never sent to the board.
   */
  presence?: {
    get: () => Readonly<PresenceThresholds>;
    set: (next: Partial<PresenceThresholds>) => void;
  };
  delayMs?: number;
}

type SliderKey =
  | "zoom"
  | "centre_x"
  | "centre_y"
  | "gain"
  | "saturation"
  | "person_height"
  | "face_width"
  | "person_conf"
  | "held_conf"
  | "object_conf";

const ZOOM_KEYS: readonly SliderKey[] = ["zoom", "centre_x", "centre_y"];
const PRESENCE_KEYS: readonly SliderKey[] = ["person_height", "face_width"];

interface Slider {
  input: HTMLInputElement;
  output: HTMLOutputElement;
  format: (value: number) => string;
}

export class CalibrationPanel {
  readonly controller: CalibrationController;
  private readonly rect: HTMLElement;
  private readonly frame: HTMLElement;
  private readonly footer: HTMLElement;
  private readonly note: HTMLElement;
  private readonly resetButton: HTMLButtonElement;
  private readonly sliders = new Map<SliderKey, Slider>();
  private readonly exposureButtons: HTMLButtonElement[] = [];
  private readonly rotationButtons: HTMLButtonElement[] = [];
  private readonly detectorButtons: HTMLButtonElement[] = [];
  private readonly zoomNote: HTMLElement;
  private readonly presenceHint: HTMLElement;
  private readonly presence: NonNullable<CalibrationPanelOptions["presence"]> | null;
  private open = false;
  private connected = false;
  private frameWidth = 640;
  private frameHeight = 480;

  constructor(options: CalibrationPanelOptions) {
    this.rect = options.rect;
    this.frame = options.frame;
    this.presence = options.presence ?? null;
    this.controller = new CalibrationController({
      send: options.send,
      reset: options.reset,
      onChange: () => this.render(),
      delayMs: options.delayMs,
    });

    this.note = el("p", "calibration-note");
    this.note.setAttribute("role", "status");

    const analysis = group("Analisi");
    this.zoomNote = el(
      "p",
      "calibration-hint calibration-zoom-note",
      "YOLOv5 vede tutto il fotogramma a 640 px: lo zoom non si usa.",
    );
    this.zoomNote.hidden = true;
    analysis.append(
      this.detectorRow(),
      this.slider("zoom", "Zoom", ZOOM_RANGE, (value) => `${value.toFixed(2)}×`),
      this.slider("centre_x", "Centro X", CENTRE_RANGE, percent),
      this.slider("centre_y", "Centro Y", CENTRE_RANGE, percent),
      this.zoomNote,
    );

    const image = group("Immagine");
    image.append(
      this.rotationRow(),
      this.slider("gain", "Guadagno", GAIN_SLIDER, (value) => String(Math.round(value))),
      this.exposureRow(),
      this.slider("saturation", "Saturazione", SATURATION_RANGE, (value) =>
        String(Math.round(value)),
      ),
    );

    const thresholds = group("Soglie di rilevamento");
    thresholds.append(
      this.slider("person_conf", "Persone", THRESHOLD_RANGE, percent),
      this.slider("held_conf", "Oggetti in mano", THRESHOLD_RANGE, percent),
      this.slider("object_conf", "Altri oggetti", THRESHOLD_RANGE, percent),
    );

    const people = group("Distanza persone");
    this.presenceHint = el("p", "calibration-hint calibration-presence-hint", "nessuno in vista");
    people.append(
      this.slider("person_height", "Persona alta ≥", PERSON_HEIGHT_RANGE, percent),
      this.slider("face_width", "Volto largo ≥", FACE_WIDTH_RANGE, (value) =>
        `${(value * 100).toFixed(1)}%`,
      ),
      this.presenceHint,
    );
    people.hidden = this.presence === null;

    this.footer = el("div", "calibration-footer");
    this.resetButton = el("button", "calibration-reset", "Ripristina");
    this.resetButton.type = "button";
    this.resetButton.title = "Torna ai valori di config/showcase.yaml";
    this.resetButton.addEventListener("click", () => this.controller.reset());
    this.footer.append(this.note, this.resetButton);

    options.mount.analysis.append(analysis);
    options.mount.thresholds.append(thresholds, people);
    options.mount.image.append(image);
    options.mount.footer.append(this.footer);

    window.addEventListener("resize", () => this.renderRect());
    this.render();
  }

  get isOpen(): boolean {
    return this.open;
  }

  toggle(): void {
    this.setOpen(!this.open);
  }

  setOpen(open: boolean): void {
    if (open === this.open) {
      return;
    }
    this.open = open;
    if (!open) {
      this.controller.flush();
    }
    this.renderRect();
  }

  /** `status.calibration`, as the board applies it. */
  setStatus(values: CalibrationStatus | CalibrationValues | null | undefined): void {
    this.controller.sync(values);
  }

  /** The size of the analysed frame (`showcase.state.width/height`). */
  setFrameSize(width: number, height: number): void {
    if (width > 0 && height > 0 && (width !== this.frameWidth || height !== this.frameHeight)) {
      this.frameWidth = width;
      this.frameHeight = height;
      this.renderRect();
    }
  }

  /** A reconnect: the next `status` is the truth, whatever was being edited. */
  setConnected(connected: boolean): void {
    if (connected !== this.connected) {
      this.connected = connected;
      this.controller.resync();
      this.render();
    }
  }

  private slider(
    key: SliderKey,
    label: string,
    range: SliderRange,
    format: (value: number) => string,
  ): HTMLElement {
    const row = el("label", "calibration-row");
    const name = el("span", "calibration-label", label);
    const output = el("output", "calibration-value");
    const input = el("input", "calibration-slider");
    input.type = "range";
    input.min = String(range.min);
    input.max = String(range.max);
    input.step = String(range.step);
    input.dataset.key = key;
    input.addEventListener("input", () => this.onSlider(key, Number(input.value)));
    row.append(name, output, input);
    this.sliders.set(key, { input, output, format });
    return row;
  }

  /** "Distanza persone" hint: the sizes the presence trackers see right now. */
  setPresenceTracks(tracks: readonly TrackedPerson[]): void {
    const text =
      tracks.length === 0
        ? "nessuno in vista"
        : "ora: " +
          tracks
            .map(
              (track) =>
                `${track.kind === "persona" ? "persona" : "volto"} ${percent(track.size)}` +
                (track.atStand ? " ●" : ""),
            )
            .join(" · ");
    if (this.presenceHint.textContent !== text) {
      this.presenceHint.textContent = text;
    }
  }

  /** "Modello oggetti": the two detectors stacked, one full-width option each. */
  private detectorRow(): HTMLElement {
    const row = el("div", "calibration-row calibration-row-stacked");
    const name = el("span", "calibration-label", "Modello oggetti");
    const segmented = el("div", "calibration-choices");
    segmented.setAttribute("role", "group");
    segmented.setAttribute("aria-label", "Modello oggetti");
    for (const choice of DETECTOR_CHOICES) {
      const button = el("button", "calibration-choice");
      button.append(
        el("span", "calibration-choice-mark"),
        el("span", "calibration-choice-name", choice.label),
        el("span", "calibration-choice-detail", choice.detail),
      );
      button.type = "button";
      button.dataset.detector = choice.value;
      button.setAttribute("aria-pressed", "false");
      button.addEventListener("click", () => this.controller.change({ detector: choice.value }));
      this.detectorButtons.push(button);
      segmented.append(button);
    }
    row.append(name, segmented);
    return row;
  }

  private rotationRow(): HTMLElement {
    const row = el("div", "calibration-row");
    const name = el("span", "calibration-label", "Orientamento");
    const segmented = el("div", "calibration-segmented");
    segmented.setAttribute("role", "group");
    segmented.setAttribute("aria-label", "Orientamento");
    for (const choice of ROTATION_CHOICES) {
      const button = el("button", "calibration-segment", choice.label);
      button.type = "button";
      button.title = choice.title;
      button.dataset.rotation = String(choice.value);
      button.setAttribute("aria-pressed", "false");
      button.addEventListener("click", () => this.controller.change({ rotation: choice.value }));
      this.rotationButtons.push(button);
      segmented.append(button);
    }
    row.append(name, segmented);
    return row;
  }

  private exposureRow(): HTMLElement {
    const row = el("div", "calibration-row");
    const name = el("span", "calibration-label", "Esposizione");
    const segmented = el("div", "calibration-segmented");
    segmented.setAttribute("role", "group");
    segmented.setAttribute("aria-label", "Esposizione");
    for (const choice of EXPOSURES) {
      const button = el("button", "calibration-segment", `${choice.label} s`);
      button.type = "button";
      button.dataset.value = String(choice.value);
      button.setAttribute("aria-pressed", "false");
      button.addEventListener("click", () => this.controller.change({ exposure: choice.value }));
      this.exposureButtons.push(button);
      segmented.append(button);
    }
    row.append(name, segmented);
    return row;
  }

  private onSlider(key: SliderKey, value: number): void {
    if (key === "person_height" || key === "face_width") {
      // Laptop-side: applied at once, no board, no debounce.
      this.presence?.set(
        key === "person_height"
          ? { minBoxHeight: snapPresence(value, PERSON_HEIGHT_RANGE) }
          : { minFaceWidth: snapPresence(value, FACE_WIDTH_RANGE) },
      );
      this.renderPresence();
      return;
    }
    const current = this.controller.values;
    if (current === null) {
      return;
    }
    if (key === "centre_x") {
      this.controller.change({ zoom_center: [value, current.zoom_center[1]] });
    } else if (key === "centre_y") {
      this.controller.change({ zoom_center: [current.zoom_center[0], value] });
    } else if (key === "gain") {
      this.controller.change({ gain: sliderToGain(value) });
    } else {
      this.controller.change({ [key]: value });
    }
  }

  private render(): void {
    const values = this.controller.values;
    const ready = values !== null && this.connected;
    this.footer.dataset.ready = String(ready);
    this.note.textContent = !this.connected
      ? "scheda non connessa"
      : values === null
        ? "in attesa della scheda…"
        : "salvata sulla scheda";
    const yolov5 = values?.detector === "yolov5";
    for (const [key, slider] of this.sliders) {
      if (!PRESENCE_KEYS.includes(key)) {
        slider.input.disabled = !ready || (yolov5 && ZOOM_KEYS.includes(key));
      }
    }
    this.zoomNote.hidden = !yolov5;
    const installed = this.controller.detectors;
    for (const button of this.detectorButtons) {
      const detector = button.dataset.detector as (typeof installed)[number];
      const available = installed.includes(detector);
      button.disabled = !ready || !available;
      button.title = available ? "" : "Modello non installato sulla scheda";
      button.setAttribute("aria-pressed", String(values?.detector === detector));
    }
    for (const button of this.rotationButtons) {
      button.disabled = !ready;
      button.setAttribute(
        "aria-pressed",
        String(values?.rotation === Number(button.dataset.rotation)),
      );
    }
    for (const button of this.exposureButtons) {
      button.disabled = !ready;
      button.setAttribute("aria-pressed", String(values?.exposure === Number(button.dataset.value)));
    }
    this.resetButton.disabled = !this.connected;
    if (values !== null) {
      this.show("zoom", values.zoom);
      this.show("centre_x", values.zoom_center[0]);
      this.show("centre_y", values.zoom_center[1]);
      this.show("gain", values.gain);
      this.show("saturation", values.saturation);
      this.show("person_conf", values.person_conf);
      this.show("held_conf", values.held_conf);
      this.show("object_conf", values.object_conf);
    }
    this.renderPresence();
    this.renderRect();
  }

  private renderPresence(): void {
    if (this.presence === null) {
      return;
    }
    const thresholds = this.presence.get();
    this.show("person_height", thresholds.minBoxHeight);
    this.show("face_width", thresholds.minFaceWidth);
  }

  private show(key: SliderKey, value: number): void {
    const slider = this.sliders.get(key);
    if (slider === undefined) {
      return;
    }
    const text = String(key === "gain" ? gainToSlider(value) : value);
    if (slider.input.value !== text) {
      slider.input.value = text;
    }
    slider.output.textContent = slider.format(value);
  }

  private renderRect(): void {
    const values = this.controller.values;
    // YOLOv5 analyses the whole frame: no crop to outline.
    const visible = this.open && values !== null && values.detector !== "yolov5";
    this.rect.hidden = !visible;
    if (!visible) {
      return;
    }
    const frameWidth = this.frame.clientWidth;
    const frameHeight = this.frame.clientHeight;
    const frameAspect = frameWidth > 0 && frameHeight > 0 ? frameWidth / frameHeight : 4 / 3;
    const box = containRect(
      analysisRect(values.zoom, values.zoom_center, this.frameWidth, this.frameHeight),
      this.frameWidth / this.frameHeight,
      frameAspect,
    );
    this.rect.style.left = `${(box.left * 100).toFixed(3)}%`;
    this.rect.style.top = `${(box.top * 100).toFixed(3)}%`;
    this.rect.style.width = `${(box.width * 100).toFixed(3)}%`;
    this.rect.style.height = `${(box.height * 100).toFixed(3)}%`;
  }
}

function group(title: string): HTMLFieldSetElement {
  const fieldset = el("fieldset", "calibration-group");
  fieldset.append(el("legend", "calibration-legend", title));
  return fieldset;
}

function percent(value: number): string {
  return `${Math.round(value * 100)}%`;
}
