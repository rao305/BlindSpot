import { Renderer } from "./render";
import type { Baseline, Observed, Predictions, SceneIndex, Truth, XY } from "./types";

const BASE = `${import.meta.env.BASE_URL}scenes/`;

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = $<HTMLCanvasElement>("canvas");
const stage = $<HTMLDivElement>("stage");
const select = $<HTMLSelectElement>("scene-select");
const playBtn = $<HTMLButtonElement>("play");
const stepBack = $<HTMLButtonElement>("step-back");
const stepFwd = $<HTMLButtonElement>("step-fwd");
const scrub = $<HTMLInputElement>("scrub");
const clock = $<HTMLSpanElement>("clock");
const statusEl = $<HTMLParagraphElement>("status");
const revealBtn = $<HTMLButtonElement>("reveal");
const sourceLabel = $<HTMLSpanElement>("source-label");

const renderer = new Renderer(canvas);

interface Loaded {
  observed: Observed;
  baseline: Baseline | null;
}

let scene: Loaded | null = null;
// Truth lives here only after Reveal is pressed for the current scene.
let truth: XY[] | null = null;
let revealed = false;
let t = 0;
let playing = false;
let lastTick = 0;
let loadToken = 0;

async function getJson<T>(path: string): Promise<T> {
  const res = await fetch(BASE + path);
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  return (await res.json()) as T;
}

function duration(): number {
  const ts = scene?.observed.observation.timestamps ?? [0];
  return ts[ts.length - 1];
}

function frameIndex(): number {
  const hz = scene?.observed.clock_hz ?? 10;
  return Math.min(Math.floor(t * hz + 1e-6), Math.round(duration() * hz));
}

function updateStatus(): void {
  if (!scene) return;
  const i = frameIndex();
  const obs = scene.observed.observation;
  const b = scene.baseline;
  let text: string;
  if (obs.mask[i]) {
    text = b && i > b.freeze_index ? "Back in view of the camera." : "The camera can see the cyclist.";
  } else if (b && i > b.freeze_index) {
    const hidden = (t - b.t_freeze).toFixed(1);
    text = `Hidden behind the van for ${hidden} s. Yellow is the constant-velocity guess.`;
  } else {
    text = "The camera cannot see the cyclist.";
  }
  if (revealed && truth && b && i > b.freeze_index) {
    const dt = Math.min(t - b.t_freeze, b.path[b.path.length - 1][0] - b.t_freeze);
    const g = renderer.guessAt(b, dt);
    const a = truth[i];
    const err = Math.hypot(g[0] - a[0], g[1] - a[1]);
    text += ` Guess is ${err.toFixed(1)} m from the actual position.`;
  }
  statusEl.textContent = text;
}

function render(): void {
  if (!scene) return;
  renderer.draw({
    t,
    index: frameIndex(),
    observed: scene.observed,
    baseline: scene.baseline,
    truth: revealed ? truth : null,
  });
  clock.textContent = `${t.toFixed(1)} s`;
  scrub.value = String(Math.round(t * 10));
  updateStatus();
}

function setTime(next: number): void {
  t = Math.min(Math.max(next, 0), duration());
  render();
}

function setPlaying(on: boolean): void {
  playing = on;
  playBtn.textContent = on ? "Pause" : "Play";
  if (on) {
    if (t >= duration()) t = 0;
    lastTick = performance.now();
    requestAnimationFrame(tick);
  }
}

function tick(now: number): void {
  if (!playing) return;
  const dt = (now - lastTick) / 1000;
  lastTick = now;
  setTime(t + dt);
  if (t >= duration()) {
    setPlaying(false);
    return;
  }
  requestAnimationFrame(tick);
}

function setRevealed(on: boolean): void {
  revealed = on;
  revealBtn.setAttribute("aria-pressed", String(on));
  revealBtn.textContent = on ? "Hide actual path" : "Reveal actual path";
  render();
}

async function reveal(): Promise<void> {
  if (!scene) return;
  if (revealed) {
    setRevealed(false);
    return;
  }
  if (!truth) {
    const id = scene.observed.scene_id;
    const token = loadToken;
    revealBtn.disabled = true;
    try {
      const data = await getJson<Truth>(`${id}/truth.json`);
      if (token !== loadToken) return; // scene changed while loading
      truth = data.evaluation.truth_xy;
    } finally {
      revealBtn.disabled = false;
    }
  }
  setRevealed(true);
}

async function loadScene(id: string): Promise<void> {
  const token = ++loadToken;
  setPlaying(false);
  truth = null;
  revealed = false;
  setRevealed(false);
  statusEl.textContent = "Loading…";
  // Only the observed bundle and the baseline output are fetched here.
  const [observed, preds] = await Promise.all([
    getJson<Observed>(`${id}/observed.json`),
    getJson<Predictions>(`${id}/predictions.json`),
  ]);
  if (token !== loadToken) return;
  scene = { observed, baseline: preds.baselines[0] ?? null };
  sourceLabel.textContent = observed.label;
  scrub.max = String(Math.round(duration() * 10));
  select.value = id;
  if (location.hash.slice(1) !== id) history.replaceState(null, "", `#${id}`);
  setTime(0);
}

function resize(): void {
  renderer.resize(stage.clientWidth);
  render();
}

async function init(): Promise<void> {
  const index = await getJson<SceneIndex>("index.json");
  index.scenes.forEach((s, i) => {
    const opt = document.createElement("option");
    opt.value = s.scene_id;
    opt.textContent = `Scene ${i + 1} · ${s.scene_id}`;
    select.append(opt);
  });
  const fromHash = location.hash.slice(1);
  const first = index.scenes.find((s) => s.scene_id === fromHash)?.scene_id ?? index.scenes[0].scene_id;
  resize();
  await loadScene(first);
  setPlaying(true);
}

select.addEventListener("change", () => void loadScene(select.value));
window.addEventListener("hashchange", () => {
  const id = location.hash.slice(1);
  if (id && id !== scene?.observed.scene_id && [...select.options].some((o) => o.value === id)) {
    void loadScene(id);
  }
});
playBtn.addEventListener("click", () => setPlaying(!playing));
stepBack.addEventListener("click", () => {
  setPlaying(false);
  setTime(Math.round(t * 10 - 1) / 10);
});
stepFwd.addEventListener("click", () => {
  setPlaying(false);
  setTime(Math.round(t * 10 + 1) / 10);
});
scrub.addEventListener("input", () => {
  setPlaying(false);
  setTime(Number(scrub.value) / 10);
});
revealBtn.addEventListener("click", () => void reveal());
window.addEventListener("keydown", (e) => {
  if (e.target instanceof HTMLSelectElement) return;
  if (e.key === " ") {
    e.preventDefault();
    setPlaying(!playing);
  } else if (e.key === "ArrowLeft") stepBack.click();
  else if (e.key === "ArrowRight") stepFwd.click();
  else if (e.key.toLowerCase() === "r") void reveal();
});
new ResizeObserver(resize).observe(stage);

init().catch((err) => {
  statusEl.textContent = `Could not load scenes: ${err instanceof Error ? err.message : String(err)}`;
});
