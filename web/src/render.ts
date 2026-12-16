import type { Baseline, Observed, StaticMap, XY } from "./types";

interface View {
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
}

// World windows in meters. The wide one fits the whole 10 s ride; the narrow one
// (phones) crops to the van and the occlusion window so everything stays legible.
const WIDE: View = { xMin: -4, xMax: 44, yMin: -8, yMax: 9 };
const NARROW: View = { xMin: -1, xMax: 33, yMin: -7.6, yMax: 6 };
// Scenes with a side street (the turning car) crop around the turn and the camera.
const NARROW_TURN: View = { xMin: 8, xMax: 40, yMin: -7, yMax: 9 };
const NARROW_BELOW_PX = 600;

const COLORS = {
  ground: "#1e2a1f",
  sidewalk: "#3a3f45",
  parking: "#2c3136",
  bike_lane: "#1f4d3a",
  travel_lane: "#24282d",
  marking: "#d7dde3",
  van: "#cfd8dc",
  car: "#90a4ae",
  side_street: "#24282d",
  shadow: "rgba(0, 0, 0, 0.35)",
  seen: "#4fc3f7",
  sight: "rgba(129, 199, 132, 0.8)",
  lost: "rgba(239, 83, 80, 0.85)",
  guess: "#ffd54f",
  truth: "#ff7043",
  text: "#e8ecf1",
  muted: "#9aa4b1",
};

export interface Frame {
  t: number; // seconds
  index: number; // 10 Hz frame index at or before t
  observed: Observed;
  baseline: Baseline | null;
  truth: XY[] | null; // null until Reveal
}

export class Renderer {
  private ctx: CanvasRenderingContext2D;
  private view: View = WIDE;
  private scale = 1; // CSS px per meter
  private widthCss = 0;
  private heightCss = 0;

  constructor(
    private canvas: HTMLCanvasElement,
    private guessColor: string = COLORS.guess,
    private map: StaticMap | null = null,
  ) {
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("Canvas 2D is not available");
    this.ctx = ctx;
  }

  resize(widthCss: number): void {
    const dpr = window.devicePixelRatio || 1;
    this.widthCss = widthCss;
    const narrow = this.map?.areas?.length ? NARROW_TURN : NARROW;
    this.view = widthCss < NARROW_BELOW_PX ? narrow : WIDE;
    const aspect = (this.view.xMax - this.view.xMin) / (this.view.yMax - this.view.yMin);
    this.heightCss = Math.round(widthCss / aspect);
    this.canvas.style.height = `${this.heightCss}px`;
    this.canvas.width = Math.round(widthCss * dpr);
    this.canvas.height = Math.round(this.heightCss * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.scale = widthCss / (this.view.xMax - this.view.xMin);
  }

  // World meters (y up) to canvas CSS px (y down).
  private px(p: XY): [number, number] {
    const v = this.view;
    return [(p[0] - v.xMin) * this.scale, (v.yMax - p[1]) * this.scale];
  }

  draw(f: Frame): void {
    const ctx = this.ctx;
    const map = f.observed.static_local_map;
    const obs = f.observed.observation;
    const VIEW = this.view;
    const fontPx = Math.max(11, Math.min(14, this.widthCss / 45));
    ctx.clearRect(0, 0, this.widthCss, this.heightCss);
    ctx.fillStyle = COLORS.ground;
    ctx.fillRect(0, 0, this.widthCss, this.heightCss);

    // Road cross-section.
    for (const band of map.bands) {
      ctx.fillStyle = COLORS[band.name as keyof typeof COLORS] ?? COLORS.travel_lane;
      const [x0, y0] = this.px([VIEW.xMin, band.y_max]);
      const [x1, y1] = this.px([VIEW.xMax, band.y_min]);
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
    }
    this.line([VIEW.xMin, 1.5], [VIEW.xMax, 1.5], COLORS.marking, 1.5);
    this.line([VIEW.xMin, 5.0], [VIEW.xMax, 5.0], COLORS.marking, 1.5, [10, 10]);
    // Side streets cut across the parking lane and sidewalk.
    for (const a of map.areas ?? []) {
      ctx.fillStyle = COLORS[a.name as keyof typeof COLORS] ?? COLORS.travel_lane;
      const [x0, y0] = this.px([a.x_min, a.y_max]);
      const [x1, y1] = this.px([a.x_max, a.y_min]);
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
    }
    this.label("bike lane", [VIEW.xMin + 0.5, -0.6], COLORS.muted, fontPx * 0.85, "left");

    // Region the van hides from the camera, then the van itself.
    for (const b of map.blockers) this.shadow(map.observer, rectCorners(b));
    for (const b of map.blockers) {
      ctx.fillStyle = COLORS.van;
      const [x0, y0] = this.px([b.x_min, b.y_max]);
      const [x1, y1] = this.px([b.x_max, b.y_min]);
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      this.label("VAN", [(b.x_min + b.x_max) / 2, (b.y_min + b.y_max) / 2 - 0.35], "#263238", fontPx, "center");
    }

    // Moving blockers where they are now: the region each hides, then the shape.
    for (const m of obs.moving_blockers ?? []) {
      const poly = m.polygons[f.index];
      if (!poly) continue;
      this.shadow(map.observer, poly);
      ctx.fillStyle = COLORS.car;
      ctx.beginPath();
      poly.forEach((p, i) => {
        const [x, y] = this.px(p);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.closePath();
      ctx.fill();
      // No text on the car: it moves under the prediction labels and would collide.
    }

    // Camera.
    const [cx, cy] = this.px(map.observer);
    ctx.fillStyle = COLORS.text;
    ctx.beginPath();
    ctx.arc(cx, cy, 6, 0, Math.PI * 2);
    ctx.fill();
    // Label on the side with room, so a camera near the right edge stays readable.
    const roomRight = VIEW.xMax - map.observer[0] > 6;
    this.label(
      "camera",
      [map.observer[0] + (roomRight ? 0.9 : -0.9), map.observer[1]],
      COLORS.text,
      fontPx,
      roomRight ? "left" : "right",
    );

    const visibleNow = obs.mask[f.index];
    const nowXY = obs.visible_xy_or_null[f.index];
    const b = f.baseline;
    const hiddenSince = b && f.index > b.freeze_index ? b.t_freeze : null;

    // Observed trail up to now.
    ctx.fillStyle = COLORS.seen;
    for (let i = 0; i <= f.index; i++) {
      const p = obs.visible_xy_or_null[i];
      if (!p) continue;
      const [x, y] = this.px(p);
      ctx.globalAlpha = 0.35;
      ctx.beginPath();
      ctx.arc(x, y, 2.2, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1;

    // The predictor's guess, drawn from the moment sight is lost.
    if (b && hiddenSince !== null) {
      const lastSeen = obs.visible_xy_or_null[b.freeze_index] as XY;
      const pts = b.path.map((r) => [r[1], r[2]] as XY);
      this.polyline(pts, this.guessColor, 2, [6, 6]);
      // Regions that share a center (hold last position) get one label, not three stacked.
      const c0 = b.horizons[0]?.xy;
      const concentric = b.horizons.every((h) => c0 && h.xy[0] === c0[0] && h.xy[1] === c0[1]);
      const outer = b.horizons[b.horizons.length - 1];
      for (const h of b.horizons) {
        const [hx, hy] = this.px(h.xy);
        ctx.strokeStyle = this.guessColor;
        ctx.globalAlpha = 0.7;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        if (h.polygon && h.polygon.length > 2) {
          h.polygon.forEach((p, i) => {
            const [qx, qy] = this.px(p);
            if (i === 0) ctx.moveTo(qx, qy);
            else ctx.lineTo(qx, qy);
          });
          ctx.closePath();
        } else {
          ctx.arc(hx, hy, h.radius_m * this.scale, 0, Math.PI * 2);
        }
        ctx.stroke();
        ctx.globalAlpha = 1;
        // How far the region reaches above its center, for placing the label.
        const reach = h.polygon ? Math.max(...h.polygon.map((p) => p[1])) - h.xy[1] : h.radius_m;
        if (concentric && h !== outer) continue;
        const text = concentric ? b.horizons.map((k) => `+${k.dt}`).join(" / ") + "s" : `+${h.dt}s`;
        if (concentric) {
          // Up and to the right, clear of the "last seen" label on the left.
          this.label(text, [h.xy[0] + h.radius_m + 0.2, h.xy[1] + 1.0], this.guessColor, fontPx * 0.85, "left");
        } else {
          this.label(text, [h.xy[0], h.xy[1] + reach + 0.35], this.guessColor, fontPx * 0.85, "center");
        }
      }
      // Where the guess says the cyclist is right now.
      const dt = Math.min(f.t - b.t_freeze, b.path[b.path.length - 1][0] - b.t_freeze);
      const g = this.guessAt(b, dt);
      this.disc(g, 5, this.guessColor);
      // Last sighting.
      const [lx, ly] = this.px(lastSeen);
      ctx.strokeStyle = COLORS.text;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(lx, ly, 7, 0, Math.PI * 2);
      ctx.stroke();
      this.label("last seen", [lastSeen[0] - 0.5, lastSeen[1] + 1.1], COLORS.text, fontPx * 0.85, "right");
      if (!visibleNow) this.line(map.observer, lastSeen, COLORS.lost, 1.5, [4, 4]);
    }

    // Truth: only exists in this frame after Reveal.
    if (f.truth) {
      const hiddenTruth: XY[][] = [];
      let run: XY[] = [];
      for (let i = 0; i < f.truth.length; i++) {
        if (!obs.mask[i]) {
          if (run.length === 0 && i > 0) run.push(f.truth[i - 1]);
          run.push(f.truth[i]);
        } else if (run.length) {
          run.push(f.truth[i]);
          hiddenTruth.push(run);
          run = [];
        }
      }
      if (run.length) hiddenTruth.push(run);
      for (const r of hiddenTruth) this.polyline(r, COLORS.truth, 3);
      if (!visibleNow) {
        const p = f.truth[f.index];
        const [x, y] = this.px(p);
        ctx.strokeStyle = COLORS.truth;
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.arc(x, y, 7, 0, Math.PI * 2);
        ctx.stroke();
        this.label("actual", [p[0], p[1] - 1.2], COLORS.truth, fontPx * 0.85, "center");
      }
    }

    // Cyclist, only when the camera can see them.
    if (visibleNow && nowXY) {
      this.line(map.observer, nowXY, COLORS.sight, 1.5);
      this.disc(nowXY, 7, COLORS.seen);
    }
  }

  /** Position on the predicted path dt seconds after the freeze, linearly interpolated. */
  guessAt(b: Baseline, dt: number): XY {
    const t = b.t_freeze + Math.max(0, dt);
    const path = b.path;
    for (let k = 1; k < path.length; k++) {
      if (path[k][0] >= t) {
        const [t0, x0, y0] = path[k - 1];
        const [t1, x1, y1] = path[k];
        const u = t1 > t0 ? (t - t0) / (t1 - t0) : 0;
        return [x0 + (x1 - x0) * u, y0 + (y1 - y0) * u];
      }
    }
    const last = path[path.length - 1];
    return [last[1], last[2]];
  }

  /** Darken what a convex shape hides from the observer. */
  private shadow(observer: XY, corners: XY[]): void {
    // Angles measured from the direction to the shape's center, so they never wrap.
    const cx = corners.reduce((s, p) => s + p[0], 0) / corners.length;
    const cy = corners.reduce((s, p) => s + p[1], 0) / corners.length;
    const base = Math.atan2(cy - observer[1], cx - observer[0]);
    const wrap = (a: number) => Math.atan2(Math.sin(a - base), Math.cos(a - base));
    const angle = (p: XY) => wrap(Math.atan2(p[1] - observer[1], p[0] - observer[0]));
    const sorted = [...corners].sort((a, c) => angle(a) - angle(c));
    const lo = sorted[0];
    const hi = sorted[sorted.length - 1];
    const far = (p: XY): XY => {
      const dx = p[0] - observer[0];
      const dy = p[1] - observer[1];
      const k = 200 / Math.hypot(dx, dy);
      return [observer[0] + dx * k, observer[1] + dy * k];
    };
    const poly = [lo, far(lo), far(hi), hi].map((p) => this.px(p));
    const ctx = this.ctx;
    ctx.fillStyle = COLORS.shadow;
    ctx.beginPath();
    ctx.moveTo(poly[0][0], poly[0][1]);
    for (const [x, y] of poly.slice(1)) ctx.lineTo(x, y);
    ctx.closePath();
    ctx.fill();
  }

  private disc(p: XY, r: number, color: string): void {
    const [x, y] = this.px(p);
    this.ctx.fillStyle = color;
    this.ctx.beginPath();
    this.ctx.arc(x, y, r, 0, Math.PI * 2);
    this.ctx.fill();
  }

  private line(a: XY, b: XY, color: string, width: number, dash: number[] = []): void {
    this.polyline([a, b], color, width, dash);
  }

  private polyline(pts: XY[], color: string, width: number, dash: number[] = []): void {
    if (pts.length < 2) return;
    const ctx = this.ctx;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.lineJoin = "round";
    ctx.setLineDash(dash);
    ctx.beginPath();
    const [x0, y0] = this.px(pts[0]);
    ctx.moveTo(x0, y0);
    for (const p of pts.slice(1)) {
      const [x, y] = this.px(p);
      ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
  }

  private label(text: string, at: XY, color: string, size: number, align: CanvasTextAlign): void {
    const ctx = this.ctx;
    const [x, y] = this.px(at);
    ctx.font = `${size}px system-ui, sans-serif`;
    ctx.textAlign = align;
    ctx.textBaseline = "middle";
    ctx.fillStyle = color;
    ctx.fillText(text, x, y);
  }
}

function rectCorners(b: { x_min: number; y_min: number; x_max: number; y_max: number }): XY[] {
  return [
    [b.x_min, b.y_min],
    [b.x_max, b.y_min],
    [b.x_max, b.y_max],
    [b.x_min, b.y_max],
  ];
}
