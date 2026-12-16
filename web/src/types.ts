// Shapes of the JSON bundles written by `python -m sim.export`.

export type XY = [number, number];

export interface Band {
  name: string;
  y_min: number;
  y_max: number;
}

export interface Blocker {
  kind: string;
  x_min: number;
  y_min: number;
  x_max: number;
  y_max: number;
}

/** A drawn area, such as a side street. Not used for line of sight. */
export interface Area {
  name: string;
  x_min: number;
  y_min: number;
  x_max: number;
  y_max: number;
}

/** Something that blocks the view and moves: one polygon per 10 Hz frame. */
export interface MovingBlocker {
  kind: string;
  polygons: XY[][];
}

export interface StaticMap {
  road_x: [number, number];
  bands: Band[];
  blockers: Blocker[];
  observer: XY;
  bike_lane_center_y: number;
  areas?: Area[];
}

/** What a predictor may see. Never contains truth. */
export interface Observed {
  schema_version: number;
  scene_id: string;
  source: string;
  label: string;
  location_group: string;
  track_id: string;
  clock_hz: number;
  units: string;
  static_local_map: StaticMap;
  observation: {
    timestamps: number[];
    visible_xy_or_null: (XY | null)[];
    mask: boolean[];
    moving_blockers?: MovingBlocker[];
  };
}

export interface Horizon {
  dt: number;
  xy: XY;
  radius_m: number;
  /** When present, the region is this polygon instead of the circle. */
  polygon?: XY[];
  calibrated: boolean;
}

export interface Baseline {
  predictor: string;
  freeze_index: number;
  t_freeze: number;
  history_s: number;
  velocity_xy: XY;
  path: [number, number, number][]; // [t, x, y]
  horizons: Horizon[];
}

export interface Predictions {
  schema_version: number;
  scene_id: string;
  baselines: Baseline[];
}

/** Evaluation section. Fetched only when the viewer presses Reveal. */
export interface Truth {
  schema_version: number;
  scene_id: string;
  evaluation: {
    maneuver: string;
    seed: number;
    truth_xy: XY[];
  };
}

export interface SceneIndex {
  schema_version: number;
  scenes: { scene_id: string; label: string }[];
}
