import { asset } from "../lib/assets";
/** Browser manifest generated from the supplied, immutable research exports. */
export type Mode = "policy" | "acwm" | "idm";
export type Camera = "head" | "left_wrist" | "right_wrist";
export interface CaseSummary {
  id: string;
  mode: Mode;
  taskId: string;
  title: string;
  caseId: string;
  instruction: string;
  category: string;
  sourceGroup: string;
  sourceLabel: string;
  poster: string;
  detailUrl: string;
  hasPredictedGeometry: boolean;
  cameras: Camera[];
  models: string[];
  outcome: string;
}
export interface TimelineSample {
  sample_index: number;
  t_s: number | null;
  role: string;
  valid: boolean;
  [key: string]: string | number | boolean | null;
}
export interface MediaStream {
  id: string;
  url: string;
  poster?: string;
  kind: "rgb" | "action" | "pointmap_preview" | "error";
  camera: string | null;
  role: string;
  model: string;
  fps: number;
  frameCount: number;
  firstFrameRole?: string;
  timeline: TimelineSample[];
  resolution?: number[];
}
export interface CloudFrame {
  url: string;
  count: number;
  t: number | null;
  nominalT: number;
  sourceOffset: number;
  valid: boolean;
}
export interface GeometryStream {
  id: string;
  camera: Camera;
  role: "prediction" | "ground_truth";
  model: string;
  colorSource: string;
  coordinateFrame: string;
  format: "float32-xyzrgb-interleaved";
  compression?: "gzip";
  samplingStride?: number;
  frames: CloudFrame[];
  bounds: number[][];
}
export interface Trajectory {
  id: string;
  label: string;
  model: string;
  role: string;
  t: number[];
  position: number[][][];
  quaternion: number[][][];
  gripper: number[][];
  valid: boolean[][];
  native: number[][];
  validity?: Record<string, boolean[] | boolean[][]>;
  strictAdmissible?: boolean[][];
  issueT?: number[];
  endpointT?: number[];
}
export interface ExecutionTimeline {
  frame_index: number[];
  t_s: (number | null)[];
  [key: string]: unknown;
}
export interface CaseDetail extends CaseSummary {
  streams: MediaStream[];
  geometry: GeometryStream[];
  trajectories: Trajectory[];
  predictionWindows: Record<string, unknown>[];
  missing: { asset: string; status: string; reason: string }[];
  notes: string[];
  actionSemantics: Record<string, unknown>;
  pointmapSemantics: Record<string, unknown>;
  calibration: Record<string, unknown>;
  executionTimeline?: ExecutionTimeline;
}
export interface RealClip {
  id: string;
  taskId: string;
  title: string;
  condition: string;
  url: string;
  poster: string;
  duration: number;
  playbackSpeed: number;
  crop: number[];
  model: string;
  outcome: string;
  notes: string;
}
export async function loadCases(): Promise<CaseSummary[]> {
  return fetch(asset("/data/cases.json")).then((r) => {
    if (!r.ok) throw new Error("Case catalog unavailable");
    return r.json();
  });
}
export async function loadCase(url: string): Promise<CaseDetail> {
  return fetch(asset(url) + "?v=dense-clouds-2", { cache: "no-cache" }).then(
    (r) => {
      if (!r.ok) throw new Error("Case data unavailable");
      return r.json();
    },
  );
}
export async function loadRealClips(): Promise<RealClip[]> {
  return fetch(asset("/data/real-robot.json")).then((r) => r.json());
}
