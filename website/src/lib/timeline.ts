import type {
  CaseDetail,
  CloudFrame,
  ExecutionTimeline,
  GeometryStream,
  MediaStream,
  TimelineSample,
  Trajectory,
} from "../data/cases";

/** All clocks remain separate. No nearest-frame interpolation or horizon clamping. */
export interface WindowSample {
  index: number;
  sourceOffset: number;
  nominalTime: number;
  sourceTime: number | null;
  /** Policy physical time exists only inside the same-command executed prefix. */
  matchedPhysicalTime: number | null;
  matchedExecution: boolean | null;
  label: string;
}
const finite = (v: unknown): v is number =>
  typeof v === "number" && Number.isFinite(v);
const numberOrNull = (v: unknown): number | null => (finite(v) ? v : null);
/** Covers source float32 simulator-clock drift (~6e-8 s), not a sampling interval. */
const TIME_EPSILON = 1e-5;

export function getWindowSamples(detail: CaseDetail): WindowSample[] {
  const anchor =
    detail.streams.find(
      (s) =>
        s.kind === "rgb" &&
        s.camera === "head" &&
        s.role !== "executed" &&
        s.model === "uniwave",
    ) ??
    detail.streams.find(
      (s) => s.kind === "rgb" && s.camera === "head" && s.role !== "executed",
    );
  if (!anchor) return [];
  const window = detail.predictionWindows[0];
  const offsets = Array.isArray(window?.prediction_offsets)
    ? window.prediction_offsets
    : [];
  const matched = Array.isArray(window?.GT_matched_offsets)
    ? window.GT_matched_offsets
    : [];
  const reference = detail.geometry.find(
    (g) => g.camera === "head" && g.role === "ground_truth",
  );
  return [...anchor.timeline]
    .sort((a, b) => a.sample_index - b.sample_index)
    .map((row) => {
      const index = row.sample_index;
      const nominalTime =
        numberOrNull(row.playback_t_s) ??
        numberOrNull(row.nominal_window_t_s) ??
        numberOrNull(row.t_s_nominal);
      // A missing clock is absent evidence, not permission to infer it from clip duration.
      if (nominalTime === null)
        throw new Error(`Missing nominal sample clock: ${detail.id}/${index}`);
      const sourceOffset =
        numberOrNull(offsets[index]) ?? numberOrNull(row.control_step);
      if (sourceOffset === null)
        throw new Error(`Missing source offset: ${detail.id}/${index}`);
      const matchedExecution =
        detail.mode === "policy" ? matched.includes(sourceOffset) : null;
      const referenceFrame = reference?.frames.find(
        (f) => f.sourceOffset === sourceOffset,
      );
      return {
        index,
        sourceOffset,
        nominalTime,
        sourceTime: numberOrNull(row.t_s),
        matchedExecution,
        matchedPhysicalTime:
          detail.mode === "policy" && matchedExecution && referenceFrame?.valid
            ? numberOrNull(referenceFrame.t)
            : null,
        // PM at offset zero is already predicted, so never call the entire frame a condition.
        label:
          index === 0
            ? "Window anchor · roles differ by stream"
            : detail.mode === "idm"
              ? `Observed sample ${index}`
              : `Target sample ${index}`,
      };
    });
}

export interface MediaSampleSelection {
  available: boolean;
  frameIndex: number | null;
  playbackTime: number | null;
  sourceTime: number | null;
  role: string;
  row?: TimelineSample;
  reason?: string;
}
export function getMediaSample(
  stream: MediaStream,
  sample: WindowSample,
  execution?: ExecutionTimeline,
): MediaSampleSelection {
  if (stream.role === "executed") {
    // Resolve only the same-query executed prefix by its recorded physical clock.
    // Replanned footage is not a reference for this query's remaining predictions.
    const rowIndex =
      sample.matchedExecution && finite(sample.matchedPhysicalTime)
        ? (execution?.t_s.findIndex(
            (t) =>
              finite(t) &&
              Math.abs(t - sample.matchedPhysicalTime!) <= TIME_EPSILON,
          ) ?? -1)
        : -1;
    const frameIndex = execution?.frame_index[rowIndex];
    if (
      finite(frameIndex) &&
      Number.isInteger(frameIndex) &&
      frameIndex >= 0 &&
      frameIndex < stream.frameCount &&
      stream.fps > 0
    )
      return {
        available: true,
        frameIndex,
        playbackTime: frameIndex / stream.fps,
        sourceTime: numberOrNull(execution?.t_s[rowIndex]),
        role: stream.role,
      };
    return {
      available: false,
      frameIndex: null,
      playbackTime: null,
      sourceTime: null,
      role: stream.role,
      reason:
        sample.matchedExecution === false
          ? "This window’s execution ends at replanning."
          : "No matching execution frame.",
    };
  }
  const row = stream.timeline.find((r) => r.sample_index === sample.index);
  if (!row || !row.valid || sample.index >= stream.frameCount)
    return {
      available: false,
      frameIndex: null,
      playbackTime: null,
      sourceTime: null,
      role: stream.role,
    };
  const playbackTime =
    numberOrNull(row.playback_t_s) ??
    numberOrNull(row.nominal_window_t_s) ??
    row.sample_index / stream.fps;
  return {
    available: true,
    frameIndex: row.sample_index,
    playbackTime,
    sourceTime: numberOrNull(row.t_s),
    role: row.role,
    row,
  };
}

export function getCloudSample(
  stream: GeometryStream,
  sample: WindowSample,
): { frame?: CloudFrame; available: boolean; reason: string } {
  const frame = stream.frames.find(
    (f) => f.sourceOffset === sample.sourceOffset,
  );
  if (!frame)
    return {
      available: false,
      reason: "No saved point cloud at this source offset.",
    };
  if (!frame.valid || frame.count === 0 || !finite(frame.t))
    return {
      frame,
      available: false,
      reason:
        stream.role === "ground_truth" && sample.matchedExecution === false
          ? "No same-command reference after replanning; this is a forecast-only offset."
          : "No valid source geometry at this offset.",
    };
  return { frame, available: true, reason: "" };
}

export type TrajectoryClock = "endpoint" | "issue" | "native";
export interface TrajectorySampleSelection {
  index: number | null;
  time: number | null;
  clock: TrajectoryClock;
  arms: [number[] | null, number[] | null];
  reason: string;
}
export function getTrajectorySample(
  trajectory: Trajectory,
  sample: WindowSample,
  clock: TrajectoryClock = "endpoint",
): TrajectorySampleSelection {
  // Default endpoint semantics align targets with resulting observed samples. Requested-command issue timestamps are preserved separately.
  const times =
    clock === "endpoint"
      ? (trajectory.endpointT ?? trajectory.t)
      : clock === "issue"
        ? trajectory.issueT
        : trajectory.t;
  const target = sample.sourceTime;
  const noMatch = (reason: string): TrajectorySampleSelection => ({
    index: null,
    time: null,
    clock,
    arms: [null, null],
    reason,
  });
  if (!times || !finite(target)) return noMatch("This clock is not available.");
  const index = times.findIndex(
    (t) => finite(t) && Math.abs(t - target) <= TIME_EPSILON,
  );
  if (index < 0)
    return noMatch(
      sample.index === 0
        ? "No command target at the initial observation."
        : "No recorded sample at this time; the series is not extended or held.",
    );
  const arms = [0, 1].map((arm) => {
    const point = trajectory.position[index]?.[arm];
    return trajectory.valid[index]?.[arm] &&
      point?.length === 3 &&
      point.every(finite)
      ? point
      : null;
  }) as [number[] | null, number[] | null];
  return {
    index,
    time: times[index],
    clock,
    arms,
    reason: arms.every((p) => p === null)
      ? "Both arms are invalid at this source sample."
      : "",
  };
}

/** Preserve source indexing and gaps. A marker must use getTrajectorySample().arms, never a filtered-path index. */
export function getTrajectorySegments(
  trajectory: Trajectory,
  arm: 0 | 1,
): { xyz: number[][]; indices: number[] }[] {
  const segments: { xyz: number[][]; indices: number[] }[] = [];
  let current: { xyz: number[][]; indices: number[] } | undefined;
  trajectory.position.forEach((position, index) => {
    const point = position[arm];
    if (
      !trajectory.valid[index]?.[arm] ||
      point?.length !== 3 ||
      !point.every(finite)
    ) {
      current = undefined;
      return;
    }
    if (!current) {
      current = { xyz: [], indices: [] };
      segments.push(current);
    }
    current.xyz.push(point);
    current.indices.push(index);
  });
  return segments;
}
