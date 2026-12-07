import type { Trajectory } from "../data/cases";

// One clock and one ramp for both arms and all compared trajectories.
export const TIME_COLORS = ["#245cff", "#00b89d", "#ffc400", "#f03959"];
export const TIME_GRADIENT = `linear-gradient(90deg, ${TIME_COLORS.join(", ")})`;
export const trajectoryTimes = (trajectory: Trajectory) =>
  trajectory.endpointT ?? trajectory.t;
export function trajectoryTimeExtent(
  trajectories: Trajectory[],
): [number, number] {
  const times = trajectories.flatMap((trajectory) =>
    trajectoryTimes(trajectory).filter(
      (time, index) =>
        Number.isFinite(time) && trajectory.valid[index]?.some(Boolean),
    ),
  );
  return times.length ? [Math.min(...times), Math.max(...times)] : [0, 0];
}
export function timeColor(time: number, [start, end]: [number, number]) {
  if (!Number.isFinite(time)) return "#697b88";
  const progress =
    end > start ? Math.max(0, Math.min(1, (time - start) / (end - start))) : 0;
  const interval = progress * (TIME_COLORS.length - 1);
  const index = Math.min(TIME_COLORS.length - 2, Math.floor(interval));
  const amount = interval - index;
  const channel = (color: string, offset: number) =>
    parseInt(color.slice(1 + offset * 2, 3 + offset * 2), 16);
  return (
    "#" +
    [0, 1, 2]
      .map((offset) =>
        Math.round(
          channel(TIME_COLORS[index], offset) * (1 - amount) +
            channel(TIME_COLORS[index + 1], offset) * amount,
        )
          .toString(16)
          .padStart(2, "0"),
      )
      .join("")
  );
}
