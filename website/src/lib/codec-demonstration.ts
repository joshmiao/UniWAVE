import { DEFAULT_POSE } from "./action-codec.ts";
import type { Pose } from "./action-codec.ts";

const travelDuration = 5;
const settleDuration = 1.2;
const settleAt = travelDuration - settleDuration / 2;
export const CODEC_DEMO_DURATION = travelDuration + settleDuration / 2;

/** Keep the same pose path and endpoint, then coast to zero velocity. */
export function codecDemoTime(elapsed: number) {
  if (elapsed <= settleAt) return Math.max(0, elapsed);
  if (elapsed >= CODEC_DEMO_DURATION) return travelDuration;
  const t = (elapsed - settleAt) / settleDuration;
  // Integral of smoothstep's complementary velocity: 1 - 3t² + 2t³.
  return settleAt + settleDuration * (t - t ** 3 + t ** 4 / 2);
}

export function codecDemoPose(elapsed: number): Pose {
  const t = codecDemoTime(elapsed);
  return {
    position: [
      DEFAULT_POSE.position[0] + 0.11 * Math.sin(t * 0.6),
      DEFAULT_POSE.position[1] + 0.1 * Math.sin(t * 0.43),
      DEFAULT_POSE.position[2] + 0.14 * Math.sin(t * 0.18),
    ],
    rotation: [
      DEFAULT_POSE.rotation[0] + 45 * Math.sin(t * 0.34),
      DEFAULT_POSE.rotation[1] + 48 * Math.sin(t * 0.29),
      DEFAULT_POSE.rotation[2] + 70 * Math.sin(t * 0.27),
    ],
    gripper: DEFAULT_POSE.gripper + 0.3 * Math.sin(t * 0.64),
  };
}
