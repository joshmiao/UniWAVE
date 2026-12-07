/** Interactive, synthetic illustration of the paper's geometric action codec. */
export type Vec3 = [number, number, number];
export type Pose = { position: Vec3; rotation: Vec3; gripper: number };
export type Pixel = [number, number];
export const PATCH_WIDTH = 106;
export const PATCH_HEIGHT = 48;
export const MARKER_LENGTH = 0.14;
export const WORKSPACE = { min: -0.5, max: 0.5 };
export const PLANES = [
  { name: "XY", axes: [0, 1] as const },
  { name: "YZ", axes: [1, 2] as const },
  { name: "ZX", axes: [2, 0] as const },
];
export const MARKER_COLORS = ["#ff3658", "#00c977", "#3578ff"];
export const DEFAULT_POSE: Pose = {
  position: [0.04, -0.06, 0.02],
  rotation: [20, -25, 35],
  gripper: 0.65,
};
export const clampPosition = (v: number) => Math.max(-0.24, Math.min(0.24, v));
export const add = (a: Vec3, b: Vec3): Vec3 =>
  a.map((v, i) => v + b[i]) as Vec3;
export const subtract = (a: Vec3, b: Vec3): Vec3 =>
  a.map((v, i) => v - b[i]) as Vec3;
export const scale = (a: Vec3, s: number): Vec3 => a.map((v) => v * s) as Vec3;
export const dot = (a: Vec3, b: Vec3) => a.reduce((s, v, i) => s + v * b[i], 0);
export const normalize = (a: Vec3): Vec3 =>
  scale(a, 1 / Math.max(Math.hypot(...a), 1e-8));
export const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];

/** R = Rz(yaw) Ry(pitch) Rx(roll), returned as columns. */
export function rotationColumns(degrees: Vec3): Vec3[] {
  const [a, b, c] = degrees.map((v) => (v * Math.PI) / 180);
  const ca = Math.cos(a),
    sa = Math.sin(a),
    cb = Math.cos(b),
    sb = Math.sin(b),
    cc = Math.cos(c),
    sc = Math.sin(c);
  return [
    [cc * cb, sc * cb, -sb],
    [cc * sb * sa - sc * ca, sc * sb * sa + cc * ca, cb * sa],
    [cc * sb * ca + sc * sa, sc * sb * ca - cc * sa, cb * ca],
  ];
}
export function poseMarkers(pose: Pose): Vec3[] {
  const columns = rotationColumns(pose.rotation);
  return [
    pose.position,
    add(pose.position, scale(columns[0], MARKER_LENGTH)),
    add(pose.position, scale(columns[1], MARKER_LENGTH)),
  ];
}
/** Rotate the whole orthonormal frame so the chosen endpoint follows the drag. */
export function movePoseMarker(pose: Pose, marker: number, target: Vec3): Pose {
  if (marker === 0)
    return { ...pose, position: target.map(clampPosition) as Vec3 };
  if (marker !== 1 && marker !== 2) return pose;
  const delta = subtract(target, pose.position);
  if (Math.hypot(...delta) < 1e-5) return pose;
  const columns = rotationColumns(pose.rotation);
  const source = columns[marker - 1];
  const direction = normalize(delta);
  const cosine = Math.max(-1, Math.min(1, dot(source, direction)));
  if (cosine > 1 - 1e-10) return pose;
  const turn = cross(source, direction);
  const sine = Math.hypot(...turn);
  const axis =
    sine > 1e-7 ? scale(turn, 1 / sine) : columns[marker === 1 ? 1 : 0];
  const rotated = columns.map((column) =>
    add(
      add(scale(column, cosine), scale(cross(axis, column), sine)),
      scale(axis, dot(axis, column) * (1 - cosine)),
    ),
  );
  const pitch = Math.asin(Math.max(-1, Math.min(1, -rotated[0][2])));
  const singular = Math.abs(Math.cos(pitch)) < 1e-7;
  const roll = singular ? 0 : Math.atan2(rotated[1][2], rotated[2][2]);
  const yaw = singular
    ? Math.atan2(-rotated[1][0], rotated[1][1])
    : Math.atan2(rotated[0][1], rotated[0][0]);
  return {
    ...pose,
    rotation: [roll, pitch, yaw].map((v) => (v * 180) / Math.PI) as Vec3,
  };
}
export function projectMarker(marker: Vec3, plane: number): Pixel {
  const [a, b] = PLANES[plane].axes;
  return [(marker[a] - WORKSPACE.min) * 105, (marker[b] - WORKSPACE.min) * 47];
}
export type Patch = {
  pixels: Uint8ClampedArray;
  centers: Pixel[];
  background: number;
  gripper: number;
};

export function encodePatch(
  markers: Vec3[],
  gripper: number,
  plane: number,
): Uint8ClampedArray {
  const centers = markers.map((p) => projectMarker(p, plane));
  const pixels = new Uint8ClampedArray(PATCH_WIDTH * PATCH_HEIGHT * 4);
  const background = 0.25 * gripper;
  // Reuse each distance without changing arithmetic order or byte rounding.
  const horizontal = new Float64Array(PATCH_WIDTH);
  centers.forEach(([cx, cy], channel) => {
    for (let x = 0; x < PATCH_WIDTH; x++) horizontal[x] = (x - cx) ** 2;
    for (let y = 0; y < PATCH_HEIGHT; y++) {
      const vertical = (y - cy) ** 2;
      for (let x = 0; x < PATCH_WIDTH; x++) {
        const index = (y * PATCH_WIDTH + x) * 4;
        const gaussian = Math.exp(-(horizontal[x] + vertical) / 18);
        pixels[index + channel] =
          255 *
          (channel === 2 ? background + (1 - background) * gaussian : gaussian);
      }
    }
  });
  for (let index = 3; index < pixels.length; index += 4) pixels[index] = 255;
  return pixels;
}
export function readPatch(pixels: Uint8ClampedArray): Patch {
  // Pixels are bytes: an exact histogram gives the same percentile as sorting
  // every pixel, with no large intermediate arrays during a drag.
  const count = PATCH_WIDTH * PATCH_HEIGHT;
  const histogram = new Uint32Array(256);
  for (let i = 2; i < pixels.length; i += 4) histogram[pixels[i]]++;
  const rank = Math.floor((count - 1) * 0.2);
  let accumulated = 0;
  let blueLevel = 0;
  for (; blueLevel < 255; blueLevel++) {
    accumulated += histogram[blueLevel];
    if (accumulated > rank) break;
  }
  const background = blueLevel / 255;
  const centers: Pixel[] = [0, 1, 2].map((channel) => {
    const baseline = channel === 2 ? blueLevel : 0;
    let peak = 0;
    for (let i = channel; i < pixels.length; i += 4)
      peak = Math.max(peak, pixels[i] - baseline);
    const threshold = peak * 0.2;
    let weight = 0,
      x = 0,
      y = 0;
    for (let i = 0; i < count; i++) {
      const value = Math.max(0, pixels[i * 4 + channel] - baseline);
      if (value < threshold) continue;
      weight += value;
      x += value * (i % PATCH_WIDTH);
      y += value * Math.floor(i / PATCH_WIDTH);
    }
    return [x / Math.max(weight, 1e-8), y / Math.max(weight, 1e-8)] as Pixel;
  });
  return {
    pixels,
    centers,
    background,
    gripper: Math.max(0, Math.min(1, background / 0.25)),
  };
}
export type Fusion = {
  horizontal: number;
  vertical: number;
  value: number;
  horizontalPlane: string;
  verticalPlane: string;
};
export function fuseCoordinate(
  patches: Patch[],
  marker: number,
  axis: number,
): Fusion {
  const horizontalPlane = PLANES.findIndex((p) => p.axes[0] === axis);
  const verticalPlane = PLANES.findIndex((p) => p.axes[1] === axis);
  const horizontal =
    patches[horizontalPlane].centers[marker][0] / 105 + WORKSPACE.min;
  const vertical =
    patches[verticalPlane].centers[marker][1] / 47 + WORKSPACE.min;
  return {
    horizontal,
    vertical,
    value: (105 ** 2 * horizontal + 47 ** 2 * vertical) / (105 ** 2 + 47 ** 2),
    horizontalPlane: PLANES[horizontalPlane].name,
    verticalPlane: PLANES[verticalPlane].name,
  };
}
export function decodePose(patches: Patch[]) {
  const markers = [0, 1, 2].map(
    (marker) =>
      [0, 1, 2].map(
        (axis) => fuseCoordinate(patches, marker, axis).value,
      ) as Vec3,
  );
  const r1 = normalize(subtract(markers[1], markers[0]));
  const delta = subtract(markers[2], markers[0]);
  const r2 = normalize(subtract(delta, scale(r1, dot(r1, delta))));
  return {
    position: markers[0],
    markers,
    columns: [r1, r2, cross(r1, r2)],
    gripper: patches.reduce((s, p) => s + p.gripper, 0) / 3,
  };
}
export function codecRoundTrip(pose: Pose) {
  const markers = poseMarkers(pose);
  const patches = PLANES.map((_, plane) =>
    readPatch(encodePatch(markers, pose.gripper, plane)),
  );
  const decoded = decodePose(patches);
  const truth = rotationColumns(pose.rotation);
  const cosine =
    (truth.reduce((sum, col, i) => sum + dot(col, decoded.columns[i]), 0) - 1) /
    2;
  return {
    markers,
    patches,
    decoded,
    positionError:
      Math.hypot(...subtract(pose.position, decoded.position)) * 1000,
    angleError: (Math.acos(Math.max(-1, Math.min(1, cosine))) * 180) / Math.PI,
  };
}
