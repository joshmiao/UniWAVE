import type { RefObject } from "react";
import { Vector3, type Camera } from "three";

const orientations = new WeakMap<
  SVGSVGElement,
  { x: number; y: number; z: number; w: number; cameraSpace: boolean }
>();

export function orientCompass(
  svg: SVGSVGElement | null,
  camera: Camera,
  cameraSpace = false,
) {
  if (!svg) return;
  const { x, y, z, w } = camera.quaternion;
  const previous = orientations.get(svg);
  if (
    previous?.x === x &&
    previous.y === y &&
    previous.z === z &&
    previous.w === w &&
    previous.cameraSpace === cameraSpace
  )
    return;
  orientations.set(svg, { x, y, z, w, cameraSpace });
  const inverse = camera.quaternion.clone().invert();
  const directions = [
    [1, 0, 0],
    [0, cameraSpace ? -1 : 1, 0],
    [0, 0, cameraSpace ? -1 : 1],
  ];
  const labels: { x: number; y: number }[] = [];
  const projected = directions.map((xyz, i) => {
    const v = new Vector3(...xyz).applyQuaternion(inverse);
    const x = 48 + v.x * 29,
      y = 48 - v.y * 29;
    const length = Math.hypot(v.x, v.y);
    const ux = length > 0.01 ? v.x / length : 0;
    const uy = length > 0.01 ? -v.y / length : -1;
    let tx = x + ux * 13,
      ty = y + uy * 13;
    labels.forEach((other) => {
      if (Math.hypot(tx - other.x, ty - other.y) < 17) {
        tx += uy * 13;
        ty -= ux * 13;
      }
    });
    tx = Math.max(9, Math.min(87, tx));
    ty = Math.max(9, Math.min(87, ty));
    labels.push({ x: tx, y: ty });
    return { i, v, x, y, ux, uy, tx, ty };
  });
  projected
    .sort((a, b) => a.v.z - b.v.z)
    .forEach(({ i, v, x, y, ux, uy, tx, ty }) => {
      const group = svg.querySelector<SVGGElement>(`[data-axis="${i}"]`)!;
      const [line, arrow, text] = Array.from(group.children);
      line.setAttribute("x2", String(x));
      line.setAttribute("y2", String(y));
      line.setAttribute("stroke-dasharray", v.z < -0.15 ? "3 2.5" : "none");
      arrow.setAttribute(
        "d",
        `M${x - ux * 6 - uy * 3} ${y - uy * 6 + ux * 3}L${x} ${y}L${x - ux * 6 + uy * 3} ${y - uy * 6 - ux * 3}`,
      );
      text.setAttribute("x", String(tx));
      text.setAttribute("y", String(ty));
      svg.appendChild(group);
    });
}

export function AxisCompass({
  compassRef,
  label = "Coordinate directions",
}: {
  compassRef: RefObject<SVGSVGElement | null>;
  label?: string;
}) {
  return (
    <svg
      ref={compassRef}
      className="axis-compass"
      viewBox="0 0 96 96"
      role="img"
      aria-label={label}
    >
      <circle cx="48" cy="48" r="2.5" fill="#596f80" />
      {[
        ["X", "#df3654"],
        ["Y", "#009c70"],
        ["Z", "#2776e5"],
      ].map(([name, color], i) => (
        <g key={name} data-axis={i}>
          <line
            x1="48"
            y1="48"
            x2="48"
            y2="48"
            stroke={color}
            strokeWidth="2.4"
            strokeLinecap="round"
          />
          <path
            fill="none"
            stroke={color}
            strokeWidth="2.4"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          <text
            x="48"
            y="48"
            fill={color}
            stroke="#f7faff"
            strokeWidth="3.5"
            paintOrder="stroke"
            textAnchor="middle"
            dominantBaseline="central"
            fontFamily="Inter, sans-serif"
            fontSize="14"
            fontWeight="750"
          >
            {name}
          </text>
        </g>
      ))}
    </svg>
  );
}
