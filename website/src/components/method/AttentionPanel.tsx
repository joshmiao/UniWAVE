import { memo, useEffect, useRef } from "react";
import {
  DiagramSurface,
  Flow,
  palette,
  useDiagramPlaying,
} from "../shared/DiagramPrimitives";
const groups = [
  ["M", "0", "memory"],
  ["M", "1", "memory"],
  ["V", "0", "rgb"],
  ["A", "0", "action"],
  ["P", "0", "geometry"],
  ["V", "1:T", "rgb"],
  ["A", "1:T", "action"],
  ["P", "1:T", "geometry"],
];
export const attentionNames = [
  "Initial memory",
  "Recent memory",
  "Current RGB",
  "Current action",
  "Initial point map",
  "Future RGB",
  "Future actions",
  "Future point maps",
];
const color = (i: number) => palette[groups[i][2] as keyof typeof palette];
const fieldWidth = 620;
const fieldHeight = 374;
const inputY = 48;
const outputY = 344;
const portX = (i: number) => 44 + i * 76;
export const attentionAllowed = (q: number, k: number) =>
  q === 0 ? k === 0 : q === 1 ? k <= 1 : q === 2 || q === 3 ? k <= 3 : true;
/** Only moving marks are repainted; the connection diagram stays a static SVG. */
function AttentionParticles({
  query,
  active,
}: {
  query: number;
  active: boolean;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const elapsed = useRef(0);
  const playing = useDiagramPlaying() && active;
  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    const paths = groups.flatMap((_, k) => {
      if (!attentionAllowed(query, k)) return [];
      const sx = portX(k),
        ex = portX(query);
      let length = 0;
      const points = Array.from({ length: 97 }, (_, i) => {
        const t = i / 96,
          s = 1 - t;
        return {
          x:
            s ** 3 * sx + 3 * s * s * t * sx + 3 * s * t * t * ex + t ** 3 * ex,
          y:
            s ** 3 * inputY +
            3 * s * s * t * 164 +
            3 * s * t * t * 228 +
            t ** 3 * outputY,
          length: 0,
        };
      });
      points.forEach((p, i) => {
        if (i)
          length += Math.hypot(p.x - points[i - 1].x, p.y - points[i - 1].y);
        p.length = length;
      });
      return [0, 0.5].map((offset) => ({
        points,
        length,
        color: color(k),
        phase: k * 0.123 + offset,
      }));
    });
    let width = 1,
      height = 1,
      dpr = 1;
    const draw = () => {
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const scale = Math.min(width / fieldWidth, height / fieldHeight);
      ctx.setTransform(
        dpr * scale,
        0,
        0,
        dpr * scale,
        ((width - fieldWidth * scale) * dpr) / 2,
        ((height - fieldHeight * scale) * dpr) / 2,
      );
      paths.forEach((path) => {
        const progress = (elapsed.current / 3200 + path.phase) % 1;
        const distance = progress * path.length;
        let n = 1;
        while (n < 96 && path.points[n].length < distance) n++;
        const a = path.points[n - 1],
          b = path.points[n];
        const t = (distance - a.length) / Math.max(1e-6, b.length - a.length);
        const x = a.x + (b.x - a.x) * t,
          y = a.y + (b.y - a.y) * t;
        const alpha = Math.min(1, progress / 0.08, (1 - progress) / 0.12);
        if (alpha <= 0) return;
        ctx.save();
        ctx.translate(x, y);
        ctx.rotate(Math.atan2(b.y - a.y, b.x - a.x));
        ctx.globalAlpha = alpha;
        ctx.strokeStyle = path.color;
        ctx.fillStyle = path.color;
        ctx.lineWidth = 2.8;
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.beginPath();
        ctx.moveTo(-7, -5);
        ctx.lineTo(0, 0);
        ctx.lineTo(-7, 5);
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(-2, 0, 3.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      });
    };
    const resize = new ResizeObserver(() => {
      width = canvas.clientWidth;
      height = canvas.clientHeight;
      dpr = Math.min(devicePixelRatio || 1, 1.5);
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      draw();
    });
    resize.observe(canvas);
    let frame = 0,
      last = performance.now();
    const tick = (now: number) => {
      if (now - last >= 1000 / 30) {
        elapsed.current += Math.min(now - last, 100);
        last = now;
        draw();
      }
      frame = requestAnimationFrame(tick);
    };
    if (playing) frame = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(frame);
      resize.disconnect();
    };
  }, [query, playing]);
  return (
    <canvas ref={ref} className="attention-particles" aria-hidden="true" />
  );
}
export const AttentionField = memo(function AttentionField({
  query,
  active = true,
}: {
  query: number;
  active?: boolean;
}) {
  const x = portX;
  const path = (q: number, k: number) =>
    `M${x(k)} ${inputY}C${x(k)} 164 ${x(q)} 228 ${x(q)} ${outputY}`;
  return (
    <DiagramSurface width={fieldWidth} height={fieldHeight}>
      <svg
        viewBox={`0 0 ${fieldWidth} ${fieldHeight}`}
        className="attention-field"
        role="img"
        aria-label={`Joint attention: ${attentionNames[query].toLowerCase()} reads ${query === 0 ? "itself" : query === 1 ? "both memory frames" : query < 4 ? "memory and current observations" : "the full sequence"}.`}
      >
        <g>
          {groups.map((_, q) =>
            groups.map(
              (_, k) =>
                attentionAllowed(q, k) && (
                  <path
                    key={`${q}-${k}`}
                    d={path(q, k)}
                    fill="none"
                    stroke={color(k)}
                    strokeWidth="1"
                    opacity=".12"
                  />
                ),
            ),
          )}
          {groups.map(
            (_, k) =>
              attentionAllowed(query, k) && (
                <Flow
                  key={`${query}-${k}`}
                  d={path(query, k)}
                  color={color(k)}
                  animated={false}
                />
              ),
          )}
        </g>
        {groups.map(([name, time], i) => (
          <g key={i}>
            <text
              x={x(i)}
              y="22"
              textAnchor="middle"
              className="attention-port-label"
              fill={color(i)}
            >
              {name}
              <tspan dy="4" fontSize="12">
                {time}
              </tspan>
            </text>
            <rect
              x={x(i) - 17}
              y="36"
              width="34"
              height="12"
              rx="5"
              fill={color(i)}
              opacity={attentionAllowed(query, i) ? 1 : 0.25}
            />
            <rect
              x={x(i) - 17}
              y={outputY + 1}
              width="34"
              height="13"
              rx="5"
              fill={color(i)}
              opacity={i === query ? 1 : 0.3}
            />
            {i === query && (
              <rect
                x={x(i) - 21}
                y={outputY - 3}
                width="42"
                height="21"
                rx="8"
                fill="none"
                stroke={color(i)}
                strokeWidth="1.3"
                opacity=".6"
              />
            )}
          </g>
        ))}
      </svg>
      <AttentionParticles query={query} active={active} />
    </DiagramSurface>
  );
});
export const AttentionPanel = memo(function AttentionPanel({
  query,
  onQuery,
}: {
  query: number;
  onQuery: (q: number) => void;
}) {
  return (
    <div className="joint-attention-inset">
      <h4>Joint attention</h4>
      <svg
        viewBox="0 0 308 278"
        className="joint-attention-matrix"
        role="group"
        aria-label="Attention mask. Select a query row. Colored cells are visible keys; pale cells are masked."
      >
        {groups.map(([name, time], i) => (
          <g key={i}>
            <text
              x={59 + i * 32}
              y="21"
              textAnchor="middle"
              fill={color(i)}
              className="joint-token"
            >
              {name}
              <tspan dy="3" fontSize="9">
                {time}
              </tspan>
            </text>
            <text
              x="32"
              y={53 + i * 30}
              textAnchor="end"
              fill={color(i)}
              className="joint-token"
            >
              {name}
              <tspan dy="3" fontSize="9">
                {time}
              </tspan>
            </text>
          </g>
        ))}
        {groups.map((_, q) => (
          <g
            key={q}
            className="joint-query"
            tabIndex={0}
            role="button"
            aria-pressed={query === q}
            aria-label={`Inspect attention for ${attentionNames[q].toLowerCase()}`}
            onClick={() => onQuery(q)}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                onQuery(q);
              }
            }}
          >
            <rect
              x="40"
              y={32 + q * 30}
              width="259"
              height="29"
              rx="6"
              fill="#252525"
              opacity={query === q ? 0.055 : 0}
            />
            {groups.map((_, k) => (
              <rect
                key={k}
                x={46 + k * 32}
                y={36 + q * 30}
                width="25"
                height="21"
                rx="4"
                fill={attentionAllowed(q, k) ? color(k) : "#c6c8bf"}
                opacity={
                  attentionAllowed(q, k) ? (q === query ? 1 : 0.52) : 0.28
                }
              >
                <title>
                  {attentionNames[q]}{" "}
                  {attentionAllowed(q, k) ? "attends to" : "cannot attend to"}{" "}
                  {attentionNames[k].toLowerCase()}
                </title>
              </rect>
            ))}
          </g>
        ))}
      </svg>
    </div>
  );
});
