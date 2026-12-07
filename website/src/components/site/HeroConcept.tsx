import { useId } from "react";
import {
  DiagramClip,
  DiagramPlayback,
  DiagramSurface,
  Flow,
  FilmFrame,
  palette,
} from "../shared/DiagramPrimitives";
import { useAmbientMotion } from "../../lib/animation";

const media = [
  { name: "RGB video", color: palette.rgb, frames: "rgb" },
  { name: "Action video", color: palette.action, frames: "action" },
  { name: "Point-map video", color: palette.geometry, frames: "point-map" },
];
const x = (i: number) => 82 + i * 62;
const top = (i: number) => 42 + Math.cos((i * Math.PI) / 4) * 7;
const bottom = (i: number) => 247 - Math.cos((i * Math.PI) / 4) * 7;
const curve = (i: number, k: number) =>
  `M${x(i)} ${top(i) + 11} C${x(i)} 117 ${x(k)} 176 ${x(k)} ${bottom(k) - 11}`;

/** An illustrative shared generation field, followed by the action decoder. */
export default function HeroConcept() {
  const id = useId().replace(/:/g, "");
  const player = useAmbientMotion();
  return (
    <DiagramPlayback player={player}>
      <div className="cover-illustration" ref={player.containerRef}>
        <div
          className="cover-modality-line"
          aria-label="A shared representation for vision, action and geometry"
        >
          <span>
            <i />
            Vision
          </span>
          <b>·</b>
          <span>
            <i />
            Action
          </span>
          <b>·</b>
          <span>
            <i />
            Geometry
          </span>
        </div>
        <DiagramSurface width={660} height={500}>
          <svg
            viewBox="0 0 660 500"
            className="cover-diagram"
            role="img"
            aria-label="One shared Video DiT generates RGB, action, and point-map videos. The action video is decoded into robot commands."
          >
            <defs>
              <filter
                id={`${id}-noise`}
                x="0%"
                y="0%"
                width="100%"
                height="100%"
              >
                <feTurbulence
                  type="fractalNoise"
                  baseFrequency=".72"
                  numOctaves="2"
                  seed="12"
                />
                <feColorMatrix type="saturate" values=".18" />
                <feComposite in2="SourceGraphic" operator="in" />
              </filter>
              <radialGradient id={`${id}-text-clear`}>
                <stop offset="0" stopColor="black" />
                <stop offset=".62" stopColor="black" />
                <stop offset="1" stopColor="white" />
              </radialGradient>
              <mask
                id={`${id}-field-mask`}
                x="0"
                y="0"
                width="660"
                height="290"
                maskUnits="userSpaceOnUse"
                style={{ maskType: "luminance" }}
              >
                <rect width="660" height="290" fill="white" />
                <ellipse
                  cx="330"
                  cy="145"
                  rx="273"
                  ry="79"
                  fill={`url(#${id}-text-clear)`}
                />
              </mask>
            </defs>
            <text
              x="330"
              y="12"
              textAnchor="middle"
              className="cover-flow-note"
            >
              Observed context + noisy video latents
            </text>
            <g mask={`url(#${id}-field-mask)`}>
              {[0, 4, 8].flatMap((source, j) =>
                Array.from({ length: 9 }, (_, target) => (
                  <path
                    key={`${source}-${target}`}
                    d={curve(source, target)}
                    fill="none"
                    stroke={media[j].color}
                    strokeWidth="1.5"
                    strokeOpacity=".24"
                  />
                )),
              )}
              {[
                [0, 6],
                [0, 2],
                [4, 0],
                [4, 7],
                [8, 3],
                [8, 8],
              ].map(([source, target], i) => (
                <Flow
                  key={`${source}-${target}`}
                  color={media[Math.floor(i / 2)].color}
                  d={curve(source, target)}
                  arrowhead={false}
                />
              ))}
            </g>
            <text
              x="330"
              y="160"
              textAnchor="middle"
              className="cover-model-name"
            >
              Shared Video DiT
            </text>
            <text
              x="330"
              y="185"
              textAnchor="middle"
              className="cover-flow-note"
            >
              Denoise all modalities together
            </text>
            {Array.from({ length: 9 }, (_, i) => (
              <g key={i}>
                {[top(i), bottom(i)].map((y, j) => (
                  <rect
                    key={j}
                    x={x(i) - 22}
                    y={y - 11}
                    width="44"
                    height="22"
                    rx="8"
                    fill={media[i % 3].color}
                  />
                ))}
                {i > 2 && (
                  <rect
                    x={x(i) - 22}
                    y={top(i) - 11}
                    width="44"
                    height="22"
                    rx="8"
                    fill="#c2cfd7"
                    filter={`url(#${id}-noise)`}
                    opacity=".4"
                  />
                )}
              </g>
            ))}
            {media.map((m, i) => {
              const center = 135 + i * 195;
              const start = x(i + 3);
              return (
                <Flow
                  key={m.name}
                  color={m.color}
                  d={`M${start} ${bottom(i + 3) + 12} C${start} 285 ${center} 279 ${center} 306`}
                  width={2.6}
                />
              );
            })}
            <text
              x="330"
              y="291"
              textAnchor="middle"
              className="cover-flow-note cover-vae-note"
            >
              Frozen VAE · decode clean video
            </text>
            <FilmFrame
              x={36}
              y={311}
              width={588}
              height={112}
              color={[palette.rgb, palette.action, palette.geometry]}
            />
            {media.map((m, i) => (
              <g key={m.name}>
                <DiagramClip
                  x={55 + i * 195}
                  y={326}
                  width={160}
                  height={82}
                  frames={m.frames}
                  poster={`/media/method/${m.frames}-0.webp`}
                  round={5}
                />
                <text
                  x={135 + i * 195}
                  y="446"
                  textAnchor="middle"
                  className="cover-stream-name"
                  fill={m.color}
                >
                  {m.name}
                </text>
              </g>
            ))}
            <Flow
              d="M330 456 C330 463 334 467 340 470"
              color={palette.action}
              width={2.6}
            />
            <text
              x="259"
              y="490"
              textAnchor="end"
              className="cover-decode-label"
            >
              Decode
            </text>
            <g
              transform="translate(274 472)"
              fill="none"
              stroke="#252525"
              strokeWidth="2.3"
              strokeLinejoin="round"
              strokeLinecap="round"
            >
              <path d="M14 0V7M5 7H23M5 7V18L11 23M23 7V18L17 23M10 1H18" />
            </g>
            <text x="310" y="491" className="cover-action-label">
              Robot actions
            </text>
          </svg>
        </DiagramSurface>
      </div>
    </DiagramPlayback>
  );
}
