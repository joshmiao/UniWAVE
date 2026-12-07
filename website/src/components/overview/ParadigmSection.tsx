import { methodColors } from "../../lib/method-colors";
import { useState } from "react";
import { useAmbientMotion } from "../../lib/animation";
import {
  DiagramClip,
  DiagramPlayback,
  DiagramSurface,
  Flow,
  FilmFrame,
  palette,
} from "../shared/DiagramPrimitives";
import { dojoRows, twinCleanRows, twinFullRows } from "../../data/results";
import { LatencyComparison } from "./LatencyComparison";
import { useRowPopover } from "../shared/RowPopover";
import "../../styles/paradigm.css";

function ExpertDiagram({ unified }: { unified: boolean }) {
  const flow = (d: string, color: string) => <Flow d={d} color={color} />;
  const streams = unified
    ? [
        { x: 105, frames: "rgb", label: "RGB video", color: palette.rgb },
        {
          x: 275,
          frames: "action",
          label: "Action video",
          color: palette.action,
        },
        {
          x: 445,
          frames: "point-map",
          label: "Point-map video",
          color: palette.geometry,
        },
      ]
    : [{ x: 145, frames: "rgb", label: "RGB video", color: palette.rgb }];
  return (
    <DiagramSurface width={550} height={345}>
      <svg
        viewBox="0 0 550 345"
        className="paradigm-diagram"
        role="img"
        aria-label={
          unified
            ? "UniWAVE jointly generates RGB, action and point-map video with one shared Video DiT."
            : "Conventional WAMs use numerical actions, often with a separate action expert alongside a video model."
        }
      >
        {unified && (
          <FilmFrame
            x={37}
            y={3}
            width={476}
            height={105}
            color={[palette.rgb, palette.action, palette.geometry]}
          />
        )}
        {streams.map((m) => (
          <g key={m.frames}>
            {!unified && (
              <FilmFrame
                x={m.x - 68}
                y={3}
                width={136}
                height={105}
                color={m.color}
              />
            )}
            <DiagramClip
              x={m.x - 63}
              y={12}
              width={126}
              height={88}
              frames={m.frames}
              poster={`/media/method/${m.frames}-0.webp`}
              round={9}
            />
            <text
              x={m.x}
              y="125"
              textAnchor="middle"
              className="paradigm-output"
              fill={m.color}
            >
              {m.label}
            </text>
            {flow(`M${m.x} 166V137`, m.color)}
          </g>
        ))}
        {!unified && (
          <g>
            <path
              d="M351 81C370 77 380 58 399 63S434 22 457 31"
              stroke={palette.action}
              strokeWidth="3"
              fill="none"
              strokeLinecap="round"
            />
            <path
              d="M351 63C373 68 390 80 410 51S439 44 457 19"
              stroke={palette.action}
              strokeWidth="2"
              opacity=".3"
              fill="none"
              strokeLinecap="round"
            />
            <path d="M351 92H457" stroke="#a6b7bf" strokeWidth="1.5" />
            <text
              x="405"
              y="125"
              textAnchor="middle"
              className="paradigm-output"
              fill={palette.action}
            >
              Numerical actions
            </text>
            {flow("M405 166V137", palette.action)}
          </g>
        )}
        {unified ? (
          <g>
            <rect
              x="30"
              y="178"
              width="490"
              height="76"
              rx="19"
              fill="#cbdfea"
            />
            <text
              x="275"
              y="225"
              textAnchor="middle"
              className="paradigm-core-label"
            >
              Shared Video DiT
            </text>
          </g>
        ) : (
          <g>
            <rect
              x="30"
              y="178"
              width="222"
              height="76"
              rx="19"
              fill="#d3e3ed"
            />
            <rect
              x="298"
              y="178"
              width="222"
              height="76"
              rx="19"
              fill="#f3dfcc"
            />
            <text
              x="141"
              y="224"
              textAnchor="middle"
              className="paradigm-core-label"
            >
              Video expert
            </text>
            <text
              x="409"
              y="224"
              textAnchor="middle"
              className="paradigm-core-label"
            >
              Action expert
            </text>
            {flow("M258 206H291", palette.memory)}
            {flow("M291 230H258", palette.memory)}
          </g>
        )}
        {(unified ? [105, 275, 445] : [145, 405]).map((x, g) => (
          <g key={x}>
            {flow(
              `M${x} 287V264`,
              unified
                ? [palette.rgb, palette.action, palette.geometry][g]
                : g
                  ? palette.action
                  : palette.rgb,
            )}
            {Array.from({ length: 6 }, (_, i) => (
              <rect
                key={i}
                x={x - 39 + i * 14}
                y="298"
                width="9"
                height="15"
                rx="3"
                fill={
                  unified
                    ? [palette.rgb, palette.action, palette.geometry][i % 3]
                    : g
                      ? palette.action
                      : palette.rgb
                }
                opacity={0.45 + (i % 3) * 0.23}
              />
            ))}
          </g>
        ))}
        {unified ? (
          <text x="275" y="340" textAnchor="middle" className="paradigm-input">
            Noisy interleaved video latents
          </text>
        ) : (
          <>
            <text
              x="145"
              y="340"
              textAnchor="middle"
              className="paradigm-input"
            >
              Noisy video latents
            </text>
            <text
              x="405"
              y="340"
              textAnchor="middle"
              className="paradigm-input"
            >
              Noisy action tokens
            </text>
          </>
        )}
      </svg>
    </DiagramSurface>
  );
}

const comparisons = [
  {
    label: "RoboDojo",
    detail: "Overall task score",
    rows: dojoRows,
    index: 13,
    unit: "",
  },
  {
    label: "RoboTwin clean",
    detail: "Average success rate",
    rows: twinCleanRows,
    index: 2,
    unit: "%",
  },
  {
    label: "RoboTwin full",
    detail: "Average success rate",
    rows: twinFullRows,
    index: 2,
    unit: "%",
  },
];
const paperMethods = ["Fast-WAM", "X-VLA", "π₀.₅", "OpenWAM-α", "UniWAVE"];

function ParadigmEvidence() {
  const [selected, setSelected] = useState(0);
  const inspection = useRowPopover();
  const benchmark = comparisons[selected];
  const inspectedRow = benchmark.rows.find(
    (row) => row.name === inspection.active,
  );
  const max = selected === 0 ? 30 : 100;
  return (
    <div className="paradigm-evidence-v2">
      <div className="paradigm-performance evidence-card">
        <div className="evidence-title">
          <h3>Policy performance</h3>
          <span>Higher is better</span>
        </div>
        <div className="evidence-context performance-context">
          <div
            className="evidence-tabs"
            role="group"
            aria-label="Performance benchmark"
          >
            {comparisons.map((item, i) => (
              <button
                key={item.label}
                aria-pressed={selected === i}
                onClick={() => {
                  setSelected(i);
                  inspection.close();
                }}
              >
                {item.label}
              </button>
            ))}
          </div>
        </div>
        <div className="evidence-chart-heading">
          <span>Method</span>
          <span>{benchmark.detail}</span>
        </div>
        <div className="evidence-bars" aria-label={benchmark.detail}>
          {[...paperMethods]
            .sort(
              (a, b) =>
                benchmark.rows.find((r) => r.name === b)!.values[
                  benchmark.index
                ] -
                benchmark.rows.find((r) => r.name === a)!.values[
                  benchmark.index
                ],
            )
            .map((name, rank) => {
              const row = benchmark.rows.find((r) => r.name === name)!;
              const value = row.values[benchmark.index];
              return (
                <button
                  type="button"
                  {...inspection.rowProps(name)}
                  className={`evidence-bar-row ${name === "UniWAVE" ? "ours" : ""}`}
                  key={name}
                  aria-label={`${name}: ${value.toFixed(2)}${benchmark.unit}. Show additional results.`}
                  aria-pressed={inspection.active === name}
                >
                  <span className="evidence-method">{name}</span>
                  <div>
                    <i
                      style={{
                        width: `${(value / max) * 100}%`,
                        background:
                          name === "UniWAVE"
                            ? methodColors[name].solid
                            : ["#aab4ba", "#b9c2c7", "#cbd2d6", "#dce1e4"][
                                Math.max(0, rank - 1)
                              ],
                      }}
                    />
                    <b>
                      {value.toFixed(2)}
                      {benchmark.unit}
                    </b>
                  </div>
                </button>
              );
            })}
        </div>
        {inspectedRow &&
          inspection.popover(
            inspectedRow.name,
            selected === 0 ? (
              <div className="row-single-metric">
                <span>Success rate</span>
                <b>{inspectedRow.values[12].toFixed(2)}%</b>
              </div>
            ) : (
              <div className="row-extra-metrics">
                <span className="row-extra-label">Success rate</span>
                <span>
                  <small>Clean</small>
                  <b>{inspectedRow.values[0].toFixed(2)}%</b>
                </span>
                <span>
                  <small>Randomized</small>
                  <b>{inspectedRow.values[1].toFixed(2)}%</b>
                </span>
              </div>
            ),
            { compact: selected === 0 },
          )}
      </div>
      <LatencyComparison />
    </div>
  );
}

export default function ParadigmSection() {
  const player = useAmbientMotion();
  return (
    <section
      id="paradigm"
      className="section paradigm-v2"
      aria-labelledby="paradigm-title"
    >
      <header className="section-heading">
        <p className="section-kicker">01 / Overview</p>
        <h2 id="paradigm-title">Unified video representation</h2>
        <p className="section-intro">
          A single video model learns{" "}
          <strong>what the robot sees and how it moves.</strong> UniWAVE
          represents robot actions and 3D geometry as videos, alongside RGB
          observations. This common pixel-space interface lets all three
          modalities share one generative model.
        </p>
      </header>
      <div className="paradigm-principles">
        <article className="principle-coupling">
          <span className="principle-number">1</span>
          <h3>Coupled video and action</h3>
          <p>
            Shared weights couple{" "}
            <strong>video and action representations</strong> in both
            optimization and prediction.
          </p>
        </article>
        <article className="principle-objective">
          <span className="principle-number">2</span>
          <h3>Shared generation loss</h3>
          <p>
            Video and action share <strong>one video-generation loss</strong>{" "}
            across training stages: video pretraining, embodied post-training,
            and RL.
          </p>
        </article>
        <article className="principle-adaptation">
          <span className="principle-number">3</span>
          <h3>Video generation as policy</h3>
          <p>
            Unlock the potential of video models to serve directly as
            <strong> policies and world models</strong>.
          </p>
        </article>
      </div>
      <DiagramPlayback player={player}>
        <div className="paradigm-comparison" ref={player.containerRef}>
          <article>
            <div className="paradigm-card-heading">
              <h3>Conventional WAM</h3>
              <span>Numerical actions · often separate action experts</span>
            </div>
            <ExpertDiagram unified={false} />
          </article>
          <article className="unified">
            <div className="paradigm-card-heading">
              <h3>UniWAVE</h3>
              <span>One video model for all modalities</span>
            </div>
            <ExpertDiagram unified />
          </article>
        </div>
      </DiagramPlayback>
      <p className="figure-reading-note">
        Conventional WAMs often use separate action experts, while UniWAVE
        models RGB, actions and geometry as unified video streams.
      </p>
      <ParadigmEvidence />
      <p className="figure-reading-note">
        UniWAVE combines strong policy performance with sub-second generation of
        a 32-step action chunk.
      </p>
    </section>
  );
}
