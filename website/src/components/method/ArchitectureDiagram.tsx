import { memo, useEffect, useRef, useState, type CSSProperties } from "react";
import { ArrowDown, ArrowRight, MessageSquareText } from "lucide-react";
import { example, palette } from "../shared/DiagramPrimitives";
import {
  AttentionField,
  AttentionPanel,
  attentionNames,
} from "./AttentionPanel";
import { asset } from "../../lib/assets";
import { illustratedModePrompts } from "../../lib/mode-prompts";
import { ActionExecution } from "./ActionExecution";
export type ModelMode = "policy" | "acwm" | "idm";
export const isCondition = (mode: ModelMode, type: string, time: string) =>
  type === "M" ||
  (time === "0" && type !== "P") ||
  (mode === "acwm" && type === "A") ||
  (mode === "idm" && type === "V");
const streams = [
  {
    name: "RGB video",
    symbol: "V",
    kind: "rgb",
    color: palette.rgb,
    file: "rgb_pred_uniwave_head",
  },
  {
    name: "Action video",
    symbol: "A",
    kind: "action",
    color: palette.action,
    file: "action_pred_uniwave",
  },
  {
    name: "Point-map video",
    symbol: "P",
    kind: "point-map",
    color: palette.geometry,
    file: "pm_preview_uniwave_head",
  },
];
const groups = [
  ["M", "0", palette.memory],
  ["M", "1", palette.memory],
  ["V", "0", palette.rgb],
  ["A", "0", palette.action],
  ["P", "0", palette.geometry],
  ["V", "1:T", palette.rgb],
  ["A", "1:T", palette.action],
  ["P", "1:T", palette.geometry],
];
function Noise({ playing, seed }: { playing: boolean; seed: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const ctx = ref.current?.getContext("2d");
    if (!ctx) return;
    let state = seed;
    const random = () => {
      state = (Math.imul(state, 1664525) + 1013904223) | 0;
      return ((state >>> 0) + 1) / 4294967297;
    };
    const gaussian = () =>
      Math.sqrt(-2 * Math.log(random())) * Math.cos(2 * Math.PI * random());
    const image = ctx.createImageData(64, 40);
    const draw = () => {
      for (let i = 0; i < image.data.length; i += 4) {
        const luminance = gaussian() * 30;
        image.data[i] = 161 + luminance;
        image.data[i + 1] = 169 + luminance;
        image.data[i + 2] = 179 + luminance;
        image.data[i + 3] = 255;
      }
      ctx.putImageData(image, 0, 0);
    };
    draw();
    if (!playing) return;
    const timer = setInterval(draw, 200);
    return () => clearInterval(timer);
  }, [playing, seed]);
  return (
    <canvas
      ref={ref}
      width="64"
      height="40"
      aria-label="Animated gray noise, illustrating latent initialization"
    />
  );
}
const VideoPreview = memo(function VideoPreview({
  kind,
  file,
  playing = false,
}: {
  kind: string;
  file: string;
  playing?: boolean;
}) {
  const ref = useRef<HTMLVideoElement>(null);
  const [loaded, setLoaded] = useState(false);
  useEffect(() => {
    if (playing) setLoaded(true);
  }, [playing]);
  const sync = () => {
    const video = ref.current;
    if (!video) return;
    if (playing) void video.play().catch(() => {});
    else video.pause();
  };
  useEffect(sync, [playing, loaded]);
  return (
    <video
      ref={ref}
      src={loaded ? asset(`${example}${file}.mp4`) : undefined}
      poster={asset(`/media/method/${kind}-0.webp`)}
      aria-label={`${kind} video example`}
      muted
      playsInline
      loop
      preload="metadata"
      onLoadedData={sync}
    />
  );
});
export function ArchitectureScene({
  mode,
  stage,
  denoising,
  narration,
  playing,
  query,
  onQuery,
}: {
  mode: ModelMode;
  stage: number;
  denoising: number;
  narration: string;
  playing: boolean;
  query: number;
  onQuery: (value: number) => void;
}) {
  const targets = [streams[0], streams[2], streams[1]].filter(
    (s) => !isCondition(mode, s.symbol, "1:T"),
  );
  const reveal = (at: number) => (stage >= at ? "is-revealed" : "");
  return (
    <div
      data-stage={stage}
      data-denoising={stage === 2 && denoising < 1}
      className={`inference-scene ${playing ? "is-playing" : ""} ${stage === 4 ? "is-executing" : ""}`}
    >
      <div className="inference-inputs">
        <div className="inference-given">
          <header>
            <strong>Observed context</strong>
            <span>kept clean</span>
          </header>
          <div className="inference-context-streams">
            <div
              className="inference-context-row"
              style={{ "--modality": palette.memory } as CSSProperties}
            >
              <div className="inference-memory-film">
                {["global", "recent"].map((name, i) => (
                  <figure key={name}>
                    <img
                      src={asset(`/media/method/memory-${name}.jpeg`)}
                      alt={i ? "Recent memory frame" : "Initial memory frame"}
                    />
                    <figcaption>
                      M<sub>{i}</sub>
                    </figcaption>
                  </figure>
                ))}
              </div>
              <div className="inference-context-caption">
                <strong>Memory</strong>
                <span>Past RGB</span>
              </div>
            </div>
            {[
              {
                kind: "rgb",
                symbol: "V",
                label: "Current RGB",
                detail: "Observation · 0",
                color: palette.rgb,
              },
              {
                kind: "action",
                symbol: "A",
                label: "Current state",
                detail: "Pose + gripper · 0",
                color: palette.action,
              },
            ].map((context) => (
              <figure
                key={context.symbol}
                className="inference-context-row inference-current-observation"
                style={{ "--modality": context.color } as CSSProperties}
              >
                <div
                  className={`inference-observation-frame inference-${context.kind}-frame`}
                >
                  <img
                    src={asset(`/media/method/${context.kind}-0.webp`)}
                    alt={
                      context.kind === "action"
                        ? "Current robot state encoded as the initial action frame"
                        : "Current RGB observation"
                    }
                  />
                  <span>
                    {context.symbol}
                    <sub>0</sub>
                  </span>
                </div>
                <figcaption className="inference-context-caption">
                  <strong>{context.label}</strong>
                  <span>{context.detail}</span>
                </figcaption>
              </figure>
            ))}
          </div>
        </div>
        <div
          className={`inference-noise reveal-stage ${reveal(1)}`}
          inert={stage < 1}
        >
          <header>
            <strong>Initialize the future</strong>
            <span>noise in latent space</span>
          </header>
          <div className="inference-noise-streams">
            {streams.map((s, i) => {
              const given = isCondition(mode, s.symbol, "1:T");
              return (
                <figure
                  key={s.kind}
                  style={{ "--modality": s.color } as CSSProperties}
                >
                  <div
                    className={`inference-film ${given ? "" : "inference-noisy-film"}`}
                  >
                    {given ? (
                      <VideoPreview {...s} playing={playing && stage >= 3} />
                    ) : (
                      <Noise
                        playing={playing && stage === 1}
                        seed={17 + i * 259}
                      />
                    )}
                  </div>
                  <figcaption>
                    <b>{s.name}</b>
                    <span>{given ? "given condition" : "noise"}</span>
                  </figcaption>
                </figure>
              );
            })}
          </div>
        </div>
      </div>
      <div className="inference-latents">
        <p
          className="inference-narration"
          aria-live="polite"
          aria-atomic="true"
        >
          <span key={`${mode}-${stage}`}>{narration}</span>
        </p>
        <div
          className={`inference-token-row reveal-stage ${reveal(1)}`}
          inert={stage < 1}
          aria-label="Video latents"
        >
          {groups.map(([name, time, color], i) => {
            const given = isCondition(mode, name, time);
            return (
              <span
                key={i}
                className={`inference-token ${given ? "condition-token" : "noise-token"}`}
                style={
                  {
                    "--modality": color,
                    "--noise": given ? 0 : 1 - denoising,
                    "--clean": `${(given ? 1 : denoising) * 100}%`,
                    "--token-delay": `${i * -0.07}s`,
                    "--arrival-delay": `${i * 320}ms`,
                  } as CSSProperties
                }
              >
                <b>
                  {name}
                  <sub>{time}</sub>
                </b>
              </span>
            );
          })}
        </div>
        <span className="inference-embedding">+ modality embeddings</span>
      </div>
      <div
        className={`inference-core reveal-stage ${reveal(2)}`}
        inert={stage < 2}
      >
        <div className="inference-model">
          <ArrowRight
            className={`inference-side-arrow inference-arrow-in ${stage === 2 ? "is-active" : ""}`}
            aria-hidden="true"
          />
          <ArrowRight
            className={`inference-side-arrow inference-arrow-out ${stage === 3 ? "is-active" : ""}`}
            aria-hidden="true"
          />
          <div className="inference-field">
            <AttentionField query={query} active={stage >= 2} />
            <div className="inference-model-name">
              <h3>Shared Video DiT</h3>
              <div
                className="inference-denoise-counter"
                aria-label={`Denoising step ${Math.round(denoising * 10)} of 10`}
              >
                <span>Denoising step</span>
                <strong key={Math.round(denoising * 10)}>
                  {String(Math.round(denoising * 10)).padStart(2, "0")}
                </strong>
                <small>/ 10</small>
              </div>
            </div>
          </div>
          <div className="inference-attention">
            <AttentionPanel query={query} onQuery={onQuery} />
            <p>
              <strong>{attentionNames[query]}</strong>
            </p>
          </div>
        </div>
      </div>
      <div
        className={`inference-instruction reveal-stage ${reveal(2)}`}
        inert={stage < 2}
      >
        <div className="inference-prompt">
          <MessageSquareText size={19} />
          <strong>Instruction: {illustratedModePrompts[mode]}</strong>
        </div>
        <span>
          <b>T5 encoder</b>
          <i />
          <ArrowRight size={18} />
        </span>
      </div>
      <div
        className={`inference-outputs reveal-stage ${reveal(3)} ${mode === "acwm" ? "without-action" : ""}`}
        inert={stage < 3}
      >
        <header className="inference-output-heading">
          <strong>Decoded videos</strong>
          <span>Frozen VAE · decode</span>
        </header>
        <div className="inference-clean-streams">
          {targets.map((s) => (
            <figure
              key={s.kind}
              className={
                s.symbol === "A"
                  ? "inference-action-output"
                  : "inference-aux-output"
              }
              style={{ "--modality": s.color } as CSSProperties}
            >
              <ArrowDown className="inference-output-arrow" size={18} />
              <div className="inference-film">
                <VideoPreview {...s} playing={playing && stage >= 3} />
              </div>
              <figcaption>
                <strong>{s.name}</strong>
                <span>
                  {s.symbol === "P"
                    ? "Geometry · 0:T"
                    : s.symbol === "V"
                      ? "Visual future · 1:T"
                      : "Robot commands · 1:T"}
                </span>
              </figcaption>
            </figure>
          ))}
        </div>
        {mode !== "acwm" && (
          <div
            className={`inference-execution reveal-stage ${reveal(4)}`}
            inert={stage < 4}
          >
            <ActionExecution
              playing={playing && stage === 4}
              recovered={mode === "idm"}
            />
          </div>
        )}
      </div>
    </div>
  );
}
