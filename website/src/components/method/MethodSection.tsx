import { useEffect, useRef, useState } from "react";
import { Pause, Play, RotateCcw } from "lucide-react";
import { ArchitectureScene, type ModelMode } from "./ArchitectureDiagram";
import { ModeTabs } from "../shared/ModeTabs";
import ActionCodec from "./ActionCodec";
import { DiagramPlayback } from "../shared/DiagramPrimitives";
import { useAmbientMotion } from "../../lib/animation";
import "../../styles/method.css";
import "../../styles/encoding-attention.css";
import "../../styles/inference.css";
// Reading time is independent of the faster particles flowing through the figure.
const boundaries = [0, 3200, 6400, 9400, 13000];
const durationFor = (mode: ModelMode) => (mode === "acwm" ? 13000 : 21400);
const denoiseDuration = boundaries[3] - boundaries[2];
const easeDenoising = (value: number) => {
  const t = Math.max(0, Math.min(1, value));
  return 0.18 * t + 0.82 * t * t;
};
const narration: Record<ModelMode, string[]> = {
  policy: [
    "Encode visual context and the current robot state.",
    "Initialize target latents with Gaussian noise.",
    "Jointly denoise RGB, action and geometry latents.",
    "Decode latents into three video modalities.",
    "Recover end-effector poses and gripper commands.",
  ],
  acwm: [
    "Condition on RGB, robot state and future actions.",
    "Initialize future RGB and geometry latents.",
    "Jointly denoise future RGB and geometry latents.",
    "Decode RGB and point-map videos.",
  ],
  idm: [
    "Condition on the observed video and robot state.",
    "Initialize action and geometry latents.",
    "Jointly denoise action and geometry latents.",
    "Decode action and point-map videos.",
    "Recover end-effector poses and gripper commands.",
  ],
};
export default function MethodSection() {
  const [mode, setMode] = useState<ModelMode>("policy"),
    [query, setQuery] = useState(6),
    [time, setTime] = useState(0),
    [running, setRunning] = useState(true),
    [manualStage, setManualStage] = useState<number | null>(null),
    [modePreview, setModePreview] = useState<"acwm" | "idm" | null>(null);
  const clock = useRef(0);
  const ambient = useAmbientMotion();
  const duration = durationFor(mode);
  const complete = time >= duration;
  const stage =
    manualStage ??
    (time < boundaries[1]
      ? 0
      : time < boundaries[2]
        ? 1
        : time < boundaries[3]
          ? 2
          : time < boundaries[4] || mode === "acwm"
            ? 3
            : 4);
  const denoising = easeDenoising((time - boundaries[2]) / denoiseDuration);
  const advancing = running || (manualStage === 2 && time < boundaries[3]);
  useEffect(() => {
    const preference = matchMedia("(prefers-reduced-motion: reduce)");
    const reduce = () => {
      if (preference.matches) {
        clock.current = duration;
        setTime(duration);
        setRunning(false);
      }
    };
    reduce();
    preference.addEventListener("change", reduce);
    return () => preference.removeEventListener("change", reduce);
  }, [duration]);
  useEffect(() => {
    // Only the finite stage sequence changes React state. Moving particles
    // paint independently; holding a stage never redraws this whole section.
    if (!advancing || !ambient.playing || !ambient.visible) return;
    let last = performance.now();
    const limit = running ? duration : boundaries[3];
    const timer = setInterval(() => {
      const now = performance.now();
      clock.current = Math.min(
        limit,
        clock.current + Math.min(now - last, 250),
      );
      setTime(clock.current);
      if (clock.current >= limit) {
        setRunning(false);
        if (running && mode === "policy") {
          setMode("acwm");
          clock.current = durationFor("acwm");
          setTime(clock.current);
          setModePreview("acwm");
        }
      }
      last = now;
    }, 125);
    return () => clearInterval(timer);
  }, [advancing, running, ambient.playing, ambient.visible, duration, mode]);
  useEffect(() => {
    if (!modePreview || !ambient.playing || !ambient.visible) return;
    const timer = setTimeout(() => {
      const next = modePreview === "acwm" ? "idm" : "policy";
      setMode(next);
      clock.current = durationFor(next);
      setTime(clock.current);
      setModePreview(next === "idm" ? "idm" : null);
    }, 1100);
    return () => clearTimeout(timer);
  }, [modePreview, ambient.playing, ambient.visible]);
  const selectStage = (i: number) => {
    setRunning(false);
    setModePreview(null);
    setManualStage(i);
    clock.current = boundaries[i];
    setTime(clock.current);
  };
  const player = {
    playing: ambient.playing,
    visible: ambient.visible,
    progress: null,
  };
  return (
    <section
      className="section method-section method-v2"
      id="method"
      aria-labelledby="method-title"
    >
      <div
        className="encoding-page"
        ref={ambient.containerRef}
        data-complete={complete}
      >
        <p className="section-kicker">02 / Method</p>
        <header className="inference-heading">
          <h2 id="method-title">Model architecture</h2>
          <div className="inference-playback">
            <button
              type="button"
              aria-label={`${ambient.playing ? "Pause" : "Resume"} generation animation`}
              onClick={() => ambient.setPlaying((playing) => !playing)}
            >
              {ambient.playing ? <Pause size={18} /> : <Play size={18} />}
              <span>{ambient.playing ? "Pause" : "Resume"}</span>
            </button>
            <button
              aria-label="Replay generation animation"
              onClick={() => {
                ambient.setPlaying(true);
                clock.current = 0;
                setTime(0);
                setManualStage(null);
                setModePreview(null);
                setRunning(true);
              }}
            >
              <RotateCcw size={18} />
              <span>Replay</span>
            </button>
          </div>
        </header>
        <p className="section-intro method-intro">
          A frozen video VAE brings RGB, actions and geometry into one latent
          space for a shared Video DiT. All tasks share the same architecture.
        </p>
        <div className="inference-toolbar">
          <ModeTabs
            className="joint-task-choice"
            label="Task-specific conditioning"
            value={mode}
            onChange={(nextMode) => {
              setMode(nextMode);
              clock.current = durationFor(nextMode);
              setTime(clock.current);
              setRunning(false);
              setModePreview(null);
              setManualStage(null);
            }}
          />
          <div className="inference-steps">
            {[
              "Condition",
              "Initialize",
              "Denoise",
              "Decode",
              ...(mode === "acwm" ? [] : [mode === "idm" ? "Recover" : "Act"]),
            ].map((label, i) => (
              <button
                key={label}
                aria-current={stage === i ? "step" : undefined}
                onClick={() => selectStage(i)}
              >
                <span>{i + 1}</span>
                {label}
              </button>
            ))}
          </div>
        </div>
        <DiagramPlayback player={player}>
          <ArchitectureScene
            mode={mode}
            stage={stage}
            denoising={denoising}
            narration={narration[mode][stage]}
            playing={player.playing && player.visible}
            query={query}
            onQuery={setQuery}
          />
        </DiagramPlayback>
      </div>
      <ActionCodec />
    </section>
  );
}
