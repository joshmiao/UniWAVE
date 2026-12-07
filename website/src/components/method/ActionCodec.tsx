import {
  lazy,
  memo,
  Suspense,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import type { PointerEvent as ReactPointerEvent } from "react";
import { ArrowRight, Pause, Play, RotateCcw } from "lucide-react";
import {
  DEFAULT_POSE,
  MARKER_COLORS,
  PLANES,
  PATCH_WIDTH,
  PATCH_HEIGHT,
  codecRoundTrip,
  movePoseMarker,
  poseMarkers,
} from "../../lib/action-codec";
import type { Patch, Pose, Vec3 } from "../../lib/action-codec";
import {
  CODEC_DEMO_DURATION,
  codecDemoPose,
} from "../../lib/codec-demonstration";
import "../../styles/action-codec.css";
import { CodecMath } from "./CodecMath";
const CodecPoseScene = lazy(() => import("./CodecPoseScene"));
const vector = (v: number[]) =>
  v.map((n) => (Math.abs(n) < 0.0005 ? 0 : n).toFixed(3)).join("  ");
const axisNames = ["X", "Y", "Z"];

function ScalarControl({
  name,
  value,
  min,
  max,
  step,
  unit,
  onChange,
}: {
  name: string;
  value: number;
  min: number;
  max: number;
  step: number;
  unit: string;
  onChange: (value: number) => void;
}) {
  const [draft, setDraft] = useState(String(value));
  const editing = useRef(false);
  const cancelled = useRef(false);
  useEffect(() => {
    if (!editing.current) setDraft(String(Number(value.toFixed(3))));
  }, [value]);
  const commit = () => {
    editing.current = false;
    if (cancelled.current) {
      cancelled.current = false;
      setDraft(String(value));
      return;
    }
    const next = draft.trim() === "" ? value : Number(draft);
    const bounded = Number.isFinite(next)
      ? Math.max(min, Math.min(max, next))
      : value;
    onChange(bounded);
    setDraft(String(Number(bounded.toFixed(3))));
  };
  return (
    <label className="codec-scalar">
      <span>{name}</span>
      <input
        name={`codec-${name}-slider`}
        type="range"
        aria-label={`${name} slider`}
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      <span className="codec-number">
        <input
          name={`codec-${name}-value`}
          type="number"
          aria-label={name}
          min={min}
          max={max}
          step={step}
          value={draft}
          onFocus={() => {
            editing.current = true;
          }}
          onChange={(e) => {
            setDraft(e.target.value);
            const n = Number(e.target.value);
            if (
              e.target.value !== "" &&
              Number.isFinite(n) &&
              n >= min &&
              n <= max
            )
              onChange(n);
          }}
          onBlur={commit}
          onKeyDown={(e) => {
            if (e.key === "Enter") e.currentTarget.blur();
            if (e.key === "Escape") {
              cancelled.current = true;
              setDraft(String(value));
              editing.current = false;
              e.currentTarget.blur();
            }
          }}
        />
        <small>{unit}</small>
      </span>
    </label>
  );
}
function Pixels({
  patch,
  className = "",
}: {
  patch: Patch;
  className?: string;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const ctx = canvas.current?.getContext("2d");
    if (!ctx) return;
    const image = ctx.createImageData(PATCH_WIDTH, PATCH_HEIGHT);
    image.data.set(patch.pixels);
    ctx.putImageData(image, 0, 0);
  }, [patch]);
  return (
    <canvas
      className={className}
      ref={canvas}
      width={PATCH_WIDTH}
      height={PATCH_HEIGHT}
      aria-hidden="true"
    />
  );
}
function ProjectionPatch({
  patch,
  plane,
  marker,
  pose,
  onMove,
  onGripper,
}: {
  patch: Patch;
  plane: number;
  marker: number;
  pose: Pose;
  onMove: (marker: number, target: Vec3) => void;
  onGripper: (value: number) => void;
}) {
  const dragging = useRef(false);
  const draggedMarker = useRef(marker);
  const move = (e: ReactPointerEvent<HTMLButtonElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const selected = draggedMarker.current;
    if (selected < 0) {
      onGripper(Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)));
      return;
    }
    const target = [...poseMarkers(pose)[selected]] as Vec3;
    const axes = PLANES[plane].axes;
    target[axes[0]] = (e.clientX - rect.left) / rect.width - 0.5;
    target[axes[1]] = (e.clientY - rect.top) / rect.height - 0.5;
    onMove(selected, target);
  };
  const [u, v] = patch.centers[Math.max(0, marker)];
  return (
    <figure className="codec-projection">
      <figcaption>
        <strong>{PLANES[plane].name}</strong>
      </figcaption>
      <button
        className="codec-patch"
        aria-label={`${PLANES[plane].name} projection: ${marker < 0 ? "drag left or right to change the gripper opening" : `drag ${marker === 0 ? "the position" : `axis ${marker}`} or use arrow keys`}`}
        onPointerDown={(e) => {
          if (e.button !== 0) return;
          const rect = e.currentTarget.getBoundingClientRect();
          const distances = patch.centers.map(([u, v]) =>
            Math.hypot(
              e.clientX - rect.left - (u / PATCH_WIDTH) * rect.width,
              e.clientY - rect.top - (v / PATCH_HEIGHT) * rect.height,
            ),
          );
          const nearest = distances.indexOf(Math.min(...distances));
          draggedMarker.current =
            distances[nearest] <= Math.max(18, Math.min(28, rect.width * 0.09))
              ? nearest
              : -1;
          dragging.current = true;
          e.currentTarget.setPointerCapture(e.pointerId);
          move(e);
        }}
        onPointerMove={(e) => {
          if (dragging.current) move(e);
        }}
        onPointerUp={(e) => {
          dragging.current = false;
          e.currentTarget.releasePointerCapture(e.pointerId);
        }}
        onPointerCancel={() => {
          dragging.current = false;
        }}
        onKeyDown={(e) => {
          if (
            !["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(e.key)
          )
            return;
          e.preventDefault();
          if (marker < 0) {
            onGripper(
              Math.max(
                0,
                Math.min(
                  1,
                  pose.gripper +
                    (["ArrowLeft", "ArrowDown"].includes(e.key) ? -0.02 : 0.02),
                ),
              ),
            );
            return;
          }
          const next = [...poseMarkers(pose)[marker]] as Vec3;
          const axes = PLANES[plane].axes;
          const axis =
            e.key === "ArrowLeft" || e.key === "ArrowRight" ? axes[0] : axes[1];
          next[axis] += ["ArrowLeft", "ArrowUp"].includes(e.key) ? -0.01 : 0.01;
          onMove(marker, next);
        }}
      >
        <Pixels patch={patch} />
        <svg viewBox="0 0 106 48" aria-hidden="true">
          {patch.centers.map(([x, y], i) => (
            <circle
              key={i}
              cx={x}
              cy={y}
              r="1.05"
              fill={MARKER_COLORS[i]}
              stroke="white"
              strokeWidth=".23"
            />
          ))}
          {marker >= 0 && (
            <circle
              cx={u}
              cy={v}
              r="4.5"
              fill="none"
              stroke="white"
              strokeWidth=".45"
              opacity=".9"
            />
          )}
        </svg>
      </button>
    </figure>
  );
}
function PackedFrame({ patches }: { patches: Patch[] }) {
  const [row, setRow] = useState(0);
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const ctx = canvas.current?.getContext("2d");
    if (!ctx) return;
    ctx.fillStyle = "#e3e1d9";
    ctx.fillRect(0, 0, 320, 384);
    for (let r = 0; r < 8; r++) {
      if (r === row) continue;
      ctx.fillStyle = r % 2 ? "#eeece5" : "#e3e1d9";
      ctx.fillRect(0, r * 48, 318, 47);
    }
    patches.forEach((patch, i) => {
      const image = ctx.createImageData(106, 48);
      image.data.set(patch.pixels);
      ctx.putImageData(image, i * 106, row * 48);
    });
  }, [patches, row]);
  return (
    <div className="codec-packing">
      <div className="codec-packing-columns">
        <span>XY</span>
        <span>YZ</span>
        <span>ZX</span>
      </div>
      <div className="codec-packing-frame">
        <div>
          {Array.from({ length: 8 }, (_, i) => (
            <button
              key={i}
              aria-label={`${i % 2 ? "Right" : "Left"} arm, step ${Math.floor(i / 2) + 1}`}
              aria-pressed={row === i}
              onClick={() => setRow(i)}
            >
              {i % 2 ? "R" : "L"}
              <sub>{Math.floor(i / 2) + 1}</sub>
            </button>
          ))}
        </div>
        <canvas
          ref={canvas}
          width="320"
          height="384"
          aria-label={`Illustrative frame packing. Your pose is in ${row % 2 ? "right" : "left"} arm row ${Math.floor(row / 2) + 1}; other rows are placeholders.`}
        />
      </div>
      <p>
        <strong>4 steps × 2 arms × 3 planes</strong>
      </p>
    </div>
  );
}
function GripperGlyph({ openness }: { openness: number }) {
  const gap = 7 + openness * 20;
  return (
    <svg
      className="codec-gripper-glyph"
      viewBox="0 0 100 84"
      role="img"
      aria-label={`Gripper ${(openness * 100).toFixed(0)} percent open`}
    >
      <rect
        className="gripper-mount"
        x="43"
        y="5"
        width="14"
        height="16"
        rx="3"
      />
      <rect
        className="gripper-carriage"
        x="16"
        y="22"
        width="68"
        height="13"
        rx="4"
      />
      <path
        className="gripper-finger"
        d={`M${50 - gap} 31V59L${56 - gap} 66M${50 + gap} 31V59L${44 + gap} 66`}
      />
      <path
        className="gripper-opening"
        d={`M${50 - gap + 2} 75H${50 + gap - 2}M${50 - gap + 6} 72l-4 3 4 3M${50 + gap - 6} 72l4 3-4 3`}
      />
    </svg>
  );
}
function Recovery({ result }: { result: ReturnType<typeof codecRoundTrip> }) {
  const { decoded, patches, positionError, angleError } = result;
  return (
    <div className="codec-results">
      <section className="codec-result codec-result-position">
        <header>
          <i />
          <h5>Position</h5>
          <span>m</span>
        </header>
        <div className="codec-result-primary codec-position-values">
          {axisNames.map((axis, i) => (
            <div key={axis}>
              <span>{axis}</span>
              <strong>{decoded.position[i].toFixed(3)}</strong>
            </div>
          ))}
        </div>
        <div className="codec-result-method">
          <strong>Fuse the projections</strong>
          <CodecMath name="position" className="codec-main-equation" />
          <small>Weighted by pixel resolution: 105² and 47².</small>
        </div>
        <footer>
          <b>{positionError.toFixed(2)} mm</b> round-trip error
        </footer>
      </section>
      <section className="codec-result codec-result-rotation">
        <header>
          <i />
          <h5>Rotation</h5>
          <span>R</span>
        </header>
        <div className="codec-result-primary codec-matrix-result">
          <div
            className="codec-result-matrix"
            role="math"
            aria-label="Recovered 3 by 3 rotation matrix"
          >
            {[0, 1, 2].flatMap((row) =>
              decoded.columns.map((col, i) => (
                <span key={`${row}-${i}`}>
                  {(Math.abs(col[row]) < 0.005 ? 0 : col[row]).toFixed(2)}
                </span>
              )),
            )}
          </div>
        </div>
        <div className="codec-result-method">
          <strong>Recover orthogonal axes</strong>
          <CodecMath name="rotation" className="codec-main-equation" />
          <CodecMath name="rotationKey" className="codec-equation-key" />
        </div>
        <footer>
          <b>{angleError.toFixed(2)}°</b> round-trip error
        </footer>
      </section>
      <section className="codec-result codec-result-gripper">
        <header>
          <i />
          <h5>Gripper</h5>
          <span>g</span>
        </header>
        <div className="codec-result-primary codec-opening-result">
          <GripperGlyph openness={decoded.gripper} />
          <div>
            <strong>
              {(decoded.gripper * 100).toFixed(0)}
              <small>%</small>
            </strong>
            <span>open</span>
          </div>
        </div>
        <div className="codec-result-method">
          <strong>Read the blue background</strong>
          <CodecMath name="gripper" className="codec-main-equation" />
          <CodecMath name="gripperKey" className="codec-equation-key" />
        </div>
        <footer>
          20th-percentile blue · <b>{patches[0].background.toFixed(3)}</b>
        </footer>
      </section>
    </div>
  );
}
function ReadoutPaths() {
  return (
    <div
      className="codec-readout-paths"
      aria-label="Rule and CNN readouts use the same geometric reconstruction. The interactive values below use the rule-based decoder; the CNN branch is a schematic."
    >
      <div className="codec-readout-branches">
        <div>
          <b>
            Rule <small>live</small>
          </b>
          <span>Intensity centroids + blue level</span>
        </div>
        <div>
          <b>
            CNN <small>schematic</small>
          </b>
          <span>ResNet-18 residual refinement</span>
        </div>
      </div>
      <ArrowRight className="codec-readout-arrow" size={24} />
      <div className="codec-readout-shared">
        <strong>Shared geometric decoder</strong>
        <CodecMath name="readout" />
      </div>
    </div>
  );
}
function ActionCodec() {
  const [pose, setPose] = useState<Pose>(DEFAULT_POSE),
    [marker, setMarker] = useState(0),
    [near, setNear] = useState(false),
    [resetVersion, setResetVersion] = useState(0);
  const [playing, setPlaying] = useState(
      () => !matchMedia("(prefers-reduced-motion: reduce)").matches,
    ),
    [visible, setVisible] = useState(false),
    [restartRequired, setRestartRequired] = useState(false);
  const host = useRef<HTMLDivElement>(null),
    phase = useRef(0);
  const result = useMemo(() => codecRoundTrip(pose), [pose]);
  useEffect(() => {
    const preload = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          setNear(true);
          preload.disconnect();
        }
      },
      { rootMargin: "300px" },
    );
    let inView = false;
    const hidden = () => setVisible(inView && !document.hidden);
    const visibility = new IntersectionObserver(
      ([entry]) => {
        inView = entry.isIntersecting && entry.intersectionRatio >= 0.15;
        hidden();
      },
      { threshold: [0, 0.15] },
    );
    const preference = matchMedia("(prefers-reduced-motion: reduce)");
    const reduce = () => {
      if (preference.matches) setPlaying(false);
    };
    preference.addEventListener("change", reduce);
    if (host.current) {
      preload.observe(host.current);
      visibility.observe(host.current);
    }
    document.addEventListener("visibilitychange", hidden);
    return () => {
      preload.disconnect();
      visibility.disconnect();
      preference.removeEventListener("change", reduce);
      document.removeEventListener("visibilitychange", hidden);
    };
  }, []);
  useEffect(() => {
    if (!playing || !visible) return;
    let frame = 0,
      last = 0;
    const tick = (time: number) => {
      if (time - last >= 1000 / 30) {
        phase.current = Math.min(
          CODEC_DEMO_DURATION,
          phase.current + (last ? Math.min(time - last, 100) / 1000 : 0),
        );
        last = time;
        setPose(codecDemoPose(phase.current));
        if (phase.current >= CODEC_DEMO_DURATION) {
          setPlaying(false);
          setRestartRequired(true);
          return;
        }
      }
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [playing, visible]);
  const move = (selectedMarker: number, target: Vec3) => {
    setPlaying(false);
    setRestartRequired(true);
    setPose((p) => movePoseMarker(p, selectedMarker, target));
    setMarker(selectedMarker);
  };
  const changeGripper = (gripper: number) => {
    setPlaying(false);
    setRestartRequired(true);
    setPose((p) => ({ ...p, gripper: Math.max(0, Math.min(1, gripper)) }));
    setMarker(-1);
  };
  const changeVector = (
    key: "position" | "rotation",
    axis: number,
    value: number,
  ) => {
    setPlaying(false);
    setRestartRequired(true);
    setMarker(key === "position" ? 0 : 1);
    setPose((p) => ({
      ...p,
      [key]: p[key].map((v, i) => (i === axis ? value : v)) as Vec3,
    }));
  };
  return (
    <article
      className="action-codec"
      id="decoding"
      aria-labelledby="codec-title"
    >
      <header className="codec-heading">
        <div>
          <p className="section-kicker">Method / Action codec</p>
          <h3 id="codec-title">Action video encoding and decoding</h3>
          <p>
            Position and rotation become three colored markers; gripper opening
            becomes the blue background.
          </p>
        </div>
        <div className="codec-heading-actions">
          <button
            className="codec-autoplay"
            aria-label={`${playing ? "Pause" : restartRequired ? "Replay" : "Play"} action codec demonstration`}
            onClick={() => {
              if (!playing && restartRequired) {
                phase.current = 0;
                setPose(DEFAULT_POSE);
                setMarker(0);
                setRestartRequired(false);
              }
              setPlaying((value) => !value);
            }}
          >
            {playing ? (
              <Pause size={17} />
            ) : restartRequired ? (
              <RotateCcw size={17} />
            ) : (
              <Play size={17} />
            )}
            {playing
              ? "Pause"
              : restartRequired
                ? "Replay"
                : phase.current > 0
                  ? "Resume"
                  : "Play"}
          </button>
        </div>
      </header>
      <div className="codec-workbench" ref={host}>
        <section className="codec-editor">
          <div className="codec-stage-title">
            <span>1</span>
            <h4>Set the pose</h4>
            <button
              className="codec-reset"
              onClick={() => {
                setPlaying(false);
                setRestartRequired(false);
                phase.current = 0;
                setPose(DEFAULT_POSE);
                setResetVersion((v) => v + 1);
                setMarker(0);
              }}
              aria-label="Reset pose and camera"
            >
              <RotateCcw size={17} />
            </button>
          </div>
          {near ? (
            <Suspense
              fallback={
                <div className="codec-pose-loading">Preparing the 3D view…</div>
              }
            >
              <CodecPoseScene
                pose={pose}
                resetVersion={resetVersion}
                marker={marker}
                onMarkerChange={move}
                onGripperChange={changeGripper}
              />
            </Suspense>
          ) : (
            <div className="codec-pose-loading" />
          )}
          <div
            className="codec-pose-controls"
            onFocusCapture={() => setPlaying(false)}
          >
            {(["position", "rotation"] as const).map((parameter) => (
              <div className="codec-control-group" key={parameter}>
                <strong>
                  {parameter === "position" ? "Position" : "Rotation"}
                </strong>
                {axisNames.map((name, i) => (
                  <ScalarControl
                    key={name}
                    name={
                      parameter === "position"
                        ? name
                        : ["Roll", "Pitch", "Yaw"][i]
                    }
                    value={pose[parameter][i]}
                    min={parameter === "position" ? -0.24 : -180}
                    max={parameter === "position" ? 0.24 : 180}
                    step={parameter === "position" ? 0.005 : 1}
                    unit={parameter === "position" ? "m" : "°"}
                    onChange={(value) => changeVector(parameter, i, value)}
                  />
                ))}
              </div>
            ))}
          </div>

          <div className="codec-packed-view">
            <strong>Packed frame</strong>
            <PackedFrame patches={result.patches} />
          </div>
        </section>
        <div className="codec-flow">
          <section className="codec-encoder">
            <div className="codec-stage-title">
              <span>2</span>
              <h4>Encode as video</h4>
            </div>
            <div className="codec-projections">
              {result.patches.map((patch, i) => (
                <ProjectionPatch
                  key={i}
                  patch={patch}
                  plane={i}
                  marker={marker}
                  pose={pose}
                  onMove={move}
                  onGripper={changeGripper}
                />
              ))}
              <div className="codec-marker-legend">
                <span>
                  <i style={{ background: MARKER_COLORS[0] }} />
                  Position
                </span>
                <span>
                  <i style={{ background: MARKER_COLORS[1] }} />
                  Axis 1
                </span>
                <span>
                  <i style={{ background: MARKER_COLORS[2] }} />
                  Axis 2
                </span>
                <small>Drag points to move or rotate</small>
              </div>
            </div>
            <label className="codec-background-slider">
              <span className="codec-background-label">
                <strong>Blue background</strong>
                <small>Gripper</small>
              </span>
              <input
                name="codec-gripper-background"
                aria-label="Gripper opening and blue background"
                type="range"
                min="0"
                max="1"
                step=".01"
                value={pose.gripper}
                onChange={(e) => changeGripper(Number(e.target.value))}
              />
              <b>
                {(pose.gripper * 100).toFixed(0)}%<small> open</small>
              </b>
            </label>
          </section>
          <section className="codec-reconstruction">
            <div className="codec-stage-title">
              <span>3</span>
              <h4>Recover the action</h4>
            </div>
            <ReadoutPaths />
            <Recovery result={result} />
          </section>
        </div>
      </div>
      <p className="codec-scope-note">
        Eight future frames encode 32 action steps as 192 patches for parallel
        decoding.
      </p>
      <span className="sr-only">
        Current input position: {vector(pose.position)} meters. Recovered
        position: {vector(result.decoded.position)} meters.
      </span>
    </article>
  );
}

export default memo(ActionCodec);
