import {
  lazy,
  Suspense,
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
} from "react";
import { createPortal } from "react-dom";
import {
  Play,
  Pause,
  RotateCcw,
  Layers,
  ScanLine,
  MessageSquareText,
  ChevronDown,
} from "lucide-react";
import { loadCases, loadCase } from "../../data/cases";
import type {
  CaseSummary,
  CaseDetail,
  Mode,
  MediaStream,
  ExecutionTimeline,
} from "../../data/cases";
import {
  availableDemoCases,
  demoConditions,
  wristStreamsFor,
} from "../../lib/demo-selection";
import { getWindowSamples, getMediaSample } from "../../lib/timeline";
import type { WindowSample } from "../../lib/timeline";
import { SyncedVideo } from "../shared/Media";
import { StreamMark } from "../shared/StreamMark";
import { ModeTabs } from "../shared/ModeTabs";
import { displayModePrompt } from "../../lib/mode-prompts";
import "../../styles/explore.css";
const PointCloudViewer = lazy(() =>
  import("./SpatialViewer").then((m) => ({ default: m.PointCloudViewer })),
);
const TrajectoryViewer = lazy(() =>
  import("./SpatialViewer").then((m) => ({ default: m.TrajectoryViewer })),
);
const cameraNames = {
  head: "Head camera",
  left_wrist: "Left wrist",
  right_wrist: "Right wrist",
};
const modelNames: Record<string, string> = {
  uniwave: "UniWAVE",
  ground_truth: "Reference",
  cosmos: "Cosmos",
  dreamdojo: "DreamDojo",
};
type Clip = { stream: MediaStream; label: string; note: string };

function ClipPanel({
  stream,
  sample,
  label,
  note,
  wrists = [],
  execution,
  lastExecutedSample,
}: Clip & {
  sample: WindowSample;
  wrists?: MediaStream[];
  execution?: ExecutionTimeline;
  lastExecutedSample?: WindowSample;
}) {
  const selection = getMediaSample(stream, sample, execution);
  // Keep the recorded picture after replanning, explicitly labeled as held.
  // The selected sample remains unavailable as a same-command reference.
  const displaySample =
    stream.role === "executed" &&
    !selection.available &&
    sample.matchedExecution === false &&
    lastExecutedSample &&
    lastExecutedSample.index < sample.index
      ? lastExecutedSample
      : sample;
  const displaySelection =
    displaySample === sample
      ? selection
      : getMediaSample(stream, displaySample, execution);
  const kind =
    stream.kind === "action"
      ? "action"
      : stream.kind === "pointmap_preview"
        ? "pointmap"
        : "rgb";
  const ratio = stream.resolution
    ? stream.resolution[0] / stream.resolution[1]
    : kind === "action"
      ? 5 / 6
      : 5 / 4;
  const role =
    note === "Input condition"
      ? "input"
      : stream.role === "ground_truth" || stream.role === "executed"
        ? "reference"
        : "output";
  return (
    <figure
      className={`demo-clip demo-clip-${kind} ${stream.kind === "error" ? "demo-error-clip" : ""}`}
      style={{ "--clip-ratio": ratio } as CSSProperties}
    >
      <figcaption aria-label={`${label}: ${note}`}>
        <span>
          <StreamMark given={role !== "output"} label={note} />
          {label}
        </span>
      </figcaption>
      <div className="demo-clip-frame">
        {displaySelection.available ? (
          <SyncedVideo
            key={stream.url}
            src={stream.url}
            poster={stream.poster}
            time={displaySelection.playbackTime ?? 0}
            fps={stream.fps}
            label={label}
          />
        ) : (
          <div className="sample-unavailable">
            {selection.reason ?? "No saved frame at this time."}
          </div>
        )}
        {wrists.length > 0 && (
          <div className="demo-wrist-overlays">
            {wrists.map((wrist) => {
              const at = getMediaSample(wrist, displaySample, execution);
              return at.available ? (
                <div key={wrist.id} className="demo-wrist-inset">
                  <SyncedVideo
                    src={wrist.url}
                    poster={wrist.poster}
                    time={at.playbackTime ?? 0}
                    fps={wrist.fps}
                    label={`${label}, ${cameraNames[wrist.camera as keyof typeof cameraNames]}`}
                  />
                  <span>
                    {wrist.camera === "left_wrist"
                      ? "Left wrist"
                      : "Right wrist"}
                  </span>
                </div>
              ) : null;
            })}
          </div>
        )}
        {displaySelection.available && displaySample !== sample && (
          <div className="demo-frame-notice" role="status">
            <strong>Execution ends at replanning.</strong>
            <span>
              Last matched frame · {displaySample.nominalTime.toFixed(2)} s
            </span>
          </div>
        )}
      </div>
    </figure>
  );
}

function CaseExplorer({
  detail,
  controlsHost,
}: {
  detail: CaseDetail;
  controlsHost: HTMLDivElement | null;
}) {
  const camera = detail.cameras.includes("head") ? "head" : detail.cameras[0];
  const [showWrists, setShowWrists] = useState(true);
  const hasWrists = detail.streams.some(
    (s) => s.camera === "left_wrist" || s.camera === "right_wrist",
  );
  const hasErrors = detail.streams.some((s) => s.kind === "error");
  const [sample, setSample] = useState(0),
    [playing, setPlaying] = useState(false),
    [cloudRole, setCloudRole] = useState<"prediction" | "ground_truth">(
      "prediction",
    ),
    [showError, setShowError] = useState(false),
    [active, setActive] = useState(false);
  const scope = useRef<HTMLDivElement>(null);
  const samples = useMemo(() => getWindowSamples(detail), [detail]);
  const lastExecutedSample = useMemo(
    () =>
      samples
        .filter((s) => s.matchedExecution && s.matchedPhysicalTime !== null)
        .at(-1),
    [samples],
  );
  const selectedSample = samples[sample];
  useEffect(() => {
    const stop = () => {
      if (document.hidden) setPlaying(false);
    };
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) setActive(true);
        if (!entry.isIntersecting) setPlaying(false);
      },
      { rootMargin: "120px" },
    );
    if (scope.current) observer.observe(scope.current);
    document.addEventListener("visibilitychange", stop);
    return () => {
      observer.disconnect();
      document.removeEventListener("visibilitychange", stop);
    };
  }, []);
  useEffect(() => {
    if (!playing) return;
    const timer = window.setInterval(
      () =>
        setSample((v) => {
          if (v >= samples.length - 1) {
            setPlaying(false);
            return v;
          }
          return v + 1;
        }),
      160,
    );
    return () => clearInterval(timer);
  }, [playing, samples.length]);
  const pick = (kind: string, model: string, role?: string) =>
    detail.streams.find(
      (s) =>
        s.kind === kind &&
        s.model === model &&
        (!role || s.role === role) &&
        (s.camera === camera ||
          (kind === "action" &&
            (!s.camera || s.camera.startsWith("composite")))),
    );
  const clips: Clip[] = [];
  const add = (
    stream: MediaStream | undefined,
    label: string,
    note: string,
  ) => {
    if (stream) clips.push({ stream, label, note });
  };
  if (detail.mode === "policy") {
    add(
      pick("rgb", "uniwave", "executed"),
      "Executed RGB",
      "Recorded execution",
    );
    add(
      pick("rgb", "uniwave", "prediction"),
      "Imagined RGB",
      "Predicted future",
    );
    add(pick("action", "uniwave"), "Action video", "Predicted commands");
    add(
      pick("pointmap_preview", "uniwave"),
      "Point-map video",
      "Predicted geometry",
    );
  } else if (detail.mode === "acwm") {
    add(pick("rgb", "ground_truth"), "Reference", "Recorded future");
    ["uniwave", "dreamdojo", "cosmos"].forEach((model) =>
      add(
        pick(showError ? "error" : "rgb", model),
        modelNames[model],
        showError ? "Pixel error" : "Predicted future",
      ),
    );
  } else {
    add(pick("rgb", "ground_truth"), "Observed video", "Input condition");
    add(pick("action", "ground_truth"), "GT actions", "Ground-truth commands");
    add(pick("action", "uniwave"), "Action video", "Recovered commands");
  }
  const clouds = detail.geometry.filter((g) => g.camera === camera);
  const cloud = clouds.find((g) => g.role === cloudRole) || clouds[0];
  const clipRatios = clips.map(({ stream }) =>
    stream.resolution
      ? stream.resolution[0] / stream.resolution[1]
      : stream.kind === "action"
        ? 5 / 6
        : 5 / 4,
  );
  if (!selectedSample)
    return (
      <div className="viewer-loading">
        No saved prediction window is available.
      </div>
    );
  return (
    <div
      className={`case-explorer mode-${detail.mode}`}
      ref={scope}
      onFocusCapture={() => setActive(true)}
      onClickCapture={() => setActive(true)}
    >
      <div className="demo-case-heading">
        <div className="demo-given-copy">
          <MessageSquareText
            className="demo-instruction-icon"
            size={23}
            aria-hidden="true"
          />
          <p>{displayModePrompt(detail.mode, detail.instruction)}</p>
        </div>
        {controlsHost &&
          createPortal(
            <div className="demo-case-actions">
              {hasWrists && (
                <button
                  className="demo-view-toggle"
                  aria-pressed={showWrists}
                  onClick={() => setShowWrists((v) => !v)}
                >
                  <Layers size={18} /> Wrist cameras
                </button>
              )}
              {detail.mode === "acwm" && hasErrors && (
                <button
                  className="demo-view-toggle error-view-toggle"
                  aria-pressed={showError}
                  title="Brighter pixels indicate larger errors. All models use the same fixed 8× display gain."
                  onClick={() => setShowError((v) => !v)}
                >
                  <ScanLine size={19} /> Pixel error
                </button>
              )}
            </div>,
            controlsHost,
          )}
      </div>
      <div className="demo-combined-stage">
        <section
          className="demo-media-group"
          aria-label="Video inputs and outputs"
        >
          <div
            className={`demo-video-grid clips-${clips.length}`}
            style={
              {
                gridTemplateColumns: clipRatios
                  .map((ratio) => `${ratio}fr`)
                  .join(" "),
                "--clip-total-ratio": clipRatios.reduce(
                  (sum, ratio) => sum + ratio,
                  0,
                ),
                "--clip-gaps": clips.length - 1,
                "--clip-count": clips.length,
              } as CSSProperties
            }
          >
            {clips.map((clip) => (
              <ClipPanel
                key={clip.stream.id}
                {...clip}
                sample={selectedSample}
                execution={detail.executionTimeline}
                lastExecutedSample={lastExecutedSample}
                wrists={
                  showWrists ? wristStreamsFor(detail.streams, clip.stream) : []
                }
              />
            ))}
          </div>
          <aside
            className="demo-role-legend"
            aria-label="How to read the views"
          >
            <div>
              <strong>Input / reference</strong>
              <span>Provided or recorded</span>
            </div>
            <div>
              <strong>
                <StreamMark given={false} />
                Generated
              </strong>
              <span>Model predictions</span>
            </div>
          </aside>
        </section>
        <section
          className="demo-analysis-group"
          aria-label="Geometry and robot motion"
        >
          <div
            className={`demo-analysis-grid panels-${Number(!!cloud) + Number(!!detail.trajectories.length)}`}
          >
            {cloud && (
              <section className="demo-spatial-view demo-geometry-view">
                <header className="demo-panel-heading">
                  <strong>
                    <StreamMark given={cloud.role === "ground_truth"} />
                    3D geometry
                    {cloud.role === "ground_truth" && " (for reference)"}
                  </strong>
                  {clouds.length > 1 && (
                    <select
                      name="point-cloud-source"
                      aria-label="Point-cloud source"
                      value={cloud.role}
                      onChange={(e) =>
                        setCloudRole(e.target.value as typeof cloudRole)
                      }
                    >
                      {clouds.map((g) => (
                        <option key={g.id} value={g.role}>
                          {g.role === "prediction" ? "UniWAVE" : "Reference"}
                        </option>
                      ))}
                    </select>
                  )}
                </header>
                {active ? (
                  <Suspense
                    fallback={
                      <div className="viewer-loading">Preparing geometry…</div>
                    }
                  >
                    <PointCloudViewer
                      key={`${detail.id}-${camera}`}
                      stream={cloud}
                      sample={selectedSample}
                    />
                  </Suspense>
                ) : (
                  <div className="viewer-loading">Interactive geometry</div>
                )}
              </section>
            )}
            {!!detail.trajectories.length && (
              <section className="demo-spatial-view demo-motion-view">
                {active ? (
                  <Suspense
                    fallback={
                      <div className="viewer-loading">Preparing motion…</div>
                    }
                  >
                    <TrajectoryViewer
                      trajectories={detail.trajectories}
                      sample={selectedSample}
                      identity={detail.id}
                      inputOnly={detail.mode === "acwm"}
                    />
                  </Suspense>
                ) : (
                  <div className="viewer-loading">Interactive robot motion</div>
                )}
              </section>
            )}
          </div>
        </section>
      </div>
      <div className="demo-timeline">
        <button
          aria-label={
            playing
              ? "Pause synchronized playback"
              : "Play synchronized playback"
          }
          onClick={() => {
            if (sample === samples.length - 1) setSample(0);
            setPlaying((v) => !v);
          }}
        >
          {playing ? <Pause size={19} /> : <Play size={19} />}
        </button>
        <button
          aria-label="Reset prediction window"
          onClick={() => {
            setPlaying(false);
            setSample(0);
          }}
        >
          <RotateCcw size={17} />
        </button>
        <label>
          <input
            name="prediction-time"
            aria-label="Window playback time"
            aria-valuetext={`${selectedSample.nominalTime.toFixed(2)} seconds`}
            type="range"
            min={0}
            max={samples.length - 1}
            step={1}
            value={sample}
            onChange={(e) => {
              setPlaying(false);
              setSample(Number(e.target.value));
            }}
          />
        </label>
        <output className="demo-time-readout" aria-label="Elapsed window time">
          {selectedSample.nominalTime.toFixed(2)} /{" "}
          {samples.at(-1)!.nominalTime.toFixed(2)} s
        </output>
      </div>
    </div>
  );
}

export default function ExploreSection() {
  const sampleMenu = useRef<HTMLDetailsElement>(null);
  const [controlsHost, setControlsHost] = useState<HTMLDivElement | null>(null);
  const [catalog, setCatalog] = useState<CaseSummary[]>([]),
    [mode, setMode] = useState<Mode>("policy"),
    [task, setTask] = useState("cover_blocks"),
    [condition, setCondition] = useState("");
  const [detail, setDetail] = useState<CaseDetail>(),
    [error, setError] = useState(""),
    [retry, setRetry] = useState(0),
    [loading, setLoading] = useState(true);
  useEffect(() => {
    const closeOutside = (event: PointerEvent) => {
      const menu = sampleMenu.current;
      if (menu?.open && !menu.contains(event.target as Node)) menu.open = false;
    };
    const closeOnEscape = (event: KeyboardEvent) => {
      const menu = sampleMenu.current;
      if (event.key === "Escape" && menu?.open) {
        menu.open = false;
        menu.querySelector("summary")?.focus();
      }
    };
    document.addEventListener("pointerdown", closeOutside);
    document.addEventListener("keydown", closeOnEscape);
    return () => {
      document.removeEventListener("pointerdown", closeOutside);
      document.removeEventListener("keydown", closeOnEscape);
    };
  }, []);
  useEffect(() => {
    let active = true;
    loadCases()
      .then((c) => {
        if (active) setCatalog(c);
      })
      .catch(() => {
        if (active) setError("The task catalog could not be loaded.");
      });
    return () => {
      active = false;
    };
  }, [retry]);
  const modeCases = useMemo(
    () => availableDemoCases(catalog, mode),
    [catalog, mode],
  );
  const conditions = demoConditions.filter((c) =>
    modeCases.some((sample) => sample.sourceGroup === c.id),
  );
  const preferred =
    modeCases.find((c) => c.taskId === task && c.category === "primary") ??
    modeCases.find((c) => c.taskId === task) ??
    modeCases[0];
  const selectedCondition =
    conditions.find((c) => c.id === condition) ??
    conditions.find((c) => c.id === "larger_new_trajectory") ??
    conditions.find((c) => c.id === preferred?.sourceGroup);
  const conditionCases = useMemo(
    () =>
      mode === "policy"
        ? modeCases
        : modeCases.filter((c) => c.sourceGroup === selectedCondition?.id),
    [modeCases, mode, selectedCondition],
  );
  const tasks = useMemo(
    () => [...new Map(conditionCases.map((c) => [c.taskId, c])).values()],
    [conditionCases],
  );
  const selectedTask = tasks.some((t) => t.taskId === task)
    ? task
    : tasks[0]?.taskId;
  const selected = conditionCases.find((c) => c.taskId === selectedTask);
  useEffect(() => {
    if (!selected) return;
    let active = true;
    setError("");
    setLoading(true);
    loadCase(selected.detailUrl)
      .then((d) => {
        if (active) {
          setDetail(d);
          setLoading(false);
        }
      })
      .catch(() => {
        if (active) {
          setError("This sample could not be loaded. Please try again.");
          setLoading(false);
        }
      });
    return () => {
      active = false;
    };
  }, [selected, retry]);
  return (
    <section className="section explore-section" id="explore">
      <div className="demo-workbench">
        <header className="section-heading">
          <p className="section-kicker">04 / Visualization</p>
          <h2>Video, geometry and robot motion</h2>
        </header>
        <p className="section-intro demo-intro">
          Explore one saved window across video, geometry and both robot arms,
          all on the same timeline.
        </p>
        <div className="demo-viewer-frame">
          <div className="demo-selectors">
            <ModeTabs
              className="demo-mode-tabs"
              label="Prediction task"
              value={mode}
              onChange={(m) => {
                setTask(selectedTask ?? task);
                setMode(m);
                setCondition("");
                if (sampleMenu.current) sampleMenu.current.open = false;
              }}
            />
            {mode === "policy" ? (
              <div className="demo-sample-menu demo-direct-scene">
                <label htmlFor="demo-policy-scene">Scene</label>
                <select
                  id="demo-policy-scene"
                  name="scene"
                  aria-label="Select a scene"
                  value={selectedTask ?? ""}
                  onChange={(e) => setTask(e.target.value)}
                >
                  {tasks.map((t) => (
                    <option key={t.taskId} value={t.taskId}>
                      {t.title}
                    </option>
                  ))}
                </select>
                <ChevronDown size={17} aria-hidden="true" />
              </div>
            ) : (
              <details className="demo-sample-menu" ref={sampleMenu}>
                <summary
                  title={
                    selectedCondition
                      ? `${selected?.title} · ${selectedCondition.label}`
                      : selected?.title
                  }
                  aria-label={`Choose scene and trajectory: ${selected?.title ?? "Loading"}${selectedCondition ? `, ${selectedCondition.label}` : ""}`}
                >
                  <span>Scene</span>
                  <strong>{selected?.title ?? "Loading…"}</strong>
                  <ChevronDown size={17} aria-hidden="true" />
                </summary>
                <div className="demo-sample-panel">
                  <label className="demo-sample-field">
                    <span>Scene</span>
                    <select
                      name="scene"
                      aria-label="Select a scene"
                      value={selectedTask ?? ""}
                      onChange={(e) => setTask(e.target.value)}
                    >
                      {tasks.map((t) => (
                        <option key={t.taskId} value={t.taskId}>
                          {t.title}
                        </option>
                      ))}
                    </select>
                  </label>
                  {selectedCondition && (
                    <div className="demo-sample-trajectory">
                      <label className="demo-sample-field">
                        <span>Trajectory collection</span>
                        <select
                          name="trajectory-condition"
                          aria-label="Trajectory collection condition"
                          aria-describedby="demo-trajectory-description"
                          value={selectedCondition.id}
                          onChange={(e) => setCondition(e.target.value)}
                        >
                          <optgroup label="Expert-command replay">
                            {conditions
                              .filter((c) =>
                                c.id.endsWith("expert_command_replay"),
                              )
                              .map((c) => (
                                <option key={c.id} value={c.id}>
                                  {c.label}
                                </option>
                              ))}
                          </optgroup>
                          <optgroup label="Perturbed trajectories">
                            {conditions
                              .filter((c) => c.id.endsWith("new_trajectory"))
                              .map((c) => (
                                <option key={c.id} value={c.id}>
                                  {c.label}
                                </option>
                              ))}
                          </optgroup>
                        </select>
                      </label>
                      <p id="demo-trajectory-description">
                        {selectedCondition.description}
                      </p>
                    </div>
                  )}
                </div>
              </details>
            )}
            <div className="demo-secondary-controls" ref={setControlsHost} />
          </div>
          {error ? (
            <div className="load-error" role="status">
              {error}
              <button onClick={() => setRetry((v) => v + 1)}>Try again</button>
            </div>
          ) : detail ? (
            <div
              className="demo-case-stage"
              aria-busy={loading}
              inert={loading}
            >
              <CaseExplorer
                key={detail.id}
                detail={detail}
                controlsHost={controlsHost}
              />
            </div>
          ) : (
            <div className="viewer-loading demo-initial-loading">
              Loading the selected experiment…
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
