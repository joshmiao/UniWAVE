import {
  createContext,
  memo,
  useContext,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { createPortal } from "react-dom";
import { asset } from "../../lib/assets";

export const palette = {
  rgb: "#278ee7",
  action: "#ed874b",
  geometry: "#27aa80",
  memory: "#8750d7",
  ink: "#233b52",
};
export const example =
  "/media/cases/policy/cover_blocks/cover_blocks__layout0/media/";
/** A quiet traveling stroke reinforces direction without adding separate particles. */
export const Flow = memo(function Flow({
  d,
  color = palette.rgb,
  width = 2.2,
  animated = true,
  arrowhead = true,
}: {
  d: string;
  color?: string;
  width?: number;
  animated?: boolean;
  arrowhead?: boolean;
}) {
  const marker = useId().replace(/:/g, "");
  const phase = (d.length % 13) * 0.11;
  return (
    <g>
      {arrowhead && (
        <defs>
          <marker
            id={marker}
            viewBox="0 0 10 10"
            refX="8"
            refY="5"
            markerWidth="4"
            markerHeight="4"
            orient="auto-start-reverse"
          >
            <path
              d="M1 1L8 5L1 9"
              fill="none"
              stroke={color}
              strokeWidth="1.8"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </marker>
        </defs>
      )}
      <path
        d={d}
        fill="none"
        stroke={color}
        strokeOpacity=".5"
        strokeWidth={width}
        strokeLinecap="round"
        markerEnd={arrowhead ? `url(#${marker})` : undefined}
      />
      {animated && (
        <path
          d={d}
          pathLength="1"
          fill="none"
          stroke={color}
          strokeWidth={width}
          strokeLinecap="round"
          strokeDasharray=".2 .8"
          opacity="0"
        >
          <animate
            attributeName="stroke-dashoffset"
            from="1"
            to="0"
            dur="3.4s"
            begin={`${-phase}s`}
            repeatCount="indefinite"
          />
          <animate
            attributeName="opacity"
            values="0;.8;.8;0"
            keyTimes="0;.15;.75;1"
            dur="3.4s"
            begin={`${-phase}s`}
            repeatCount="indefinite"
          />
        </path>
      )}
    </g>
  );
});
/** Modality-colored film with perforations driven by the parent SVG playback clock. */
export function FilmFrame({
  x,
  y,
  width,
  height,
  color,
}: {
  x: number;
  y: number;
  width: number;
  height: number;
  color: string | readonly string[];
}) {
  const clip = `film-${useId().replace(/:/g, "")}`;
  return (
    <g aria-hidden="true">
      <defs>
        {typeof color !== "string" && (
          <linearGradient id={`${clip}-color`} x1="0" x2="1">
            {color.map((value, i) => (
              <stop
                key={value}
                offset={`${(i / (color.length - 1)) * 100}%`}
                stopColor={value}
              />
            ))}
          </linearGradient>
        )}
        <clipPath id={clip}>
          <rect x={x} y={y} width={width} height={height} rx="11" />
        </clipPath>
      </defs>
      <rect
        x={x}
        y={y}
        width={width}
        height={height}
        rx="11"
        fill={typeof color === "string" ? color : `url(#${clip}-color)`}
        fillOpacity=".32"
      />
      <g clipPath={`url(#${clip})`}>
        <g>
          {Array.from({ length: Math.ceil(width / 16) + 2 }, (_, i) => (
            <g key={i}>
              <rect
                x={x - 16 + i * 16}
                y={y + 3}
                width="6"
                height="3"
                rx="1"
                fill="#faf8f2"
              />
              <rect
                x={x - 16 + i * 16}
                y={y + height - 6}
                width="6"
                height="3"
                rx="1"
                fill="#faf8f2"
              />
            </g>
          ))}
          <animateTransform
            attributeName="transform"
            type="translate"
            from="0 0"
            to="16 0"
            dur="3.2s"
            repeatCount="indefinite"
          />
        </g>
      </g>
    </g>
  );
}

type Playback = {
  playing: boolean;
  progress: number | null;
  videoProgress?: number;
  motionTime?: number;
};
const DiagramPlaybackContext = createContext<Playback>({
  playing: true,
  progress: null,
});
export const useDiagramPlaying = () =>
  useContext(DiagramPlaybackContext).playing;
export function DiagramPlayback({
  player,
  children,
}: {
  player: {
    playing: boolean;
    progress: number | null;
    visible: boolean;
    videoProgress?: number;
    motionTime?: number;
  };
  children: ReactNode;
}) {
  const pausedProgress = player.playing ? null : player.progress;
  const value = useMemo(
    () => ({
      playing: player.playing && player.visible,
      progress: pausedProgress,
      videoProgress: player.videoProgress,
      motionTime: player.motionTime,
    }),
    [
      player.playing,
      player.visible,
      pausedProgress,
      player.videoProgress,
      player.motionTime,
    ],
  );
  return (
    <DiagramPlaybackContext.Provider value={value}>
      {children}
    </DiagramPlaybackContext.Provider>
  );
}
const NativeDiagramVideo = memo(function NativeDiagramVideo({
  src,
  poster,
}: {
  src: string;
  poster: string;
}) {
  const ref = useRef<HTMLVideoElement>(null);
  const { playing, progress, videoProgress } = useContext(
    DiagramPlaybackContext,
  );
  const [near, setNear] = useState(false);
  useEffect(() => {
    const node = ref.current;
    if (!node) return;
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          setNear(true);
          observer.disconnect();
        }
      },
      { rootMargin: "200px" },
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, []);
  const sync = () => {
    const node = ref.current;
    if (!node) return;
    if (videoProgress !== undefined) {
      node.pause();
      if (Number.isFinite(node.duration) && !node.seeking) {
        const target = Math.min(
          videoProgress * node.duration,
          Math.max(0, node.duration - 0.04),
        );
        if (Math.abs(node.currentTime - target) > 0.025)
          node.currentTime = target;
      }
    } else if (playing && !document.hidden && near)
      void node.play().catch(() => {});
    else {
      node.pause();
      if (progress !== null && Number.isFinite(node.duration))
        node.currentTime = Math.min(
          progress * node.duration,
          Math.max(0, node.duration - 0.04),
        );
    }
  };
  useEffect(sync, [playing, progress, videoProgress, near]);
  return (
    <video
      ref={ref}
      src={near ? asset(src) : undefined}
      poster={asset(poster)}
      muted
      playsInline
      loop
      preload="auto"
      onLoadedData={sync}
      onSeeked={videoProgress === undefined ? undefined : sync}
      aria-label="Multimodal video example"
    />
  );
});
type MediaLayer = {
  node: HTMLDivElement | null;
  width: number;
  height: number;
};
const MediaLayerContext = createContext<MediaLayer>({
  node: null,
  width: 1,
  height: 1,
});
/** Native video remains outside SVG to avoid Safari's transformed foreignObject compositing bug. */
export function DiagramSurface({
  width,
  height,
  children,
}: {
  width: number;
  height: number;
  children: ReactNode;
}) {
  const [node, setNode] = useState<HTMLDivElement | null>(null);
  const surfaceRef = useRef<HTMLDivElement>(null);
  const playback = useContext(DiagramPlaybackContext);
  useEffect(() => {
    const svg = surfaceRef.current?.querySelector("svg");
    if (!svg) return;
    if (playback.motionTime !== undefined) {
      svg.pauseAnimations();
      svg.setCurrentTime(playback.motionTime);
    } else if (playback.playing) svg.unpauseAnimations();
    else svg.pauseAnimations();
  }, [playback.playing, playback.motionTime]);
  const context = useMemo(
    () => ({ node, width, height }),
    [node, width, height],
  );
  return (
    <MediaLayerContext.Provider value={context}>
      <div className="diagram-surface" ref={surfaceRef}>
        {children}
        <div className="diagram-media-layer" ref={setNode} />
      </div>
    </MediaLayerContext.Provider>
  );
}
export function DiagramClip({
  src,
  poster,
  frames,
  x,
  y,
  width,
  height,
  round = 8,
}: {
  src?: string;
  poster: string;
  frames?: string;
  x: number;
  y: number;
  width: number;
  height: number;
  round?: number;
}) {
  const layer = useContext(MediaLayerContext);
  const video =
    src ??
    (frames
      ? example +
        ({
          rgb: "rgb_pred_uniwave_head",
          action: "action_pred_uniwave",
          "point-map": "pm_preview_uniwave_head",
        }[frames] ?? "rgb_pred_uniwave_head") +
        ".mp4"
      : undefined);
  if (!layer.node) return null;
  return createPortal(
    <div
      className={`diagram-clip ${frames === "action" ? "diagram-action-clip" : ""}`}
      style={{
        position: "absolute",
        left: `${(x / layer.width) * 100}%`,
        top: `${(y / layer.height) * 100}%`,
        width: `${(width / layer.width) * 100}%`,
        height: `${(height / layer.height) * 100}%`,
        borderRadius: round,
      }}
    >
      {video ? (
        <NativeDiagramVideo src={video} poster={poster} />
      ) : (
        <img src={asset(poster)} alt="Recorded robot observation" />
      )}
    </div>,
    layer.node,
  );
}
