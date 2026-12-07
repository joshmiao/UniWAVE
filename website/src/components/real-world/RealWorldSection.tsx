import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { Expand, Pause, Play, X } from "lucide-react";
import { loadRealClips } from "../../data/cases";
import type { RealClip } from "../../data/cases";
import { asset } from "../../lib/assets";
import "../../styles/real-world.css";
const settingName = (clip: RealClip) =>
  clip.condition === "standard" ? "Standard" : "Generalized";
// Task means from figures/plot_real_robot_score.py in the manuscript (10 trials / setting).
const taskScores: Record<string, [number, number]> = {
  pack3objects: [9.6, 10],
  stack3cups: [10, 9.75],
  insert_tubes: [10, 9],
  toast_bread: [10, 8.6],
};
const taskNotes: Record<string, { prompt: string; generalization: string }> = {
  pack3objects: {
    prompt: "Pack the three objects into the basket.",
    generalization: "New object colors + visual distractors",
  },
  stack3cups: {
    prompt: "Stack the three cups.",
    generalization: "New cup colors and sizes + visual distractors",
  },
  insert_tubes: {
    prompt: "Insert the tubes into the rack.",
    generalization:
      "Unseen positions, uncapped transparent tubes + distractors",
  },
  toast_bread: {
    prompt: "Put the bread in the toaster and start toasting.",
    generalization: "New bread colors and positions + visual distractors",
  },
};

function RealClipCard({
  clip,
  speed,
  playing,
  onOpen,
}: {
  clip: RealClip;
  speed: number;
  playing: boolean;
  onOpen: (clip: RealClip, time: number, button: HTMLButtonElement) => void;
}) {
  const video = useRef<HTMLVideoElement>(null),
    [near, setNear] = useState(false),
    [visible, setVisible] = useState(false);
  useEffect(() => {
    const node = video.current;
    if (!node) return;
    const observer = new IntersectionObserver(
      ([entry]) => {
        setVisible(entry.isIntersecting);
        if (entry.isIntersecting) setNear(true);
      },
      { rootMargin: "80px" },
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    const node = video.current;
    if (!node) return;
    node.playbackRate = speed;
    if (playing && visible && !document.hidden)
      void node.play().catch(() => {});
    else node.pause();
  }, [playing, visible, speed, near]);
  return (
    <figure className="real-clip-card">
      <button
        className="real-clip-open"
        aria-label={`Enlarge ${clip.title}, ${settingName(clip)}`}
        onClick={(e) =>
          onOpen(clip, video.current?.currentTime ?? 0, e.currentTarget)
        }
      >
        <video
          ref={video}
          src={near ? asset(clip.url) : undefined}
          poster={asset(clip.poster)}
          muted
          playsInline
          loop
          preload="metadata"
          aria-label={`${clip.title}, ${settingName(clip)}`}
          onLoadedMetadata={() => {
            if (video.current) video.current.playbackRate = speed;
          }}
        />
        <span className="real-expand">
          <Expand size={16} />
        </span>
      </button>
      <figcaption>
        <strong>
          {settingName(clip)}{" "}
          <b>
            {taskScores[clip.taskId][
              clip.condition === "standard" ? 0 : 1
            ].toFixed(2)}
            <small>/10</small>
          </b>
        </strong>
        <span>{Math.round(clip.duration)} s</span>
      </figcaption>
    </figure>
  );
}
function EnlargedClip({
  clip,
  time,
  speed,
  onSpeed,
  onClose,
}: {
  clip: RealClip;
  time: number;
  speed: number;
  onSpeed: (speed: number) => void;
  onClose: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null),
    video = useRef<HTMLVideoElement>(null);
  useEffect(() => {
    dialog.current?.showModal();
    const previous = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      document.body.style.overflow = previous;
    };
  }, []);
  useEffect(() => {
    if (video.current) video.current.playbackRate = speed;
  }, [speed]);
  return createPortal(
    <dialog
      className="real-lightbox"
      ref={dialog}
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      onClick={(e) => {
        if (e.target === e.currentTarget) {
          const r = e.currentTarget.getBoundingClientRect();
          if (
            e.clientX < r.left ||
            e.clientX > r.right ||
            e.clientY < r.top ||
            e.clientY > r.bottom
          )
            onClose();
        }
      }}
    >
      <header>
        <div>
          <strong>{clip.title}</strong>
          <span>
            {settingName(clip)} · {Math.round(clip.duration)} s
          </span>
        </div>
        <label>
          <span>Playback</span>
          <select
            name="expanded-playback-speed"
            aria-label="Expanded video speed"
            value={speed}
            onChange={(e) => onSpeed(Number(e.target.value))}
          >
            {[1, 2, 4, 8].map((n) => (
              <option key={n} value={n}>
                {n}×
              </option>
            ))}
          </select>
        </label>
        <button aria-label="Close expanded video" onClick={onClose}>
          <X size={21} />
        </button>
      </header>
      <video
        ref={video}
        src={asset(clip.url)}
        poster={asset(clip.poster)}
        controls
        autoPlay
        muted
        playsInline
        onLoadedMetadata={() => {
          if (video.current) {
            video.current.currentTime = time;
            video.current.playbackRate = speed;
          }
        }}
        aria-label={`${clip.title}, ${settingName(clip)}, expanded playback`}
      />
    </dialog>,
    document.body,
  );
}
export default function RealWorldSection() {
  const [clips, setClips] = useState<RealClip[]>([]),
    [speed, setSpeed] = useState(4),
    [playing, setPlaying] = useState(
      () => !matchMedia("(prefers-reduced-motion: reduce)").matches,
    ),
    [error, setError] = useState(false);
  const [selected, setSelected] = useState<{
      clip: RealClip;
      time: number;
    } | null>(null),
    [pageVisible, setPageVisible] = useState(!document.hidden);
  const opener = useRef<HTMLButtonElement | null>(null);
  useEffect(() => {
    loadRealClips()
      .then(setClips)
      .catch(() => setError(true));
    const hidden = () => setPageVisible(!document.hidden);
    document.addEventListener("visibilitychange", hidden);
    return () => document.removeEventListener("visibilitychange", hidden);
  }, []);
  return (
    <section className="section real-section" id="real-world">
      <header className="real-demo-heading">
        <div>
          <p className="section-kicker">Visualization / Real robots</p>
          <h3>Real-world robot experiments</h3>
        </div>
        <div className="real-score-pair">
          <div>
            <strong>
              9.90<small>/10</small>
            </strong>
            <span>Standard</span>
          </div>
          <div>
            <strong>
              9.34<small>/10</small>
            </strong>
            <span>Generalized</span>
          </div>
        </div>
      </header>
      <p className="section-intro">
        On the AgileX Cobot Magic robot, UniWAVE performs four manipulation
        tasks spanning precision, contact and multi-step coordination. Each pair
        compares a standard setting with changes to objects or their
        surroundings. Scores measure task progress out of 10, averaged over 10
        trials per setting.
      </p>
      <div className="real-gallery-toolbar">
        <span>
          <strong>One video model</strong>
          <i />
          AgileX Cobot Magic
          <i />
          {clips.length} demonstrations
          <i />
          Task means /10 · 10 trials per setting
        </span>
        <p className="real-mobile-protocol">
          Task means /10 · 10 trials per setting
        </p>
        <div>
          <button onClick={() => setPlaying((v) => !v)}>
            {playing ? <Pause size={15} /> : <Play size={15} />}{" "}
            {playing ? "Pause all" : "Play all"}
          </button>
          <label>
            <span>Speed</span>
            <select
              name="gallery-playback-speed"
              aria-label="Gallery playback speed"
              value={speed}
              onChange={(e) => setSpeed(Number(e.target.value))}
            >
              {[1, 2, 4, 8].map((n) => (
                <option key={n} value={n}>
                  {n}×
                </option>
              ))}
            </select>
          </label>
        </div>
      </div>
      <div className="real-gallery">
        {Object.entries(taskNotes).map(([task, note]) => (
          <article className="real-task-row" key={task}>
            <header>
              <h3>{note.prompt}</h3>
              <p>
                <strong>Generalized</strong>
                <span>{note.generalization}</span>
              </p>
            </header>
            <div className="real-task-pair">
              {clips
                .filter((c) => c.taskId === task)
                .map((clip) => (
                  <RealClipCard
                    key={clip.id}
                    clip={clip}
                    speed={speed}
                    playing={playing && pageVisible && !selected}
                    onOpen={(clip, time, button) => {
                      opener.current = button;
                      setSelected({ clip, time });
                    }}
                  />
                ))}
            </div>
          </article>
        ))}
      </div>
      {selected && (
        <EnlargedClip
          {...selected}
          speed={speed}
          onSpeed={setSpeed}
          onClose={() => {
            setSelected(null);
            requestAnimationFrame(() =>
              opener.current?.focus({ preventScroll: true }),
            );
          }}
        />
      )}
      {error && (
        <p role="status">
          These demonstrations could not be loaded. Reload the page to try
          again.
        </p>
      )}
    </section>
  );
}
