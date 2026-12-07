import { useRef, useState, type CSSProperties, type PointerEvent } from "react";
import { asset } from "../../lib/assets";
import { filmTimeAtPoint } from "../../lib/filmSeek";
import filmTiming from "../../data/film-timing.json";

const chapters = filmTiming.en.chapters;
const topicDefinitions = [
  ["S01", "Overview"],
  ["S05", "Architecture"],
  ["S06", "Action codec"],
  ["S07", "Benchmarks"],
  ["S08", "Capabilities"],
  ["S09", "Real robots"],
] as const;
const topics = topicDefinitions.map(([id, label], index) => {
  const start = chapters.find((chapter) => chapter.id === id)!.start;
  const next = topicDefinitions[index + 1];
  const end = next
    ? chapters.find((chapter) => chapter.id === next[0])!.start
    : filmTiming.en.duration;
  return { id, label, start, end, duration: end - start };
});
const topicAt = (seconds: number) =>
  topics.reduce(
    (current, topic) => (seconds >= topic.start ? topic : current),
    topics[0],
  );

function timestamp(seconds: number) {
  const value = Number.isFinite(seconds) ? Math.floor(seconds) : 0;
  return `${Math.floor(value / 60)}:${String(value % 60).padStart(2, "0")}`;
}
export function FilmSection() {
  const video = useRef<HTMLVideoElement>(null);
  const topicRails = useRef<Array<HTMLDivElement | null>>([]);
  const draggingPointer = useRef<number | null>(null);
  const [time, setTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [seeking, setSeeking] = useState(false);
  const currentTopic = topicAt(time);
  const timelineDuration = duration || filmTiming.en.duration;
  function seek(next: number) {
    const target = Math.max(0, Math.min(next, timelineDuration));
    if (video.current) video.current.currentTime = target;
    setTime(target);
  }

  // Keep the pointer captured across chapter boundaries, including wrapped rows.
  function seekAtPointer(event: PointerEvent<HTMLDivElement>) {
    const rails = topicRails.current.flatMap((node, index) => {
      if (!node) return [];
      const bounds = node.getBoundingClientRect();
      return [
        {
          left: bounds.left,
          right: bounds.right,
          top: bounds.top,
          bottom: bounds.bottom,
          start: topics[index].start,
          end: topics[index].end,
        },
      ];
    });
    const next = filmTimeAtPoint(event.clientX, event.clientY, rails);
    if (next !== undefined) seek(next);
  }

  function beginSeek(event: PointerEvent<HTMLDivElement>) {
    if (
      !duration ||
      !event.isPrimary ||
      event.button !== 0 ||
      !(event.target instanceof HTMLElement) ||
      !event.target.closest(".film-topic-seek")
    )
      return;
    event.preventDefault();
    draggingPointer.current = event.pointerId;
    setSeeking(true);
    event.currentTarget.setPointerCapture(event.pointerId);
    event.target
      .closest(".film-topic-seek")
      ?.querySelector("input")
      ?.focus({ preventScroll: true });
    seekAtPointer(event);
  }

  function finishSeek(event: PointerEvent<HTMLDivElement>) {
    if (draggingPointer.current !== event.pointerId) return;
    if (event.type === "pointerup") seekAtPointer(event);
    draggingPointer.current = null;
    setSeeking(false);
    if (event.currentTarget.hasPointerCapture(event.pointerId))
      event.currentTarget.releasePointerCapture(event.pointerId);
  }

  return (
    <section
      id="film"
      className="section film-section-v2"
      aria-labelledby="film-title"
    >
      <div className="film-section-heading">
        <h2 id="film-title">
          Introducing <span>UniWAVE</span>
        </h2>
      </div>
      <div className="film-player">
        <div className="film-screen">
          <video
            ref={video}
            src={`${asset("/media/film/UniWAVE-English.mp4")}?v=${filmTiming.en.frames}-${filmTiming.en.revision}`}
            poster={`${asset("/media/film/poster.webp")}?v=${filmTiming.en.frames}-${filmTiming.en.revision}`}
            width={1920}
            height={1080}
            playsInline
            preload="metadata"
            controls
            controlsList="nodownload"
            aria-label="Introducing UniWAVE"
            onTimeUpdate={() => setTime(video.current?.currentTime ?? 0)}
            onLoadedMetadata={() => setDuration(video.current?.duration ?? 0)}
          />
        </div>
        <div
          className={`film-topics${seeking ? " is-seeking" : ""}`}
          role="group"
          aria-label="Film topics"
          onPointerDown={beginSeek}
          onPointerMove={(event) => {
            if (draggingPointer.current === event.pointerId)
              seekAtPointer(event);
          }}
          onPointerUp={finishSeek}
          onPointerCancel={finishSeek}
          onLostPointerCapture={() => {
            draggingPointer.current = null;
            setSeeking(false);
          }}
        >
          {topics.map((topic, index) => {
            const progress = Math.max(
              0,
              Math.min(1, (time - topic.start) / topic.duration),
            );
            const active = currentTopic.id === topic.id;
            return (
              <div
                key={topic.id}
                className={`film-topic${active ? " is-current" : ""}${progress === 1 ? " is-complete" : ""}`}
                style={{ "--topic-progress": progress } as CSSProperties}
              >
                <div
                  className="film-topic-seek"
                  ref={(node) => {
                    topicRails.current[index] = node;
                  }}
                >
                  <span className="film-topic-track" aria-hidden="true">
                    <span />
                  </span>
                  {active && (
                    <span className="film-playhead" aria-hidden="true" />
                  )}
                  <input
                    type="range"
                    min={0}
                    max={topic.duration}
                    step={0.1}
                    value={progress * topic.duration}
                    disabled={!duration}
                    aria-label={`Seek within ${topic.label}`}
                    aria-valuetext={`${topic.label}, ${timestamp(topic.start + progress * topic.duration)}`}
                    onChange={(event) =>
                      seek(topic.start + Number(event.currentTarget.value))
                    }
                  />
                </div>
                <button
                  type="button"
                  aria-current={active ? "step" : undefined}
                  aria-label={`Jump to ${topic.label}`}
                  onClick={() => seek(topic.start)}
                >
                  {topic.label}
                </button>
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}
