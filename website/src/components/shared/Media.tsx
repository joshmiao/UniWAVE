import { useEffect, useRef, useState } from "react";
import { asset } from "../../lib/assets";

export function SyncedVideo({
  src,
  poster,
  time,
  fps,
  label,
}: {
  src: string;
  poster?: string;
  time: number;
  fps: number;
  label: string;
}) {
  const ref = useRef<HTMLVideoElement>(null);
  const [near, setNear] = useState(false);
  useEffect(() => {
    const node = ref.current;
    if (!node) return;
    const observer = new IntersectionObserver(
      ([e]) => {
        if (e.isIntersecting) {
          setNear(true);
          observer.disconnect();
        }
      },
      { rootMargin: "200px" },
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, [src]);
  const applyTime = () => {
    const v = ref.current;
    if (v && v.readyState >= 1) {
      const target = Math.min(time, Math.max(0, v.duration - 1 / fps));
      if (Math.abs(v.currentTime - target) > 0.01) v.currentTime = target;
    }
  };
  useEffect(applyTime, [time, src, fps]);
  return (
    <video
      ref={ref}
      src={near ? asset(src) : undefined}
      poster={poster ? asset(poster) : undefined}
      muted
      playsInline
      preload="auto"
      aria-label={label}
      onLoadedMetadata={applyTime}
    />
  );
}
