import { useEffect, useRef, useState } from "react";

/** Native SVG and video motion: visibility changes are the only React updates. */
export function useAmbientMotion() {
  const containerRef = useRef<HTMLDivElement>(null);
  const [visible, setVisible] = useState(false);
  const [playing, setPlaying] = useState(true);
  useEffect(() => {
    const node = containerRef.current;
    if (!node) return;
    let inView = false;
    const media = matchMedia("(prefers-reduced-motion: reduce)");
    const preference = () => setPlaying(!media.matches);
    preference();
    media.addEventListener("change", preference);
    const visibility = () => setVisible(inView && !document.hidden);
    const observer = new IntersectionObserver(
      ([entry]) => {
        inView = entry.isIntersecting;
        visibility();
      },
      { threshold: 0.1 },
    );
    observer.observe(node);
    document.addEventListener("visibilitychange", visibility);
    return () => {
      observer.disconnect();
      media.removeEventListener("change", preference);
      document.removeEventListener("visibilitychange", visibility);
    };
  }, []);
  return { containerRef, visible, playing, setPlaying, progress: null };
}
