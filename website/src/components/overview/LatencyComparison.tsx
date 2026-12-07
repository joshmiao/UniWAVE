import { RotateCcw, Check } from "lucide-react";
import { methodColors } from "../../lib/method-colors";
import { useEffect, useRef, useState, type CSSProperties } from "react";

const methods = [
  { name: "UniWAVE", mean: 0.80331, p95: 0.81576 },
  { name: "Fast-WAM", mean: 0.83997, p95: 0.89856 },
  { name: "Action Images", mean: 19.58, p95: 19.86 },
];

function LatencyRow({
  method,
  running,
  reducedMotion,
}: {
  method: (typeof methods)[number];
  running: boolean;
  reducedMotion: boolean;
}) {
  const [animated, setComplete] = useState(false);
  const complete = animated || (reducedMotion && running);
  return (
    <div
      className={`latency-table-row ${method.name === "UniWAVE" ? "ours" : ""} ${complete ? "is-complete" : ""}`}
      role="row"
    >
      <span
        className={`latency-row-fill ${running ? "is-running" : ""}`}
        aria-hidden="true"
        style={
          {
            "--duration": `${method.mean}s`,
            background:
              method.name === "UniWAVE"
                ? methodColors[method.name].solid
                : method.name === "Fast-WAM"
                  ? "#b9c2c7"
                  : "#dce1e4",
          } as CSSProperties
        }
        onAnimationEnd={(event) => {
          if (event.animationName === "latency-wash") setComplete(true);
        }}
      />
      {complete && (
        <span className="latency-finish" aria-hidden="true">
          <Check size={15} />
          <i />
          <i />
          <i />
          <i />
        </span>
      )}
      <span className="latency-name" role="rowheader">
        {method.name}
      </span>
      <strong role="cell">
        {method.mean.toFixed(3)}
        <span className="latency-value-unit"> s</span>
      </strong>
      <strong role="cell">
        {method.p95.toFixed(3)}
        <span className="latency-value-unit"> s</span>
      </strong>
    </div>
  );
}

export function LatencyComparison() {
  const ref = useRef<HTMLDivElement>(null);
  const [run, setRun] = useState(0);
  const [reducedMotion, setReducedMotion] = useState(false);
  useEffect(() => {
    const preference = matchMedia("(prefers-reduced-motion: reduce)");
    const update = () => setReducedMotion(preference.matches);
    update();
    preference.addEventListener("change", update);
    return () => preference.removeEventListener("change", update);
  }, []);
  const [visible, setVisible] = useState(false);
  useEffect(() => {
    const node = ref.current;
    if (!node) return;
    let inView = false;
    const update = () => setVisible(inView && !document.hidden);
    const observer = new IntersectionObserver(
      ([entry]) => {
        inView = entry.isIntersecting;
        update();
      },
      { threshold: 0.65 },
    );
    observer.observe(node);
    document.addEventListener("visibilitychange", update);
    return () => {
      observer.disconnect();
      document.removeEventListener("visibilitychange", update);
    };
  }, []);
  return (
    <div className="paradigm-latency evidence-card" ref={ref}>
      <div className="evidence-title">
        <h3>Inference latency</h3>
        <span>Lower is better</span>
      </div>
      <div className="latency-context evidence-context">
        <div className="latency-lead">
          <strong>
            0.80<span> s</span>
          </strong>
          <button
            className="latency-replay"
            type="button"
            onClick={() => setRun((n) => n + 1)}
          >
            <RotateCcw size={18} /> Replay timing
          </button>
        </div>
        <p>
          Generating a 32-action chunk on a single A800 using 10 denoising
          steps.
        </p>
      </div>
      <div
        className="latency-table"
        role="table"
        aria-label="Measured native inference latency in seconds. Each row fills over its actual mean duration."
      >
        <div className="latency-table-heading" role="row">
          <span role="columnheader">Method</span>
          <span role="columnheader">Mean</span>
          <span role="columnheader">P95</span>
        </div>
        <div className="latency-table-body" role="rowgroup">
          {methods.map((method) => (
            <LatencyRow
              key={`${method.name}-${run}-${visible}`}
              method={method}
              running={visible}
              reducedMotion={reducedMotion}
            />
          ))}
        </div>
      </div>
    </div>
  );
}
