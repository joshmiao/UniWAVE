import { memo, useEffect, useRef } from "react";
import { ArrowRight } from "lucide-react";
import { GripperGlyph } from "../shared/GripperGlyph";

function Block({ color = "red" }: { color?: "red" | "green" | "blue" }) {
  const colors = {
    red: ["#ff6b68", "#da324e", "#ef4760"],
    green: ["#48d8a1", "#079e78", "#13b98c"],
    blue: ["#72b9ff", "#2874d7", "#3f95ef"],
  }[color];
  return (
    <>
      <path d="M-8 0L0-4L8 0L0 5Z" fill={colors[0]} />
      <path d="M-8 0V10L0 15V5Z" fill={colors[1]} />
      <path d="M0 5L8 0V10L0 15Z" fill={colors[2]} />
    </>
  );
}

/** Only the gripper and carried block repaint. Static geometry stays in SVG. */
function PickAndPlace({ playing }: { playing: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const elapsed = useRef(0);
  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    const keys = [0, 0.14, 0.23, 0.29, 0.42, 0.61, 0.76, 0.85, 0.93, 1];
    const ease = (t: number) => t * t * (3 - 2 * t);
    const blockPaths = [
      new Path2D("M-8 0L0-4L8 0L0 5Z"),
      new Path2D("M-8 0V10L0 15V5Z"),
      new Path2D("M0 5L8 0V10L0 15Z"),
    ];
    const red = ["#ff6b68", "#da324e", "#ef4760"];
    const finger = new Path2D(
      "M-19 4H-14V17L-16 22V38Q-16 40-18 40H-19Q-21 40-21 38V22L-19 17Z",
    );
    const block = (x: number, y: number) => {
      ctx.save();
      ctx.translate(x, y);
      blockPaths.forEach((path, i) => {
        ctx.fillStyle = red[i];
        ctx.fill(path);
      });
      ctx.restore();
    };
    const draw = () => {
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.scale(canvas.width / 220, canvas.height / 142);
      ctx.translate(8, 6);
      const phase = (elapsed.current % 8400) / 8400;
      // Alternate direction so both the block and gripper remain continuous
      // at the loop boundary, instead of resetting the object across the table.
      const reverse = Math.floor(elapsed.current / 8400) % 2 === 1;
      const source = reverse ? 153 : 45;
      const target = reverse ? 45 : 153;
      const poses = [
        [source, 24],
        [source, 54],
        [source, 54],
        [source, 54],
        [source, 24],
        [target, 24],
        [target, 54],
        [target, 54],
        [target, 24],
        [target, 24],
      ];
      let step = 0;
      while (step < keys.length - 2 && phase >= keys[step + 1]) step++;
      const t = ease((phase - keys[step]) / (keys[step + 1] - keys[step]));
      const x = poses[step][0] + (poses[step + 1][0] - poses[step][0]) * t;
      const y = poses[step][1] + (poses[step + 1][1] - poses[step][1]) * t;
      if (phase < 0.23) block(source, 82);
      if (phase >= 0.85) block(target, 82);
      const closure =
        phase < 0.14
          ? 0
          : phase < 0.23
            ? ease((phase - 0.14) / 0.09)
            : phase < 0.76
              ? 1
              : phase < 0.85
                ? 1 - ease((phase - 0.76) / 0.09)
                : 0;
      ctx.save();
      ctx.translate(x, y);
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      if (phase >= 0.23 && phase < 0.85) block(0, 28);
      const rounded = (
        a: number,
        b: number,
        w: number,
        h: number,
        r: number,
      ) => {
        ctx.beginPath();
        ctx.roundRect(a, b, w, h, r);
        ctx.fill();
      };
      // Parallel jaws travel under the palm. The blue contact pads meet the
      // block at ±8, so the illustrated grip stays flush throughout transport.
      for (const side of [1, -1]) {
        ctx.save();
        ctx.scale(side, 1);
        ctx.translate(closure * 6, 0);
        ctx.fillStyle = "#d9e8f0";
        ctx.strokeStyle = "#41617c";
        ctx.lineWidth = 1.35;
        ctx.fill(finger);
        ctx.stroke(finger);
        ctx.strokeStyle = "#f8fcff";
        ctx.lineWidth = 1.15;
        ctx.beginPath();
        ctx.moveTo(-17, 7);
        ctx.lineTo(-17, 17);
        ctx.lineTo(-19, 23);
        ctx.lineTo(-19, 35);
        ctx.stroke();
        ctx.fillStyle = "#3d7095";
        rounded(-17, 27, 3, 11, 0.8);
        ctx.fillStyle = "#6b8da5";
        ctx.beginPath();
        ctx.arc(-16.5, 10, 1.25, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }
      ctx.fillStyle = "#456783";
      rounded(-4, -23, 8, 13, 2.5);
      ctx.fillStyle = "#e5f0f7";
      ctx.strokeStyle = "#54758f";
      ctx.lineWidth = 1.3;
      rounded(-9, -16, 18, 8, 2.5);
      ctx.stroke();
      const palm = ctx.createLinearGradient(0, -9, 0, 7);
      palm.addColorStop(0, "#71b6e8");
      palm.addColorStop(1, "#3d83bc");
      ctx.fillStyle = palm;
      ctx.strokeStyle = "#345c7d";
      rounded(-20, -9, 40, 16, 4.5);
      ctx.stroke();
      ctx.fillStyle = "#d9f0ff";
      rounded(-7, -5, 14, 4, 1.6);
      ctx.fillStyle = "#2d618a";
      for (const screw of [-14, 14]) {
        ctx.beginPath();
        ctx.arc(screw, -1, 1.45, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    };
    const resize = new ResizeObserver(() => {
      const dpr = Math.min(devicePixelRatio || 1, 1.5);
      canvas.width = Math.max(1, Math.round(canvas.clientWidth * dpr));
      canvas.height = Math.max(1, Math.round(canvas.clientHeight * dpr));
      draw();
    });
    resize.observe(canvas);
    let frame = 0,
      last = performance.now();
    const tick = (now: number) => {
      if (now - last >= 1000 / 30) {
        elapsed.current += Math.min(now - last, 100);
        last = now;
        draw();
      }
      frame = requestAnimationFrame(tick);
    };
    if (playing) frame = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(frame);
      resize.disconnect();
    };
  }, [playing]);
  return (
    <canvas ref={ref} className="inference-gripper-layer" aria-hidden="true" />
  );
}

/** One continuous pick, lift and placement; offscreen clocks are suspended. */
export const ActionExecution = memo(function ActionExecution({
  playing,
  recovered,
}: {
  playing: boolean;
  recovered: boolean;
}) {
  return (
    <div className="inference-action-tail">
      <div className="inference-action-decoder">
        <ArrowRight size={21} />
        <svg
          viewBox="0 0 62 54"
          aria-hidden="true"
          className="action-pose-icon"
        >
          <path d="M16 39V13" stroke="#2877dc" />
          <path d="M16 39L43 47" stroke="#e24a64" />
          <path d="M16 39L36 22" stroke="#06a67e" />
          <path d="M12 18L16 13L20 18" stroke="#2877dc" />
          <path d="M37 41L43 47L35 49" stroke="#e24a64" />
          <path d="M29 23L36 22L35 29" stroke="#06a67e" />
          <circle cx="16" cy="39" r="3" fill="#365a7c" stroke="none" />
          <g transform="translate(47 17) scale(.34)">
            <GripperGlyph closure={0.45} />
          </g>
        </svg>
        <strong>Decode</strong>
        <span>Pose + gripper</span>
      </div>
      <ArrowRight className="inference-execute-arrow" size={21} />
      <div className="inference-robot-motion">
        <div className="inference-execution-scene">
          <svg
            viewBox="-8 -6 220 142"
            role="img"
            aria-label="The gripper closes around a red block, holds it securely, then lifts, carries and places it."
          >
            <path
              d="M10 88L99 59L195 88L105 122Z"
              fill="#dbeaf3"
              stroke="#adc9dc"
              strokeWidth="1"
            />
            <path
              d="M10 88V94L105 128V122M105 122L195 88V94L105 128"
              fill="#b8d5e9"
            />
            <path
              d="M45 19Q98-1 153 19"
              fill="none"
              stroke="#6caae1"
              strokeWidth="1.5"
              strokeDasharray="3 4"
            />
            <path
              d="M147 15L153 19L146 22M51 15L45 19L52 22"
              fill="none"
              stroke="#6caae1"
              strokeWidth="1.5"
            />
            <ellipse
              cx="45"
              cy="98"
              rx="14"
              ry="4"
              fill="#a4c1d4"
              opacity=".6"
            />
            <ellipse
              cx="153"
              cy="98"
              rx="14"
              ry="4"
              fill="#a4c1d4"
              opacity=".6"
            />
            <g transform="translate(99 77)">
              <Block color="green" />
            </g>
            <g transform="translate(117 96)">
              <Block color="blue" />
            </g>
          </svg>
          <PickAndPlace playing={playing} />
        </div>
        <strong>{recovered ? "Recover motion" : "Execute actions"}</strong>
      </div>
    </div>
  );
});
