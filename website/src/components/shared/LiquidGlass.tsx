import {
  Fragment,
  memo,
  useEffect,
  useId,
  useState,
  type RefObject,
} from "react";

// Optical model: Liquid Glass Studio, © 2024 Charles Yin (MIT).
// SVG backdrop-filter adaptation follows PrismWAM's navigation implementation.
// License: public/licenses/liquid-glass-studio.txt.
const optics = {
  radius: 18,
  bezel: 12,
  index: 1.65,
  distance: 47,
  dispersion: 0.09,
  blur: 1.6,
  saturation: 1.5,
  tint: 0.34,
  fresnel: 0.2,
  fresnelWidth: 30,
  glare: 1.09,
  glareWidth: 70,
  glareAngle: -53,
  convergence: 0.4,
  opposite: 0.44,
};
type GlassMaps = {
  width: number;
  height: number;
  scale: number;
  displacement: string;
  rim: string;
};

function createMaps(width: number, height: number): GlassMaps | null {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.round(width * dpr),
    h = Math.round(height * dpr);
  const displacement = document.createElement("canvas"),
    rim = document.createElement("canvas");
  displacement.width = rim.width = w;
  displacement.height = rim.height = h;
  const dc = displacement.getContext("2d"),
    rc = rim.getContext("2d");
  if (!dc || !rc) return null;
  const dd = dc.createImageData(w, h),
    rd = rc.createImageData(w, h);
  const offsets = new Float32Array(w * h),
    normalX = new Float32Array(w * h),
    normalY = new Float32Array(w * h);
  const radius = Math.min(optics.radius, height / 2),
    bezel = Math.min(optics.bezel, height / 2 - 1);
  const band = (depth: number, range: number) =>
    Math.min(1, Math.max(0, 1.2 - (depth / 1500) * (500 / range) ** 2) ** 5);
  let largest = 0;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const px = (x + 0.5) / dpr - width / 2,
        py = (y + 0.5) / dpr - height / 2;
      const qx = Math.abs(px) - (width / 2 - radius),
        qy = Math.abs(py) - (height / 2 - radius);
      const signedDistance =
        Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) +
        Math.min(Math.max(qx, qy), 0) -
        radius;
      let nx = 0,
        ny = 0;
      if (qx > 0 && qy > 0) {
        const length = Math.hypot(qx, qy) || 1;
        nx = qx / length;
        ny = qy / length;
      } else if (qx > qy) nx = 1;
      else ny = 1;
      nx *= Math.sign(px) || 1;
      ny *= Math.sign(py) || 1;
      const depth = Math.max(0, -signedDistance),
        index = y * w + x,
        pixel = index * 4;
      let offset = 0;
      if (depth < bezel) {
        const slope = 1 - depth / bezel,
          incident = Math.asin(Math.min(1, slope * slope));
        const refracted = Math.asin(Math.sin(incident) / optics.index);
        const room = Math.min(
          Math.abs(ny) > 0.001 ? (height - depth - 3) / Math.abs(ny) : 1e9,
          Math.abs(nx) > 0.001 ? (width - depth - 3) / Math.abs(nx) : 1e9,
        );
        offset = Math.max(
          0,
          Math.min(
            optics.distance * Math.tan(incident - refracted),
            room / (1 + optics.dispersion),
          ),
        );
      }
      offsets[index] = offset;
      normalX[index] = nx;
      normalY[index] = ny;
      largest = Math.max(largest, offset);
      let angle = Math.atan2(-ny, nx);
      if (angle < 0) angle += Math.PI * 2;
      const lobe =
        (angle - Math.PI / 4 + (optics.glareAngle * Math.PI) / 180) * 2;
      const opposite =
        (lobe > Math.PI * 1.5 && lobe < Math.PI * 3.5) || lobe < -Math.PI * 0.5;
      const glare =
        (0.5 + Math.sin(lobe) * 0.5) *
        (opposite ? 1.2 * optics.opposite : 1.2) *
        optics.glare;
      rd.data[pixel] =
        255 *
        Math.min(1, Math.max(0, glare) ** (0.1 + optics.convergence * 2)) *
        band(depth, optics.glareWidth);
      rd.data[pixel + 1] =
        255 * band(depth, optics.fresnelWidth) * optics.fresnel;
      rd.data[pixel + 3] = 255;
    }
  const half = Math.max(4, Math.ceil(largest));
  for (let k = 0; k < w * h; k++) {
    dd.data[k * 4] = 128 - ((normalX[k] * offsets[k]) / half) * 127;
    dd.data[k * 4 + 1] = 128 - ((normalY[k] * offsets[k]) / half) * 127;
    dd.data[k * 4 + 2] = 128;
    dd.data[k * 4 + 3] = 255;
  }
  dc.putImageData(dd, 0, 0);
  rc.putImageData(rd, 0, 0);
  return {
    width,
    height,
    scale: half * 2,
    displacement: displacement.toDataURL(),
    rim: rim.toDataURL(),
  };
}

const keepChannels = [
  "1 0 0 0 0  0 0 0 0 0  0 0 0 0 0  0 0 0 1 0",
  "0 0 0 0 0  0 1 0 0 0  0 0 0 0 0  0 0 0 1 0",
  "0 0 0 0 0  0 0 0 0 0  0 0 1 0 0  0 0 0 1 0",
];
function OpticalFilter({
  id,
  maps,
  dark = false,
}: {
  id: string;
  maps: GlassMaps;
  dark?: boolean;
}) {
  const rim = dark ? 0.15 : 1;
  return (
    <filter
      id={id}
      x="0"
      y="0"
      width="100%"
      height="100%"
      filterUnits="objectBoundingBox"
      primitiveUnits="userSpaceOnUse"
      colorInterpolationFilters="sRGB"
    >
      <feImage
        href={maps.displacement}
        x="0"
        y="0"
        width={maps.width}
        height={maps.height}
        preserveAspectRatio="none"
        result="map"
      />
      <feImage
        href={maps.rim}
        x="0"
        y="0"
        width={maps.width}
        height={maps.height}
        preserveAspectRatio="none"
        result="rim"
      />
      <feGaussianBlur
        in="SourceGraphic"
        stdDeviation={optics.blur}
        result="soft"
      />
      <feColorMatrix
        in="soft"
        type="saturate"
        values={String(optics.saturation)}
        result="src"
      />
      {[1 + optics.dispersion, 1, 1 - optics.dispersion].map(
        (factor, channel) => (
          <Fragment key={channel}>
            <feDisplacementMap
              in="src"
              in2="map"
              scale={maps.scale * factor}
              xChannelSelector="R"
              yChannelSelector="G"
              result={`d${channel}`}
            />
            <feColorMatrix
              in={`d${channel}`}
              type="matrix"
              values={keepChannels[channel]}
              result={`c${channel}`}
            />
          </Fragment>
        ),
      )}
      <feBlend in="c0" in2="c1" mode="screen" result="c01" />
      <feBlend in="c01" in2="c2" mode="screen" result="refracted" />
      <feFlood
        floodColor={dark ? "#12141d" : "#fff"}
        floodOpacity={dark ? 0.3 : optics.tint}
        result="tint"
      />
      <feComposite in="tint" in2="refracted" operator="over" result="glass" />
      <feColorMatrix
        in="refracted"
        type="saturate"
        values="1.8"
        result="glare-saturated"
      />
      <feComponentTransfer in="glare-saturated" result="glare-color">
        <feFuncR
          type="linear"
          slope={dark ? 0.9 : 0.4}
          intercept={dark ? 0.12 : 0.64}
        />
        <feFuncG
          type="linear"
          slope={dark ? 0.9 : 0.4}
          intercept={dark ? 0.12 : 0.64}
        />
        <feFuncB
          type="linear"
          slope={dark ? 0.9 : 0.4}
          intercept={dark ? 0.12 : 0.64}
        />
      </feComponentTransfer>
      <feColorMatrix
        in="rim"
        type="matrix"
        values={`0 0 0 0 0  0 0 0 0 0  0 0 0 0 0  ${rim} 0 0 0 0`}
        result="glare-mask"
      />
      <feComposite
        in="glare-color"
        in2="glare-mask"
        operator="in"
        result="glare"
      />
      <feColorMatrix
        in="rim"
        type="matrix"
        values={`0 0 0 0 1  0 0 0 0 1  0 0 0 0 1  0 ${rim} 0 0 0`}
        result="fresnel"
      />
      <feMerge>
        <feMergeNode in="glass" />
        <feMergeNode in="fresnel" />
        <feMergeNode in="glare" />
      </feMerge>
    </filter>
  );
}

/** Prism's complete optical pipeline, with its unembellished Safari/mobile fallback. */
export const LiquidGlassFilter = memo(function LiquidGlassFilter({
  target,
}: {
  target: RefObject<HTMLElement | null>;
}) {
  const id = `glass-${useId().replace(/[^a-zA-Z0-9_-]/g, "")}`;
  const [maps, setMaps] = useState<GlassMaps | null>(null);
  useEffect(() => {
    const element = target.current;
    if (
      !element ||
      !/Chrome\/\d+/.test(navigator.userAgent) ||
      /Firefox|FxiOS/.test(navigator.userAgent)
    )
      return;
    let frame = 0,
      lastSize = "";
    const update = () => {
      if (innerWidth < 900) return;
      const width = element.offsetWidth,
        height = element.offsetHeight,
        size = `${width}:${height}:${devicePixelRatio}`;
      if (!width || !height || size === lastSize) return;
      const result = createMaps(width, height);
      if (!result) return;
      lastSize = size;
      setMaps(result);
    };
    const schedule = () => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(update);
    };
    const observer = new ResizeObserver(schedule);
    observer.observe(element);
    schedule();
    window.addEventListener("resize", schedule);
    return () => {
      observer.disconnect();
      cancelAnimationFrame(frame);
      window.removeEventListener("resize", schedule);
      delete element.dataset.optical;
    };
  }, [target]);
  useEffect(() => {
    const element = target.current;
    if (!maps || !element) return;
    element.style.setProperty("--glass-light", `url(#${id}-light)`);
    element.style.setProperty("--glass-dark", `url(#${id}-dark)`);
    element.dataset.optical = "true";
    return () => {
      delete element.dataset.optical;
    };
  }, [id, maps, target]);
  return (
    <svg width="0" height="0" className="glass-filter-defs" aria-hidden="true">
      <defs>
        {maps && (
          <>
            <OpticalFilter id={`${id}-light`} maps={maps} />
            <OpticalFilter id={`${id}-dark`} maps={maps} dark />
          </>
        )}
      </defs>
    </svg>
  );
});
