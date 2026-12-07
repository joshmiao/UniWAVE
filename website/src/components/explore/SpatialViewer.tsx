import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { Line2 } from "three/examples/jsm/lines/Line2.js";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";
import { LineGeometry } from "three/examples/jsm/lines/LineGeometry.js";
import { RotateCcw, Move3D } from "lucide-react";
import { StreamMark } from "../shared/StreamMark";
import { AxisCompass, orientCompass } from "../shared/AxisCompass";
import type { GeometryStream, Trajectory } from "../../data/cases";
import { asset } from "../../lib/assets";
import {
  getCloudSample,
  getTrajectorySample,
  getTrajectorySegments,
} from "../../lib/timeline";
import type { WindowSample } from "../../lib/timeline";
import {
  timeColor,
  trajectoryTimeExtent,
  trajectoryTimes,
  TIME_GRADIENT,
} from "../../lib/trajectory-colors";

type Path = {
  xyz: number[][];
  color: string;
  colors: string[];
  dashed: boolean;
  neutral?: boolean;
  arm: 0 | 1;
  label?: string;
  source: string;
  times: number[];
};
type PathMarker = {
  xyz: number[];
  color: string;
  neutral: boolean;
  arm: 0 | 1;
};
function SceneCanvas({
  cloud,
  paths,
  markers,
  index,
  pointSize = 4,
  cameraSpace = false,
  identity,
  legend,
  timeKey = false,
  viewLabel,
  footer,
}: {
  cloud?: Float32Array;
  paths?: Path[];
  markers?: PathMarker[];
  index: number;
  pointSize?: number;
  cameraSpace?: boolean;
  identity: string;
  legend?: { label: string; color: string; dashed?: boolean }[];
  timeKey?: boolean;
  viewLabel?: string;
  footer?: ReactNode;
}) {
  const container = useRef<HTMLDivElement>(null);
  const compass = useRef<SVGSVGElement>(null);
  const hoverData = useRef({ cloud, paths });
  hoverData.current = { cloud, paths };
  const [hover, setHover] = useState<{
    x: number;
    y: number;
    px: number;
    py: number;
    label: string;
    xyz: number[];
    time?: number;
  } | null>(null);
  const sceneRef = useRef<{
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    renderer: THREE.WebGLRenderer;
    controls: OrbitControls;
    group: THREE.Group;
    markerGroup: THREE.Group;
    guides: THREE.Group;
    fit: () => void;
    draw: () => void;
  } | null>(null);
  const [error, setError] = useState(false);
  const [reset, setReset] = useState(0);
  const [gridStep, setGridStep] = useState<number>();
  const fitted = useRef("");
  useEffect(() => {
    const host = container.current;
    if (!host) return;
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: true,
        preserveDrawingBuffer: true,
      });
    } catch {
      setError(true);
      return;
    }
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.setClearColor(0xf5f7fa, 1);
    host.appendChild(renderer.domElement);
    renderer.domElement.tabIndex = 0;
    renderer.domElement.setAttribute(
      "aria-label",
      "Interactive 3D view. Drag to orbit, scroll to zoom, arrow keys to rotate, R to reset.",
    );
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(
      40,
      host.clientWidth / Math.max(host.clientHeight, 1),
      0.001,
      1000,
    );
    camera.up.set(0, cameraSpace ? 1 : 0, cameraSpace ? 0 : 1);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = false;
    controls.maxDistance = 100;
    const group = new THREE.Group();
    const markerGroup = new THREE.Group();
    const guides = new THREE.Group();
    let cameraEdited = false;
    controls.addEventListener("start", () => {
      cameraEdited = true;
    });
    scene.add(group, guides, markerGroup);
    const draw = () => {
      if (!renderer.getContext().isContextLost())
        renderer.render(scene, camera);
      orientCompass(compass.current, camera, cameraSpace);
    };
    const lost = (event: Event) => {
      event.preventDefault();
      setError(true);
    };
    const restored = () => {
      setError(false);
      draw();
    };
    renderer.domElement.addEventListener("webglcontextlost", lost);
    renderer.domElement.addEventListener("webglcontextrestored", restored);
    const fit = () => {
      const bounds = new THREE.Box3().setFromObject(group);
      if (bounds.isEmpty()) return;
      cameraEdited = false;
      const center = bounds.getCenter(new THREE.Vector3());
      const radius = Math.max(
        bounds.getSize(new THREE.Vector3()).length() / 2,
        0.02,
      );
      controls.target.copy(center);
      const verticalFov = THREE.MathUtils.degToRad(camera.fov);
      const horizontalFov =
        2 * Math.atan(Math.tan(verticalFov / 2) * camera.aspect);
      const direction = new THREE.Vector3(
        cameraSpace ? 0.12 : 1,
        cameraSpace ? 0.08 : -1.5,
        cameraSpace ? 1.8 : 1.65,
      ).normalize();
      const right = new THREE.Vector3()
        .crossVectors(camera.up, direction)
        .normalize();
      const up = new THREE.Vector3().crossVectors(direction, right).normalize();
      let fitDistance = 0.02;
      const include = (point: THREE.Vector3) => {
        point.sub(center);
        const depth = point.dot(direction);
        fitDistance = Math.max(
          fitDistance,
          depth + Math.abs(point.dot(right)) / Math.tan(horizontalFov / 2),
          depth + Math.abs(point.dot(up)) / Math.tan(verticalFov / 2),
        );
      };
      // Fit the visible points, rather than a diagonal bounding sphere that
      // leaves a deep point cloud looking very small in a wide viewport.
      if (cameraSpace) {
        group.traverse((node) => {
          if (!(node instanceof THREE.Points)) return;
          const positions = node.geometry.getAttribute("position");
          for (let n = 0; n < positions.count; n++)
            include(new THREE.Vector3().fromBufferAttribute(positions, n));
        });
      } else {
        group.traverse((node) => {
          if (!(node instanceof Line2)) return;
          for (const name of ["instanceStart", "instanceEnd"]) {
            const positions = node.geometry.getAttribute(name);
            if (!positions) continue;
            for (let n = 0; n < positions.count; n++)
              include(new THREE.Vector3().fromBufferAttribute(positions, n));
          }
        });
      }
      camera.position
        .copy(center)
        .addScaledVector(direction, fitDistance * (cameraSpace ? 1.14 : 1.27));
      camera.near = Math.max(radius / 1000, 0.0001);
      camera.far = radius * 100;
      camera.updateProjectionMatrix();
      controls.minDistance = radius * 0.1;
      controls.maxDistance = radius * 15;
      controls.update();
      draw();
    };
    const resize = new ResizeObserver(() => {
      const w = host.clientWidth,
        h = host.clientHeight;
      renderer.setSize(w, h);
      camera.aspect = w / Math.max(h, 1);
      camera.updateProjectionMatrix();
      group.traverse((node) => {
        if (node instanceof Line2)
          (node.material as LineMaterial).resolution.set(w, h);
      });
      if (!cameraEdited && group.children.length) fit();
      else draw();
    });
    resize.observe(host);
    // These scenes render on demand. Keep their last frame and redraw on return
    // so a suspended tab, an export, or a viewport resize cannot leave a blank canvas.
    const visible = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) draw();
    });
    visible.observe(host);
    const resume = () => {
      if (!document.hidden) draw();
    };
    document.addEventListener("visibilitychange", resume);
    controls.addEventListener("change", draw);
    const keys = (event: KeyboardEvent) => {
      if (event.key.toLowerCase() === "r") {
        fit();
        return;
      }
      if (
        ![
          "ArrowLeft",
          "ArrowRight",
          "ArrowUp",
          "ArrowDown",
          "+",
          "-",
          "=",
        ].includes(event.key)
      )
        return;
      event.preventDefault();
      cameraEdited = true;
      const offset = camera.position.clone().sub(controls.target);
      if (event.key === "+" || event.key === "=") offset.multiplyScalar(0.9);
      else if (event.key === "-") offset.multiplyScalar(1.1);
      else {
        const axis =
          event.key === "ArrowLeft" || event.key === "ArrowRight"
            ? camera.up
            : new THREE.Vector3().crossVectors(offset, camera.up).normalize();
        offset.applyAxisAngle(
          axis,
          ["ArrowLeft", "ArrowUp"].includes(event.key) ? 0.12 : -0.12,
        );
      }
      camera.position.copy(controls.target).add(offset);
      controls.update();
      draw();
    };
    renderer.domElement.addEventListener("keydown", keys);
    let dragging = false;
    let hoverFrame = 0;
    const inspect = (event: PointerEvent, tap = false) => {
      if (dragging || (event.pointerType === "touch" && !tap)) return;
      cancelAnimationFrame(hoverFrame);
      hoverFrame = requestAnimationFrame(() => {
        const rect = renderer.domElement.getBoundingClientRect();
        const mx = event.clientX - rect.left,
          my = event.clientY - rect.top;
        const vector = new THREE.Vector3();
        const project = (xyz: number[]) => {
          vector
            .set(
              xyz[0],
              cameraSpace ? -xyz[1] : xyz[1],
              cameraSpace ? -xyz[2] : xyz[2],
            )
            .project(camera);
          return [
            ((vector.x + 1) * rect.width) / 2,
            ((1 - vector.y) * rect.height) / 2,
            vector.z,
          ];
        };
        let closest = 9 * 9;
        let hit: NonNullable<typeof hover> | null = null;
        const take = (
          xyz: number[],
          p: number[],
          distance: number,
          label: string,
          time?: number,
        ) => {
          if (p[2] < -1 || p[2] > 1 || distance >= closest) return;
          closest = distance;
          hit = {
            x: Math.max(8, Math.min(rect.width - 232, mx + 14)),
            y: Math.max(8, Math.min(rect.height - 71, my - 69)),
            px: p[0],
            py: p[1],
            label,
            xyz,
            time: Number.isFinite(time) ? time : undefined,
          };
        };
        const data = hoverData.current;
        data.paths?.forEach((path) => {
          const projected = path.xyz.map(project);
          path.xyz.forEach((_xyz, i) => {
            const p = projected[i];
            let distance = (p[0] - mx) ** 2 + (p[1] - my) ** 2;
            let at = i;
            if (i > 0) {
              const a = projected[i - 1],
                dx = p[0] - a[0],
                dy = p[1] - a[1];
              const t = Math.max(
                0,
                Math.min(
                  1,
                  ((mx - a[0]) * dx + (my - a[1]) * dy) /
                    (dx * dx + dy * dy || 1),
                ),
              );
              const segmentDistance =
                (a[0] + t * dx - mx) ** 2 + (a[1] + t * dy - my) ** 2;
              if (segmentDistance < distance) {
                distance = segmentDistance;
                at = t < 0.5 ? i - 1 : i;
              }
            }
            // Report an actual recorded sample; never invent an interpolated pose.
            take(
              path.xyz[at],
              projected[at],
              distance,
              `${path.source} · ${path.arm === 0 ? "L" : "R"}`,
              path.times[at],
            );
          });
        });
        if (data.cloud)
          for (let i = 0; i < data.cloud.length; i += 6) {
            const xyz = [data.cloud[i], data.cloud[i + 1], data.cloud[i + 2]];
            const p = project(xyz);
            take(
              xyz,
              p,
              (p[0] - mx) ** 2 + (p[1] - my) ** 2,
              "Camera coordinates",
            );
          }
        setHover(hit);
      });
    };
    const leave = () => {
      cancelAnimationFrame(hoverFrame);
      setHover(null);
    };
    const startOrbit = () => {
      dragging = true;
      leave();
    };
    const endOrbit = () => {
      dragging = false;
    };
    let pointerStart = [0, 0];
    const pointerDown = (event: PointerEvent) => {
      pointerStart = [event.clientX, event.clientY];
    };
    const pointerUp = (event: PointerEvent) => {
      if (
        Math.hypot(
          event.clientX - pointerStart[0],
          event.clientY - pointerStart[1],
        ) < 4
      ) {
        dragging = false;
        inspect(event, true);
      }
    };
    controls.addEventListener("start", startOrbit);
    controls.addEventListener("end", endOrbit);
    controls.addEventListener("change", leave);
    renderer.domElement.addEventListener("pointermove", inspect);
    renderer.domElement.addEventListener("pointerleave", leave);
    renderer.domElement.addEventListener("pointerdown", pointerDown);
    renderer.domElement.addEventListener("pointerup", pointerUp);
    sceneRef.current = {
      scene,
      camera,
      renderer,
      controls,
      group,
      markerGroup,
      guides,
      fit,
      draw,
    };
    return () => {
      cancelAnimationFrame(hoverFrame);
      renderer.domElement.removeEventListener("pointermove", inspect);
      renderer.domElement.removeEventListener("pointerleave", leave);
      renderer.domElement.removeEventListener("pointerdown", pointerDown);
      renderer.domElement.removeEventListener("pointerup", pointerUp);
      resize.disconnect();
      visible.disconnect();
      document.removeEventListener("visibilitychange", resume);
      controls.dispose();
      scene.traverse((node) => {
        if (
          node instanceof THREE.Points ||
          node instanceof THREE.Line ||
          node instanceof THREE.Mesh ||
          node instanceof THREE.Sprite
        ) {
          if ("geometry" in node) node.geometry.dispose();
          (Array.isArray(node.material)
            ? node.material
            : [node.material]
          ).forEach((m) => {
            if ("map" in m) (m.map as THREE.Texture | null)?.dispose();
            m.dispose();
          });
        }
      });
      renderer.domElement.removeEventListener("keydown", keys);
      renderer.domElement.removeEventListener("webglcontextlost", lost);
      renderer.domElement.removeEventListener("webglcontextrestored", restored);
      renderer.dispose();
      renderer.forceContextLoss();
      renderer.domElement.remove();
      sceneRef.current = null;
      fitted.current = "";
    };
  }, [cameraSpace]);
  useEffect(() => setHover(null), [index, identity, cloud]);
  useEffect(() => {
    const api = sceneRef.current;
    if (!api) return;
    const { group, guides, draw, fit } = api;
    const dispose = (node: THREE.Object3D) => {
      if (
        node instanceof THREE.Points ||
        node instanceof THREE.Line ||
        node instanceof THREE.Mesh ||
        node instanceof THREE.Sprite
      ) {
        if ("geometry" in node) node.geometry.dispose();
        const m = node.material;
        (Array.isArray(m) ? m : [m]).forEach((v) => {
          if ("map" in v) (v.map as THREE.Texture | null)?.dispose();
          v.dispose();
        });
      }
    };
    group.traverse(dispose);
    guides.traverse(dispose);
    group.clear();
    guides.clear();
    if (cloud) {
      const positions = new Float32Array(cloud.length / 2),
        colors = new Float32Array(cloud.length / 2);
      const linear = (v: number) =>
        v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
      for (let n = 0; n < cloud.length / 6; n++) {
        positions[n * 3] = cloud[n * 6];
        positions[n * 3 + 1] = -cloud[n * 6 + 1];
        positions[n * 3 + 2] = -cloud[n * 6 + 2];
        colors[n * 3] = linear(cloud[n * 6 + 3]);
        colors[n * 3 + 1] = linear(cloud[n * 6 + 4]);
        colors[n * 3 + 2] = linear(cloud[n * 6 + 5]);
      }
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute(
        "position",
        new THREE.BufferAttribute(positions, 3),
      );
      geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
      const material = new THREE.PointsMaterial({
        vertexColors: true,
        size: pointSize,
        sizeAttenuation: false,
      });
      material.onBeforeCompile = (shader) => {
        shader.fragmentShader = shader.fragmentShader.replace(
          "#include <clipping_planes_fragment>",
          "#include <clipping_planes_fragment>\nif (distance(gl_PointCoord, vec2(0.5)) > 0.5) discard;",
        );
      };
      group.add(new THREE.Points(geometry, material));
    }
    paths?.forEach((path) => {
      const geometry = new LineGeometry();
      geometry.setPositions(path.xyz.flat());
      geometry.setColors(
        path.colors.flatMap((color) => new THREE.Color(color).toArray()),
      );
      const length = path.xyz
        .slice(1)
        .reduce(
          (sum, xyz, i) =>
            sum + Math.hypot(...xyz.map((v, axis) => v - path.xyz[i][axis])),
          0,
        );
      const dash = Math.max(0.002, length / 22);
      const material = new LineMaterial({
        color: path.neutral ? "#35475e" : "#ffffff",
        vertexColors: !path.neutral,
        linewidth: path.dashed ? 5.5 : 3.6,
        dashed: path.dashed,
        dashSize: dash,
        gapSize: dash * 0.6,
        depthTest: false,
        resolution: new THREE.Vector2(
          container.current?.clientWidth || 800,
          container.current?.clientHeight || 370,
        ),
      });
      const line = new Line2(geometry, material);
      line.renderOrder = path.dashed ? 1 : 2;
      line.computeLineDistances();
      group.add(line);
      if (path.label && path.xyz.length) {
        const labelCanvas = document.createElement("canvas");
        labelCanvas.width = labelCanvas.height = 96;
        const context = labelCanvas.getContext("2d")!;
        context.fillStyle = "#fffefa";
        context.beginPath();
        context.arc(48, 48, 40, 0, Math.PI * 2);
        context.fill();
        context.fillStyle = "#243f59";
        context.font = "700 58px sans-serif";
        context.textAlign = "center";
        context.textBaseline = "middle";
        context.fillText(path.label, 48, 51);
        const texture = new THREE.CanvasTexture(labelCanvas);
        const label = new THREE.Sprite(
          new THREE.SpriteMaterial({ map: texture, depthTest: false }),
        );
        const extent = Math.max(
          new THREE.Box3()
            .setFromPoints(
              paths!.flatMap((p) =>
                p.xyz.map(
                  (xyz) =>
                    new THREE.Vector3(...(xyz as [number, number, number])),
                ),
              ),
            )
            .getSize(new THREE.Vector3())
            .length(),
          0.05,
        );
        label.position.fromArray(path.xyz[0]);
        label.position.z += extent * 0.045;
        label.scale.setScalar(extent * 0.065);
        label.renderOrder = 5;
        group.add(label);
      }
    });
    if (paths?.length) {
      const bounds = new THREE.Box3().setFromObject(group);
      const size = bounds.getSize(new THREE.Vector3());
      const center = bounds.getCenter(new THREE.Vector3());
      const extent = Math.max(size.x, size.y, size.z, 0.03);
      const rawStep = extent / 5;
      const power = 10 ** Math.floor(Math.log10(rawStep));
      const step =
        [1, 2, 5, 10].find((value) => value * power >= rawStep)! * power;
      const span = step * 8;
      const grid = new THREE.GridHelper(span, 8, 0x8ba4b9, 0xb3c4d3);
      grid.rotation.x = Math.PI / 2;
      grid.position.set(center.x, center.y, bounds.min.z - extent * 0.12);
      const materials = Array.isArray(grid.material)
        ? grid.material
        : [grid.material];
      materials.forEach((material) => {
        material.transparent = true;
        material.opacity = 0.65;
      });
      guides.add(grid);
      setGridStep(step);
    } else setGridStep(undefined);
    if (group.children.length && fitted.current !== `${identity}-${reset}`) {
      fitted.current = `${identity}-${reset}`;
      fit();
    } else draw();
  }, [cloud, paths, identity]);
  useEffect(() => {
    const api = sceneRef.current;
    if (!api) return;
    // Paths, labels and grid stay on the GPU while only the current samples move.
    const { markerGroup, draw } = api;
    markerGroup.children.forEach((marker) => {
      marker.visible = false;
    });
    markers?.forEach((at, i) => {
      const shape = `${at.arm}-${at.neutral}`;
      const key = `${i}-${shape}`;
      let marker = markerGroup.children.find(
        (node) => node.userData.key === key,
      ) as THREE.Points<THREE.BufferGeometry, THREE.PointsMaterial> | undefined;
      if (!marker) {
        const material = new THREE.PointsMaterial({
          sizeAttenuation: false,
          depthTest: false,
        });
        material.onBeforeCompile = (shader) => {
          shader.fragmentShader = shader.fragmentShader.replace(
            "#include <clipping_planes_fragment>",
            `#include <clipping_planes_fragment>\nfloat d = ${at.arm === 0 ? "distance(gl_PointCoord, vec2(0.5))" : "abs(gl_PointCoord.x - 0.5) + abs(gl_PointCoord.y - 0.5)"}; if (d > 0.5${at.neutral ? " || d < 0.32" : ""}) discard;`,
          );
        };
        material.customProgramCacheKey = () => shape;
        marker = new THREE.Points(
          new THREE.BufferGeometry().setFromPoints([new THREE.Vector3()]),
          material,
        );
        marker.userData.key = key;
        marker.renderOrder = 4;
        markerGroup.add(marker);
      }
      marker.visible = true;
      marker.position.fromArray(at.xyz);
      marker.material.color.set(at.neutral ? "#35475e" : at.color);
      marker.material.size = at.neutral ? 16 : 11;
    });
    [...markerGroup.children].forEach((node) => {
      if (node.visible) return;
      const marker = node as THREE.Points<
        THREE.BufferGeometry,
        THREE.PointsMaterial
      >;
      marker.geometry.dispose();
      marker.material.dispose();
      markerGroup.remove(marker);
    });
    draw();
  }, [markers]);
  useEffect(() => {
    const api = sceneRef.current;
    if (!api) return;
    api.group.traverse((node) => {
      if (node instanceof THREE.Points)
        (node.material as THREE.PointsMaterial).size = pointSize;
    });
    api.draw();
  }, [pointSize]);
  useEffect(() => {
    if (reset) sceneRef.current?.fit();
  }, [reset]);
  return (
    <div
      className={`spatial-shell ${cameraSpace ? "camera-space" : "robot-space"}`}
    >
      <div className="spatial-canvas" ref={container} />
      <AxisCompass
        compassRef={compass}
        label={
          cameraSpace
            ? "Camera axes: X right, Y down, Z forward"
            : "Robot axes: X, Y and Z"
        }
      />
      {error && (
        <div className="viewer-message">
          The 3D view is temporarily unavailable. Video playback and trajectory
          coordinates remain available.
        </div>
      )}
      <button
        className="reset-view"
        onClick={() => {
          setReset((v) => v + 1);
        }}
        aria-label="Reset 3D view"
      >
        <RotateCcw size={15} />
      </button>
      {viewLabel && <strong className="spatial-view-label">{viewLabel}</strong>}
      {!!paths?.length && !viewLabel && (
        <span
          className="spatial-arm-key"
          aria-label="Circle: left arm. Diamond: right arm."
        >
          <span>○ L</span>
          <span>◇ R</span>
        </span>
      )}
      <span className="spatial-gesture" title="Drag to orbit · Scroll to zoom">
        <Move3D size={16} />
      </span>
      {!cameraSpace && gridStep !== undefined && (
        <span className="spatial-scale">
          XY · {Number((gridStep * 100).toPrecision(3))} cm
        </span>
      )}
      {!!legend?.length && (
        <div
          className="spatial-legend"
          aria-label="Dashed: input or reference. Solid: generated prediction."
        >
          {legend.map((item) => (
            <span key={item.label}>
              <i
                className={item.dashed ? "is-dashed" : ""}
                style={{ background: item.color }}
              />
              {item.label}
            </span>
          ))}
        </div>
      )}
      {timeKey && (
        <span
          className="spatial-time-key"
          aria-label="Trajectory time: blue early, red late"
        >
          <span>Early</span>
          <i style={{ background: TIME_GRADIENT }} />
          <span>Late</span>
        </span>
      )}
      {footer && <div className="spatial-footer">{footer}</div>}
      {hover && (
        <>
          <span
            className="spatial-hover-point"
            style={{ left: hover.px, top: hover.py }}
          />
          <div
            className="spatial-value-tip"
            role="tooltip"
            style={{ left: hover.x, top: hover.y }}
          >
            <div>
              <strong>{hover.label}</strong>
              <span>
                {hover.time === undefined
                  ? "m"
                  : `${hover.time.toFixed(2)} s · m`}
              </span>
            </div>
            <dl>
              {["X", "Y", "Z"].map((axis, i) => (
                <div key={axis}>
                  <dt>{axis}</dt>
                  <dd>{hover.xyz[i].toFixed(3)}</dd>
                </div>
              ))}
            </dl>
          </div>
        </>
      )}
      {legend?.length === 0 && (
        <div className="viewer-message">Select a trajectory in Compare.</div>
      )}
    </div>
  );
}

export function PointCloudViewer({
  stream,
  sample,
}: {
  stream: GeometryStream;
  sample: WindowSample;
}) {
  const [cloud, setCloud] = useState<Float32Array>();
  const [pointSize, setPointSize] = useState(4.5);
  const [error, setError] = useState(false);
  const cache = useRef(new Map<string, Float32Array>());
  const selection = getCloudSample(stream, sample);
  const frame = selection.available ? selection.frame : undefined;
  useEffect(() => {
    if (!frame) {
      setCloud(undefined);
      setError(false);
      return;
    }
    const cached = cache.current.get(frame.url);
    if (cached) {
      setCloud(cached);
      setError(false);
      return;
    }
    const controller = new AbortController();
    setError(false);
    setCloud(undefined);
    fetch(asset(frame.url), { signal: controller.signal })
      .then(async (r) => {
        if (!r.ok && frame.url.endsWith(".bin"))
          r = await fetch(asset(frame.url + ".gz"), {
            signal: controller.signal,
          });
        if (!r.ok) throw Error("Cloud unavailable");
        const buffer = await r.arrayBuffer(),
          signature = new Uint8Array(buffer, 0, Math.min(2, buffer.byteLength));
        return signature[0] === 0x1f && signature[1] === 0x8b
          ? new Response(
              new Blob([buffer])
                .stream()
                .pipeThrough(new DecompressionStream("gzip")),
            ).arrayBuffer()
          : buffer;
      })
      .then((b) => {
        if (controller.signal.aborted) return;
        const data = new Float32Array(b);
        cache.current.set(frame.url, data);
        if (cache.current.size > 24)
          cache.current.delete(cache.current.keys().next().value!);
        setCloud(data);
      })
      .catch((e) => {
        if (e.name !== "AbortError") setError(true);
      });
    return () => controller.abort();
  }, [frame, stream.compression]);
  if (!selection.available)
    return (
      <div className="sample-unavailable geometry-unavailable">
        <strong>
          No{" "}
          {stream.role === "ground_truth" ? "reference" : "predicted geometry"}{" "}
          at this time
        </strong>
        <span>{selection.reason}</span>
      </div>
    );
  return (
    <div className="pointcloud-view">
      <SceneCanvas
        cloud={cloud}
        pointSize={pointSize}
        index={sample.index}
        cameraSpace
        identity={stream.id}
        footer={
          <>
            <span>
              <strong>
                {(cloud ? cloud.length / 6 : frame?.count)?.toLocaleString()}
              </strong>{" "}
              points
            </span>
            <label className="point-size-control">
              <span>Point size</span>
              <input
                name="point-size"
                aria-label="Point display size"
                type="range"
                min="2"
                max="7"
                step=".5"
                value={pointSize}
                onChange={(e) => setPointSize(Number(e.target.value))}
              />
            </label>
          </>
        }
      />
      {error && (
        <p role="status">
          This frame could not be loaded. Select another frame to retry.
        </p>
      )}
    </div>
  );
}

const isReference = (t: Trajectory) =>
  t.role === "ground_truth" ||
  t.role === "requested" ||
  t.role === "executed" ||
  t.role === "achieved";
const shortLabel = (t: Trajectory) =>
  t.label
    .replace("Ground-truth targets", "Ground truth")
    .replace("Executed commands", "Executed")
    .replace("UniWAVE · CNN", "UniWAVE")
    .replace("Fastwam", "FastWAM")
    .replace("Openwam", "OpenWAM");
export function TrajectoryViewer({
  trajectories,
  sample,
  identity,
  inputOnly = false,
}: {
  trajectories: Trajectory[];
  sample: WindowSample;
  identity: string;
  inputOnly?: boolean;
}) {
  const [selected, setSelected] = useState<string[]>([]);
  useEffect(
    () =>
      setSelected(
        trajectories
          .filter(
            (t) =>
              t.label.includes("CNN") ||
              t.role === "ground_truth" ||
              t.role === "executed" ||
              (t.role === "requested" &&
                !trajectories.some((s) => s.role === "ground_truth")),
          )
          .map((t) => t.id),
      ),
    [identity, trajectories],
  );
  const timeExtent = useMemo(
    () => trajectoryTimeExtent(trajectories),
    [trajectories],
  );
  const hasPrediction = trajectories.some(
    (t) => selected.includes(t.id) && !isReference(t),
  );
  const legendColor = (t: Trajectory) =>
    isReference(t) && hasPrediction ? "#35475e" : TIME_GRADIENT;
  const legend = trajectories
    .filter((t) => selected.includes(t.id))
    .map((t) => ({
      label: inputOnly && t.role === "ground_truth" ? "Input" : shortLabel(t),
      color: legendColor(t),
      dashed: isReference(t),
    }));
  const paths = useMemo(() => {
    const result: Path[] = [];
    const labelledArms = new Set<number>();
    trajectories.forEach((t) => {
      if (!selected.includes(t.id)) return;
      ([0, 1] as const).forEach((a) => {
        getTrajectorySegments(t, a).forEach((segment) => {
          const times = trajectoryTimes(t);
          const label = !labelledArms.has(a)
            ? a === 0
              ? "L"
              : "R"
            : undefined;
          labelledArms.add(a);
          result.push({
            xyz: segment.xyz,
            source:
              inputOnly && t.role === "ground_truth" ? "Input" : shortLabel(t),
            times: segment.indices.map((index) => times[index]),
            color: timeColor(times[segment.indices[0]], timeExtent),
            colors: segment.indices.map((index) =>
              timeColor(times[index], timeExtent),
            ),
            label,
            arm: a,
            dashed: isReference(t),
            neutral: isReference(t) && hasPrediction,
          });
        });
      });
    });
    return result;
  }, [trajectories, selected, inputOnly, hasPrediction, timeExtent]);
  const markers = useMemo(() => {
    const result: PathMarker[] = [];
    trajectories.forEach((t) => {
      if (!selected.includes(t.id)) return;
      const at = getTrajectorySample(t, sample);
      ([0, 1] as const).forEach((arm) => {
        if (!at.arms[arm]) return;
        result.push({
          xyz: at.arms[arm]!,
          color: timeColor(at.time ?? NaN, timeExtent),
          neutral: isReference(t) && hasPrediction,
          arm,
        });
      });
    });
    return result;
  }, [trajectories, selected, sample, timeExtent, hasPrediction]);
  return (
    <div className="trajectory-view">
      <div className="trajectory-toolbar">
        <strong>
          <StreamMark given={inputOnly} />
          {inputOnly ? "Input actions" : "Robot motion"}
        </strong>
        {trajectories.length > 1 && (
          <details className="trajectory-options">
            <summary>Compare</summary>
            <div className="trajectory-popover trajectory-legend">
              {trajectories.map((t) => (
                <label key={t.id}>
                  <input
                    name={`trajectory-${t.id}`}
                    type="checkbox"
                    checked={selected.includes(t.id)}
                    onChange={() =>
                      setSelected((s) =>
                        s.includes(t.id)
                          ? s.filter((id) => id !== t.id)
                          : [
                              ...s.filter(
                                (id) =>
                                  isReference(t) ||
                                  isReference(
                                    trajectories.find(
                                      (item) => item.id === id,
                                    )!,
                                  ),
                              ),
                              t.id,
                            ],
                      )
                    }
                  />
                  <i
                    className={isReference(t) ? "is-dashed" : ""}
                    style={{ background: legendColor(t) }}
                  />
                  {t.label
                    .replace("Fastwam", "FastWAM")
                    .replace("Openwam", "OpenWAM")}
                </label>
              ))}
            </div>
          </details>
        )}
      </div>
      <SceneCanvas
        paths={paths}
        markers={markers}
        index={sample.index}
        identity={`${identity}-${selected.join("-")}-both`}
        legend={legend}
        timeKey
      />
    </div>
  );
}
