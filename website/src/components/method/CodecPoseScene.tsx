import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import {
  MARKER_COLORS,
  poseMarkers,
  rotationColumns,
} from "../../lib/action-codec";
import type { Pose, Vec3 } from "../../lib/action-codec";
import { AxisCompass, orientCompass } from "../shared/AxisCompass";

export default function CodecPoseScene({
  pose,
  marker,
  resetVersion,
  onMarkerChange,
  onGripperChange,
}: {
  pose: Pose;
  marker: number;
  resetVersion: number;
  onMarkerChange: (marker: number, target: Vec3) => void;
  onGripperChange: (value: number) => void;
}) {
  const host = useRef<HTMLDivElement>(null);
  const compass = useRef<SVGSVGElement>(null);
  const current = useRef({ pose, marker, onMarkerChange, onGripperChange });
  current.current = { pose, marker, onMarkerChange, onGripperChange };
  const api = useRef<{ update: () => void; reset: () => void } | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    const element = host.current;
    if (!element) return;
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: true,
        preserveDrawingBuffer: true,
      });
    } catch {
      setFailed(true);
      return;
    }
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.setClearColor(0xf5f7f7, 1);
    element.appendChild(renderer.domElement);
    const canvas = renderer.domElement;
    canvas.setAttribute(
      "aria-label",
      "Interactive pose. Drag the red point to translate or colored endpoints to rotate. Drag the gripper to change its opening. Drag elsewhere to orbit.",
    );
    const scene = new THREE.Scene();
    const camera = new THREE.OrthographicCamera(-1, 1, 0.9, -0.9, 0.01, 20);
    camera.up.set(0, 0, 1);
    const controls = new OrbitControls(camera, canvas);
    controls.enableDamping = false;
    controls.enablePan = false;
    controls.minZoom = 0.7;
    controls.maxZoom = 2.7;
    controls.minPolarAngle = 0.1;
    controls.maxPolarAngle = Math.PI * 0.8;
    scene.add(new THREE.HemisphereLight(0xffffff, 0xa6a095, 2.2));
    const light = new THREE.DirectionalLight(0xffffff, 2.5);
    light.position.set(2, -3, 4);
    scene.add(light);
    const draw = () => {
      if (!renderer.getContext().isContextLost())
        renderer.render(scene, camera);
      orientCompass(compass.current, camera);
    };
    const lost = (event: Event) => {
      event.preventDefault();
      setFailed(true);
    };
    const restored = () => {
      setFailed(false);
      draw();
    };
    canvas.addEventListener("webglcontextlost", lost);
    canvas.addEventListener("webglcontextrestored", restored);
    const reset = () => {
      camera.position.set(1.7, -2.3, 1.7);
      camera.zoom = 1.18;
      controls.target.set(0, 0, -0.02);
      camera.updateProjectionMatrix();
      controls.update();
      draw();
    };
    const point = (axis: number, a: number, b: number) =>
      axis === 0
        ? new THREE.Vector3(a, b, -0.5)
        : axis === 1
          ? new THREE.Vector3(-0.5, a, b)
          : new THREE.Vector3(a, 0.5, b);
    [0, 1, 2].forEach((plane) => {
      const corners = [
        point(plane, -0.5, -0.5),
        point(plane, 0.5, -0.5),
        point(plane, 0.5, 0.5),
        point(plane, -0.5, 0.5),
      ];
      const geometry = new THREE.BufferGeometry().setFromPoints([
        corners[0],
        corners[1],
        corners[2],
        corners[0],
        corners[2],
        corners[3],
      ]);
      geometry.computeVertexNormals();
      scene.add(
        new THREE.Mesh(
          geometry,
          new THREE.MeshBasicMaterial({
            color: [0xdcebe6, 0xdce8f6, 0xf2e5d4][plane],
            side: THREE.DoubleSide,
            transparent: true,
            opacity: 0.8,
            depthWrite: false,
          }),
        ),
      );
      const lines: THREE.Vector3[] = [];
      for (let n = 0; n <= 5; n++) {
        const v = -0.5 + n / 5;
        lines.push(
          point(plane, v, -0.5),
          point(plane, v, 0.5),
          point(plane, -0.5, v),
          point(plane, 0.5, v),
        );
      }
      scene.add(
        new THREE.LineSegments(
          new THREE.BufferGeometry().setFromPoints(lines),
          new THREE.LineBasicMaterial({
            color: 0x7b97aa,
            transparent: true,
            opacity: 0.78,
          }),
        ),
      );
    });
    const label = (name: string, position: Vec3) => {
      const bitmap = document.createElement("canvas");
      bitmap.width = 128;
      bitmap.height = 64;
      const ctx = bitmap.getContext("2d")!;
      ctx.font = '700 32px "Comic Neue", sans-serif';
      ctx.fillStyle = "#38566d";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(name, 64, 32);
      const sprite = new THREE.Sprite(
        new THREE.SpriteMaterial({
          map: new THREE.CanvasTexture(bitmap),
          depthTest: false,
          transparent: true,
        }),
      );
      sprite.position.fromArray(position);
      sprite.scale.set(0.23, 0.115, 1);
      scene.add(sprite);
    };
    label("XY", [0.35, -0.46, -0.48]);
    label("YZ", [-0.49, 0.25, 0.47]);
    label("ZX", [0.3, 0.49, 0.47]);
    const markers = MARKER_COLORS.map((color) => {
      const mesh = new THREE.Mesh(
        new THREE.SphereGeometry(0.025, 24, 16),
        new THREE.MeshBasicMaterial({ color }),
      );
      scene.add(mesh);
      return mesh;
    });
    const hitTargets = [0, 1, 2].map(
      () =>
        new THREE.Mesh(
          new THREE.SphereGeometry(0.065, 12, 8),
          new THREE.MeshBasicMaterial({ visible: false }),
        ),
    );
    scene.add(...hitTargets);
    const axisLines = [1, 2].map((i) => {
      const line = new THREE.Line(
        new THREE.BufferGeometry(),
        new THREE.LineBasicMaterial({ color: MARKER_COLORS[i] }),
      );
      scene.add(line);
      return line;
    });
    const drops = Array.from({ length: 9 }, (_, i) => {
      const color = MARKER_COLORS[Math.floor(i / 3)];
      const line = new THREE.Line(
        new THREE.BufferGeometry(),
        new THREE.LineDashedMaterial({
          color,
          dashSize: 0.015,
          gapSize: 0.012,
          transparent: true,
          opacity: 0.85,
        }),
      );
      scene.add(line);
      const foot = new THREE.Mesh(
        new THREE.SphereGeometry(0.016, 16, 12),
        new THREE.MeshBasicMaterial({ color }),
      );
      scene.add(foot);
      return { line, foot };
    });
    const gripper = new THREE.Group();
    gripper.scale.setScalar(1.25);
    const shell = new THREE.MeshStandardMaterial({
      color: 0xe7eef4,
      roughness: 0.32,
      metalness: 0.35,
    });
    const metal = new THREE.MeshStandardMaterial({
      color: 0x497fb0,
      roughness: 0.3,
      metalness: 0.5,
    });
    const rubber = new THREE.MeshStandardMaterial({
      color: 0x283d4b,
      roughness: 0.9,
    });
    const palm = new THREE.Mesh(
      new THREE.BoxGeometry(0.19, 0.08, 0.065),
      shell,
    );
    palm.position.z = -0.06;
    gripper.add(palm);
    const rail = new THREE.Mesh(
      new THREE.BoxGeometry(0.2, 0.085, 0.018),
      metal,
    );
    rail.position.z = -0.091;
    gripper.add(rail);
    const collar = new THREE.Mesh(
      new THREE.CylinderGeometry(0.035, 0.042, 0.035, 24),
      metal,
    );
    collar.rotation.x = Math.PI / 2;
    collar.position.z = -0.015;
    gripper.add(collar);
    const fingers = [-1, 1].map((sign) => {
      const finger = new THREE.Group();
      const stem = new THREE.Mesh(
        new THREE.BoxGeometry(0.025, 0.052, 0.125),
        metal,
      );
      const pad = new THREE.Mesh(
        new THREE.BoxGeometry(0.016, 0.056, 0.047),
        rubber,
      );
      pad.position.set(-sign * 0.014, 0, -0.044);
      const joint = new THREE.Mesh(
        new THREE.CylinderGeometry(0.014, 0.014, 0.058, 16),
        shell,
      );
      joint.position.z = 0.041;
      finger.add(stem, pad, joint);
      finger.position.set(sign * 0.055, 0, -0.15);
      gripper.add(finger);
      return finger;
    });
    scene.add(gripper);
    const update = () => {
      const { pose, marker } = current.current;
      const positions = poseMarkers(pose);
      markers.forEach((mesh, i) => {
        mesh.position.fromArray(positions[i]);
        mesh.scale.setScalar(i === marker ? 1.25 : 1);
      });
      hitTargets.forEach((target, i) =>
        target.position.fromArray(positions[i]),
      );
      axisLines.forEach((line, i) => {
        line.geometry.dispose();
        line.geometry = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(...positions[0]),
          new THREE.Vector3(...positions[i + 1]),
        ]);
      });
      drops.forEach(({ line, foot }, i) => {
        const channel = Math.floor(i / 3),
          plane = i % 3;
        const p = positions[channel];
        const feet: Vec3[] = [
          [p[0], p[1], -0.5],
          [-0.5, p[1], p[2]],
          [p[0], 0.5, p[2]],
        ];
        line.geometry.dispose();
        line.geometry = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(...p),
          new THREE.Vector3(...feet[plane]),
        ]);
        line.computeLineDistances();
        (line.material as THREE.LineDashedMaterial).opacity =
          channel === Math.max(0, marker) ? 0.9 : 0.25;
        foot.position.fromArray(feet[plane]);
      });
      const columns = rotationColumns(pose.rotation);
      const basis = new THREE.Matrix4().makeBasis(
        ...(columns.map((v) => new THREE.Vector3(...v)) as [
          THREE.Vector3,
          THREE.Vector3,
          THREE.Vector3,
        ]),
      );
      gripper.position.fromArray(pose.position);
      gripper.quaternion.setFromRotationMatrix(basis);
      fingers.forEach((finger, i) => {
        finger.position.x = (i === 0 ? -1 : 1) * (0.024 + pose.gripper * 0.05);
      });
      draw();
    };
    const ray = new THREE.Raycaster(),
      pointer = new THREE.Vector2(),
      dragPlane = new THREE.Plane(),
      offset = new THREE.Vector3();
    let dragging = false;
    let draggedMarker = 0;
    let gripperStart = 0;
    let pointerStart = 0;
    const cast = (event: PointerEvent) => {
      const rect = canvas.getBoundingClientRect();
      pointer.set(
        ((event.clientX - rect.left) / rect.width) * 2 - 1,
        (-(event.clientY - rect.top) / rect.height) * 2 + 1,
      );
      ray.setFromCamera(pointer, camera);
    };
    const down = (event: PointerEvent) => {
      if (event.button !== 0) return;
      cast(event);
      const hits = ray.intersectObjects(hitTargets);
      const gripperHit =
        !hits.length && ray.intersectObject(gripper, true).length > 0;
      if (!hits.length && !gripperHit) return;
      draggedMarker = gripperHit
        ? -1
        : hitTargets.findIndex((target) => target === hits[0].object);
      event.stopImmediatePropagation();
      event.preventDefault();
      dragging = true;
      controls.enabled = false;
      canvas.setPointerCapture(event.pointerId);
      gripperStart = current.current.pose.gripper;
      pointerStart = event.clientX;
      const target =
        draggedMarker < 0
          ? gripper.position
          : hitTargets[draggedMarker].position;
      dragPlane.setFromNormalAndCoplanarPoint(
        camera.getWorldDirection(new THREE.Vector3()),
        target,
      );
      const hit = ray.ray.intersectPlane(dragPlane, new THREE.Vector3());
      if (hit) offset.copy(target).sub(hit);
      canvas.style.cursor = "grabbing";
    };
    const move = (event: PointerEvent) => {
      cast(event);
      if (!dragging) {
        canvas.style.cursor =
          ray.intersectObjects(hitTargets).length ||
          ray.intersectObject(gripper, true).length
            ? "grab"
            : "default";
        return;
      }
      event.stopImmediatePropagation();
      event.preventDefault();
      if (draggedMarker < 0) {
        current.current.onGripperChange(
          Math.max(
            0,
            Math.min(1, gripperStart + (event.clientX - pointerStart) / 140),
          ),
        );
        return;
      }
      const hit = ray.ray.intersectPlane(dragPlane, new THREE.Vector3());
      if (hit)
        current.current.onMarkerChange(
          draggedMarker,
          hit.add(offset).toArray() as Vec3,
        );
    };
    const up = (event: PointerEvent) => {
      if (!dragging) return;
      event.stopImmediatePropagation();
      dragging = false;
      controls.enabled = true;
      if (canvas.hasPointerCapture(event.pointerId))
        canvas.releasePointerCapture(event.pointerId);
      canvas.style.cursor = "grab";
    };
    canvas.addEventListener("pointerdown", down, true);
    canvas.addEventListener("pointermove", move, true);
    canvas.addEventListener("pointerup", up, true);
    canvas.addEventListener("pointercancel", up, true);
    controls.addEventListener("change", draw);
    const resize = new ResizeObserver(() => {
      const width = element.clientWidth,
        height = Math.max(1, element.clientHeight);
      renderer.setSize(width, height);
      camera.left = (-0.9 * width) / height;
      camera.right = (0.9 * width) / height;
      camera.updateProjectionMatrix();
      draw();
    });
    resize.observe(element);
    // These scenes render on demand. Keep their last frame and redraw on return
    // so a suspended tab, an export, or a viewport resize cannot leave a blank canvas.
    const visible = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) draw();
    });
    visible.observe(element);
    const resume = () => {
      if (!document.hidden) draw();
    };
    document.addEventListener("visibilitychange", resume);
    reset();
    update();
    api.current = { update, reset };
    return () => {
      api.current = null;
      resize.disconnect();
      visible.disconnect();
      document.removeEventListener("visibilitychange", resume);
      controls.dispose();
      canvas.removeEventListener("pointerdown", down, true);
      canvas.removeEventListener("pointermove", move, true);
      canvas.removeEventListener("pointerup", up, true);
      canvas.removeEventListener("pointercancel", up, true);
      scene.traverse((node) => {
        if (
          node instanceof THREE.Mesh ||
          node instanceof THREE.Line ||
          node instanceof THREE.Sprite
        ) {
          if ("geometry" in node) node.geometry.dispose();
          const materials = Array.isArray(node.material)
            ? node.material
            : [node.material];
          materials.forEach((m) => {
            if ("map" in m) (m.map as THREE.Texture | null)?.dispose();
            m.dispose();
          });
        }
      });
      canvas.removeEventListener("webglcontextlost", lost);
      canvas.removeEventListener("webglcontextrestored", restored);
      renderer.dispose();
      renderer.forceContextLoss();
      canvas.remove();
    };
  }, []);
  useEffect(() => api.current?.update(), [pose, marker]);
  useEffect(() => api.current?.reset(), [resetVersion]);
  return (
    <div className="codec-pose-scene">
      <div ref={host} />
      <AxisCompass
        compassRef={compass}
        label="Pose coordinate directions: X, Y and Z"
      />
      {failed && (
        <div className="codec-scene-fallback" role="status">
          <svg viewBox="0 0 300 240" aria-label="Gripper pose, schematic view">
            <path
              d="M40 170 150 225 260 170 150 115Z M40 170V60L150 5 260 60V170 M150 5V115"
              fill="#e2ebf3"
              stroke="#9eb2c3"
            />
            <g
              transform={`translate(${150 + pose.position[0] * 170 - pose.position[1] * 75} ${100 - pose.position[2] * 170}) rotate(${pose.rotation[2] * 0.4})`}
            >
              <rect
                x="-29"
                y="-4"
                width="58"
                height="19"
                rx="5"
                fill="#467fb3"
              />
              <path
                d={`M${-11 - pose.gripper * 16} 15v32h9M${11 + pose.gripper * 16} 15v32h-9`}
                stroke="#294b66"
                strokeWidth="7"
                fill="none"
              />
              <circle r="6" fill="#db5b6b" />
              <path
                d="M0 0 27 -18M0 0-18-25"
                stroke="#399b77"
                strokeWidth="3"
              />
            </g>
          </svg>
          <small>Use the controls below to adjust the pose.</small>
        </div>
      )}
      {!failed && <span>Drag points to pose · Drag elsewhere to orbit</span>}
    </div>
  );
}
