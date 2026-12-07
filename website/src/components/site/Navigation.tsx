import { Fragment, useEffect, useRef, useState } from "react";
import { FileText, Menu, X, ChevronUp, Palette } from "lucide-react";
import { chapters, chapterGroups } from "../../data/navigation";
import { asset } from "../../lib/assets";
import { WaveMark } from "../shared/WaveMark";
import { LiquidGlassFilter } from "../shared/LiquidGlass";

export default function Navigation() {
  const [colorful, setColorful] = useState(false);
  useEffect(() => {
    document.documentElement.dataset.background = colorful
      ? "colorful"
      : "default";
  }, [colorful]);
  const glassRef = useRef<HTMLElement>(null);
  const railRef = useRef<HTMLElement>(null);
  const linksRef = useRef<HTMLElement>(null);
  const progressRef = useRef<HTMLDivElement>(null);
  const [indicator, setIndicator] = useState({
    x: 0,
    width: 0,
    visible: false,
  });
  const [active, setActive] = useState("overview");
  const [open, setOpen] = useState(false);
  const activeGroup = ["world-modeling", "inverse-dynamics"].includes(active)
    ? "results"
    : active === "real-world"
      ? "explore"
      : active === "decoding"
        ? "method"
        : active === "paradigm"
          ? "overview"
          : active;
  useEffect(() => {
    let scheduled = false;
    let lastY = window.scrollY;
    let travel = 0;
    let downwardSince = 0;
    let lastScrollAt = performance.now();
    let scrollSpeed = 0;
    let pointerOverMenu = false;
    let menuBounds = { left: 0, right: 0, bottom: 0 };
    let hideTimer: ReturnType<typeof setTimeout> | undefined;
    const measureMenu = () => {
      const bar = glassRef.current;
      if (!bar) return;
      const left = (innerWidth - bar.offsetWidth) / 2;
      menuBounds = {
        left: left - 8,
        right: left + bar.offsetWidth + 8,
        bottom: bar.offsetTop + bar.offsetHeight + 8,
      };
    };
    const scheduleHide = (delay: number) => {
      if (hideTimer || pointerOverMenu) return;
      hideTimer = setTimeout(() => {
        hideTimer = undefined;
        const bar = glassRef.current;
        if (
          travel > 100 &&
          window.scrollY > 320 &&
          !pointerOverMenu &&
          bar &&
          !bar.matches(":has(:focus-visible)") &&
          !bar.querySelector('[aria-expanded="true"]')
        )
          bar.dataset.collapsed = "true";
      }, delay);
    };
    const revealFromPointer = (event: PointerEvent) => {
      if (event.pointerType === "touch") return;
      const wasOverMenu = pointerOverMenu;
      pointerOverMenu =
        event.clientY <= menuBounds.bottom &&
        event.clientX >= menuBounds.left &&
        event.clientX <= menuBounds.right;
      const bar = glassRef.current;
      if (pointerOverMenu) {
        clearTimeout(hideTimer);
        hideTimer = undefined;
        if (bar?.dataset.collapsed === "true") bar.dataset.collapsed = "false";
      } else if (wasOverMenu && window.scrollY > 320 && travel > 100) {
        scheduleHide(700);
      }
    };
    const update = () => {
      scheduled = false;
      const y = window.scrollY;
      const delta = y - lastY;
      if (delta !== 0) {
        const now = performance.now();
        scrollSpeed =
          scrollSpeed * 0.7 +
          (Math.abs(delta) / Math.max(16, now - lastScrollAt)) * 0.3;
        lastScrollAt = now;
        if (delta > 0 && travel <= 0) downwardSince = now;
        if (delta < 0) {
          clearTimeout(hideTimer);
          hideTimer = undefined;
        }
        travel =
          Math.sign(delta) === Math.sign(travel) ? travel + delta : delta;
      }
      lastY = y;
      if (glassRef.current) {
        if (y < 240 || travel < -120) {
          clearTimeout(hideTimer);
          hideTimer = undefined;
          glassRef.current.dataset.collapsed = "false";
        } else if (
          travel > 100 &&
          y > 320 &&
          !hideTimer &&
          glassRef.current.dataset.collapsed !== "true"
        ) {
          // Hide promptly downward; require a more deliberate upward return.
          const hold = scrollSpeed < 0.4 ? 850 : 500;
          scheduleHide(Math.max(0, hold - (performance.now() - downwardSince)));
        }
      }
      const rail = railRef.current;
      if (rail) {
        const restingTop = Math.max(
          100,
          (innerHeight - rail.offsetHeight) / 2 + 10,
        );
        const footerTop =
          document.querySelector(".footer")?.getBoundingClientRect().top ??
          Infinity;
        rail.style.top = `${Math.min(restingTop, footerTop - rail.offsetHeight - 28)}px`;
      }
      const bar = glassRef.current;
      if (bar) {
        const box = bar.getBoundingClientRect();
        const mid = box.top + box.height / 2;
        const intervals = [
          ...document.querySelectorAll('[data-nav-tone="dark"]'),
        ]
          .map((node) => node.getBoundingClientRect())
          .filter((rect) => rect.top <= mid && rect.bottom > mid)
          .map((rect) => [
            Math.max(rect.left, box.left),
            Math.min(rect.right, box.right),
          ])
          .filter(([left, right]) => right > left)
          .sort((a, b) => a[0] - b[0]);
        let covered = 0,
          end = -Infinity;
        for (const [left, right] of intervals) {
          if (right > end) {
            covered += right - Math.max(left, end);
            end = right;
          }
        }
        const fraction = covered / box.width,
          dark = fraction >= 0.65;
        bar.dataset.tone = dark ? "dark" : "light";
        bar.style.setProperty(
          "--glass-mix",
          Math.min(0.7, (dark ? 1 - fraction : fraction) * 1.8).toFixed(2),
        );
      }
      const position = y + innerHeight * 0.3;
      let latest = "overview";
      chapters.forEach(([id]) => {
        const el = document.getElementById(id);
        if (el && el.getBoundingClientRect().top + y <= position) latest = id;
      });
      const maxScroll = document.documentElement.scrollHeight - innerHeight;
      if (maxScroll > 0 && y >= maxScroll - 2) latest = "citation";
      setActive(latest);
      if (progressRef.current)
        progressRef.current.style.transform = `scaleX(${Math.max(0, Math.min(1, y / Math.max(1, maxScroll)))})`;
    };
    const scroll = () => {
      if (!scheduled) {
        scheduled = true;
        requestAnimationFrame(update);
      }
    };
    update();
    measureMenu();
    const menuLayout = new ResizeObserver(measureMenu);
    if (glassRef.current) menuLayout.observe(glassRef.current);
    window.addEventListener("pointermove", revealFromPointer, {
      passive: true,
    });
    window.addEventListener("resize", measureMenu);
    window.addEventListener("scroll", scroll, { passive: true });
    window.addEventListener("resize", scroll);
    window.addEventListener("hashchange", scroll);
    const layout = new ResizeObserver(scroll);
    const main = document.getElementById("main");
    if (main) layout.observe(main);
    return () => {
      clearTimeout(hideTimer);
      menuLayout.disconnect();
      window.removeEventListener("pointermove", revealFromPointer);
      window.removeEventListener("resize", measureMenu);
      window.removeEventListener("scroll", scroll);
      window.removeEventListener("resize", scroll);
      window.removeEventListener("hashchange", scroll);
      layout.disconnect();
    };
  }, []);
  useEffect(() => {
    const update = () => {
      const nav = linksRef.current;
      const link = nav?.querySelector<HTMLElement>(`a[href="#${activeGroup}"]`);
      if (link)
        setIndicator({
          x: link.offsetLeft,
          width: link.offsetWidth,
          visible: true,
        });
      else setIndicator((value) => ({ ...value, visible: false }));
    };
    update();
    const observer = new ResizeObserver(update);
    if (linksRef.current) observer.observe(linksRef.current);
    return () => observer.disconnect();
  }, [activeGroup]);
  useEffect(() => {
    if (!open) return;
    const close = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, [open]);
  return (
    <>
      <div className="site-color-wash" aria-hidden="true" />
      <LiquidGlassFilter target={glassRef} />
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <header
        className={`topbar ${active === "overview" ? "topbar-at-cover" : ""}`}
        ref={glassRef}
      >
        <a className="brand" href="#overview" onClick={() => setOpen(false)}>
          <WaveMark />
          UniWAVE
        </a>
        <nav
          className="top-links"
          ref={linksRef}
          aria-label="Primary navigation"
        >
          <span
            className="nav-liquid-indicator"
            style={{
              transform: `translateX(${indicator.x}px)`,
              width: indicator.width,
              opacity: indicator.visible ? 1 : 0,
            }}
          />
          {[
            ["overview", "Overview"],
            ["method", "Method"],
            ["results", "Results"],
            ["explore", "Visualization"],
          ].map(([id, label]) => (
            <a
              key={id}
              href={`#${id}`}
              aria-current={activeGroup === id ? "location" : undefined}
            >
              {label}
            </a>
          ))}
        </nav>
        <a
          className="nav-paper"
          href={asset("/paper/UniWAVE.pdf")}
          target="_blank"
          rel="noreferrer"
        >
          <FileText size={15} />
          Read the paper
        </a>
        <button
          className="background-toggle"
          aria-label={
            colorful
              ? "Switch to default background"
              : "Switch to colorful background"
          }
          title={colorful ? "Default background" : "Colorful background"}
          aria-pressed={colorful}
          onClick={() => setColorful((value) => !value)}
        >
          <Palette size={20} aria-hidden="true" />
        </button>
        <button
          className="mobile-menu-button"
          aria-expanded={open}
          aria-controls="mobile-nav"
          aria-label={open ? "Close navigation" : "Open navigation"}
          onClick={() => setOpen((v) => !v)}
        >
          {open ? <X size={21} /> : <Menu size={21} />}
        </button>
      </header>
      {open && (
        <nav id="mobile-nav" className="mobile-nav" aria-label="Page chapters">
          {chapters.map(([id, label]) => (
            <a
              key={id}
              href={`#${id}`}
              onClick={() => setOpen(false)}
              aria-current={active === id ? "location" : undefined}
            >
              {label}
            </a>
          ))}
        </nav>
      )}
      <aside
        ref={railRef}
        className={`contents-rail ${active === "overview" ? "is-hidden" : ""}`}
        aria-label="Contents"
      >
        <span className="rail-label">Explore UniWAVE</span>
        <nav>
          {chapters.slice(1).map(([id, label]) => (
            <Fragment key={id}>
              {chapterGroups[id] && (
                <span className="rail-group">{chapterGroups[id]}</span>
              )}
              <a
                className={`${active === id ? "active" : ""} ${["decoding", "world-modeling", "inverse-dynamics", "real-world"].includes(id) ? "rail-child" : "rail-parent"}`}
                aria-current={active === id ? "location" : undefined}
                href={`#${id}`}
              >
                {label}
              </a>
            </Fragment>
          ))}
        </nav>
        <a className="rail-top" href="#overview">
          <ChevronUp size={13} />
          Back to top
        </a>
      </aside>
      <div
        className="reading-progress"
        ref={progressRef}
        style={{ transform: "scaleX(0)" }}
      />
    </>
  );
}
