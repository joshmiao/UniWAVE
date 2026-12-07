import { useLayoutEffect, useRef, useState, type CSSProperties } from "react";
import type { Mode } from "../../data/cases";

const options: { value: Mode; label: string }[] = [
  { value: "policy", label: "Policy" },
  { value: "acwm", label: "World modeling" },
  { value: "idm", label: "Inverse dynamics" },
];

/** Measure only on selection or resize; CSS moves a single shared highlight. */
export function ModeTabs({
  value,
  onChange,
  className,
  label,
}: {
  value: Mode;
  onChange: (mode: Mode) => void;
  className: string;
  label: string;
}) {
  const root = useRef<HTMLDivElement>(null);
  const [indicator, setIndicator] = useState({ x: 0, width: 0 });
  useLayoutEffect(() => {
    const element = root.current;
    if (!element) return;
    const update = () => {
      const button = element.querySelector<HTMLButtonElement>(
        '[aria-pressed="true"]',
      );
      if (!button) return;
      const x = button.offsetLeft,
        width = button.offsetWidth;
      setIndicator((old) =>
        old.x === x && old.width === width ? old : { x, width },
      );
    };
    update();
    const observer = new ResizeObserver(update);
    observer.observe(element);
    element
      .querySelectorAll("button")
      .forEach((button) => observer.observe(button));
    return () => observer.disconnect();
  }, [value]);
  return (
    <div
      ref={root}
      className={`${className} sliding-mode-tabs`}
      role="group"
      aria-label={label}
      style={
        {
          "--mode-x": `${indicator.x}px`,
          "--mode-width": `${indicator.width}px`,
        } as CSSProperties
      }
    >
      <span className="mode-tab-indicator" aria-hidden="true" />
      {options.map((option) => (
        <button
          key={option.value}
          aria-pressed={value === option.value}
          onClick={() => {
            if (value !== option.value) onChange(option.value);
          }}
        >
          {option.label}
        </button>
      ))}
    </div>
  );
}
