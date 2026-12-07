import {
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type ReactNode,
  type KeyboardEvent,
} from "react";
import { createPortal } from "react-dom";
import "../../styles/row-popover.css";

type PopoverOptions = {
  compact?: boolean;
  subtitle?: string;
  layout?: "metrics" | "comparison";
};

/** One floating detail per row; it never takes space from the chart or table. */
export function useRowPopover() {
  const id = useId();
  const [hovered, setHovered] = useState<string | null>(null);
  const [pinned, setPinned] = useState<string | null>(null);
  const anchors = useRef(new Map<string, HTMLElement>());
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const active = hovered ?? pinned;
  const keepOpen = () => clearTimeout(timer.current);
  const leave = () => {
    keepOpen();
    timer.current = setTimeout(() => setHovered(null), 140);
  };
  const close = () => {
    keepOpen();
    setHovered(null);
    setPinned(null);
  };
  const toggle = (name: string) => {
    keepOpen();
    setHovered(null);
    setPinned((current) => (current === name ? null : name));
  };
  useEffect(() => () => clearTimeout(timer.current), []);
  return {
    active,
    close,
    rowProps: (name: string, enabled = true) => ({
      ref: (node: HTMLElement | null) => {
        if (node) anchors.current.set(name, node);
        else anchors.current.delete(name);
      },
      "aria-describedby": enabled && active === name ? id : undefined,
      "data-inspected": enabled && active === name ? "true" : undefined,
      onMouseEnter: () => {
        keepOpen();
        setHovered(enabled ? name : null);
      },
      onMouseLeave: leave,
      onFocus: () => {
        if (enabled) {
          keepOpen();
          setHovered(name);
        }
      },
      onBlur: leave,
      onClick: () => {
        if (enabled) toggle(name);
      },
      onKeyDown: (event: KeyboardEvent<HTMLElement>) => {
        if (event.key === "Escape") close();
        // Native buttons dispatch their own click on Enter / Space.
        if (
          enabled &&
          event.currentTarget.tagName !== "BUTTON" &&
          (event.key === "Enter" || event.key === " ")
        ) {
          event.preventDefault();
          toggle(name);
        }
      },
    }),
    popover: (
      title: string,
      children: ReactNode,
      { compact = false, subtitle, layout }: PopoverOptions = {},
    ) =>
      active && children ? (
        <RowPopover
          id={id}
          title={title}
          compact={compact}
          subtitle={subtitle}
          layout={layout}
          anchor={anchors.current.get(active)}
          pinned={pinned === active}
          onClose={close}
          onEnter={keepOpen}
          onLeave={leave}
        >
          {children}
        </RowPopover>
      ) : null,
  };
}

function RowPopover({
  id,
  title,
  compact,
  subtitle,
  layout,
  anchor,
  pinned,
  onClose,
  onEnter,
  onLeave,
  children,
}: {
  id: string;
  title: string;
  compact: boolean;
  subtitle?: string;
  layout?: PopoverOptions["layout"];
  anchor?: HTMLElement;
  pinned: boolean;
  onClose: () => void;
  onEnter: () => void;
  onLeave: () => void;
  children: ReactNode;
}) {
  const element = useRef<HTMLDivElement>(null);
  const [position, setPosition] = useState({ left: 12, top: 12, ready: false });
  useLayoutEffect(() => {
    const update = () => {
      if (!anchor || !element.current) return;
      const rect = anchor.getBoundingClientRect();
      const box = element.current.getBoundingClientRect();
      const spaceBelow = window.innerHeight - rect.bottom;
      const above = spaceBelow < box.height + 20 && rect.top > box.height + 20;
      setPosition({
        left: Math.max(
          12,
          Math.min(rect.left + 32, window.innerWidth - box.width - 12),
        ),
        top: Math.max(
          12,
          Math.min(
            above ? rect.top - box.height - 8 : rect.bottom + 8,
            window.innerHeight - box.height - 12,
          ),
        ),
        ready: true,
      });
    };
    update();
    window.addEventListener("resize", update);
    window.addEventListener("scroll", update, true);
    return () => {
      window.removeEventListener("resize", update);
      window.removeEventListener("scroll", update, true);
    };
  }, [anchor, title, children]);
  useEffect(() => {
    const outside = (event: PointerEvent) => {
      const node = event.target as Node;
      if (!element.current?.contains(node) && !anchor?.contains(node))
        onClose();
    };
    const escape = (event: globalThis.KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    document.addEventListener("pointerdown", outside);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("pointerdown", outside);
      document.removeEventListener("keydown", escape);
    };
  }, [anchor, onClose]);
  return createPortal(
    <div
      ref={element}
      id={id}
      className="row-popover"
      data-compact={compact}
      data-layout={layout}
      role={pinned ? "dialog" : "tooltip"}
      aria-label={pinned ? `${title}, additional results` : undefined}
      style={{
        left: position.left,
        top: position.top,
        visibility: position.ready ? "visible" : "hidden",
      }}
      onMouseEnter={onEnter}
      onMouseLeave={onLeave}
    >
      {!compact && (
        <header>
          <strong>{title}</strong>
          {subtitle && <span className="row-popover-subtitle">{subtitle}</span>}
        </header>
      )}
      {children}
    </div>,
    document.body,
  );
}
