import { useId } from "react";

export function WaveMark({ className = "" }: { className?: string }) {
  const id = useId().replace(/:/g, "");
  return (
    <svg
      className={`wave-mark ${className}`}
      width="40"
      height="40"
      viewBox="0 0 64 64"
      fill="none"
      aria-hidden="true"
    >
      <defs>
        <linearGradient
          id={`wave-${id}`}
          x1="8"
          y1="56"
          x2="56"
          y2="8"
          gradientUnits="userSpaceOnUse"
        >
          <stop stopColor="#1688e8" />
          <stop offset=".28" stopColor="#30afe6" />
          <stop offset=".55" stopColor="#3bc8b2" />
          <stop offset=".78" stopColor="#bad574" />
          <stop offset="1" stopColor="#ffa15b" />
        </linearGradient>
      </defs>
      <rect
        x="2"
        y="2"
        width="60"
        height="60"
        rx="18"
        fill={`url(#wave-${id})`}
      />
      <path
        d="M12 17L18.1 43.3C19.1 47.8 23.6 48.5 25.1 43.3L29.4 27.8C30.1 24.7 33.9 24.7 34.6 27.8L38.9 43.3C40.4 48.5 44.9 47.8 45.9 43.3L52 17"
        stroke="#fffef9"
        strokeWidth="6.2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}
