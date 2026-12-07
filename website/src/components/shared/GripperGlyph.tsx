import React, { useId } from "react";

/** Matches the parallel-jaw gripper in the website's pick-and-place animation. */
export const GripperGlyph: React.FC<{ closure?: number }> = ({
  closure = 0,
}) => {
  const id = useId();
  return (
    <g strokeLinecap="round" strokeLinejoin="round">
      <defs>
        <linearGradient id={id} x1="0" y1="0" x2="0" y2="1">
          <stop stopColor="#71b6e8" />
          <stop offset="1" stopColor="#3d83bc" />
        </linearGradient>
      </defs>
      {[1, -1].map((side) => (
        <g
          key={side}
          transform={`scale(${side} 1) translate(${closure * 6} 0)`}
        >
          <path
            d="M-19 4H-14V17L-16 22V38Q-16 40-18 40H-19Q-21 40-21 38V22L-19 17Z"
            fill="#d9e8f0"
            stroke="#41617c"
            strokeWidth="1.35"
          />
          <path
            d="M-17 7V17L-19 23V35"
            fill="none"
            stroke="#f8fcff"
            strokeWidth="1.15"
          />
          <rect x="-17" y="27" width="3" height="11" rx=".8" fill="#3d7095" />
          <circle cx="-16.5" cy="10" r="1.25" fill="#6b8da5" />
        </g>
      ))}
      <rect x="-4" y="-23" width="8" height="13" rx="2.5" fill="#456783" />
      <rect
        x="-9"
        y="-16"
        width="18"
        height="8"
        rx="2.5"
        fill="#e5f0f7"
        stroke="#54758f"
        strokeWidth="1.3"
      />
      <rect
        x="-20"
        y="-9"
        width="40"
        height="16"
        rx="4.5"
        fill={`url(#${id})`}
        stroke="#345c7d"
        strokeWidth="1.3"
      />
      <rect x="-7" y="-5" width="14" height="4" rx="1.6" fill="#d9f0ff" />
      {[-14, 14].map((x) => (
        <circle key={x} cx={x} cy="-1" r="1.45" fill="#2d618a" />
      ))}
    </g>
  );
};
