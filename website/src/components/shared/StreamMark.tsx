/** One visual grammar for supplied/recorded data and generated outputs. */
export function StreamMark({
  given,
  label,
}: {
  given: boolean;
  label?: string;
}) {
  if (given) return null;
  const description = label ?? "Generated output";
  return (
    <svg
      className="stream-mark"
      data-given={given}
      width="27"
      height="22"
      viewBox="0 0 27 22"
      role="img"
      aria-label={description}
    >
      <title>{description}</title>
      <path
        d="M3 11h20M16 4l7 7-7 7"
        fill="none"
        stroke="currentColor"
        strokeWidth="3"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}
