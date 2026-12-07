import { memo } from "react";
import { codecMath } from "../../generated/codec-math";
import "katex/dist/katex.min.css";

export const CodecMath = memo(function CodecMath({
  name,
  className = "",
}: {
  name: keyof typeof codecMath;
  className?: string;
}) {
  return (
    <span
      className={`codec-math ${className}`}
      dangerouslySetInnerHTML={{ __html: codecMath[name] }}
    />
  );
});
