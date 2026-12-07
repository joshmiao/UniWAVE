import { asset } from "../../lib/assets";
import { WaveMark } from "../shared/WaveMark";

export default function Footer() {
  return (
    <footer className="footer">
      <svg
        className="footer-wave"
        viewBox="0 0 1440 230"
        preserveAspectRatio="none"
        aria-hidden="true"
      >
        {Array.from({ length: 9 }, (_, i) => (
          <path
            key={i}
            d={`M-40 ${190 + i * 5} C200 ${30 + i * 12} 420 ${320 - i * 8} 690 ${135 + i * 4} S1080 ${-40 + i * 13} 1480 ${125 + i * 7}`}
            fill="none"
            stroke={i < 3 ? "#72a9dc" : i < 6 ? "#dfaa83" : "#80b6a2"}
            opacity={0.48 - (i % 3) * 0.07}
            strokeWidth={1.5 + (i % 3 === 0 ? 0.8 : 0)}
          />
        ))}
      </svg>
      <div className="footer-inner">
        <a className="brand" href="#overview">
          <WaveMark />
          UniWAVE
        </a>
        <div className="footer-affiliations">
          <a href="https://hkust.edu.hk/" target="_blank" rel="noreferrer">
            <img
              className="footer-hkust"
              src={asset("/brand/hkust.svg")}
              width="172"
              height="52"
              alt="HKUST"
            />
          </a>
          <a href="https://kling.ai/" target="_blank" rel="noreferrer">
            <img
              className="footer-kling"
              src={asset("/brand/kling-wordmark.svg")}
              width="173"
              height="46"
              alt="KlingAI"
            />
          </a>
        </div>
        <p className="footer-template-credit">
          If you use this project page as a template, please link back to the{" "}
          <a href="https://joshmiao.github.io/UniWAVE/">UniWAVE website</a>.
        </p>
      </div>
    </footer>
  );
}
