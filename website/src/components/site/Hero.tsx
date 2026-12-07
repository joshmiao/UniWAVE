import { Mail } from "lucide-react";
import { WaveMark } from "../shared/WaveMark";
import { asset } from "../../lib/assets";
import HeroConcept from "./HeroConcept";
import { ResourceLinks } from "../shared/ResourceLinks";
import "../../styles/cover.css";

const authors = [
  ["Yikun Miao", "1,2,*†"],
  ["Hongrui Yin", "1,*"],
  ["Zhiming Liu", "1,*"],
  ["Teng Xi", "2"],
  ["Xiaoyi Pang", "1"],
  ["Quanxin Shou", "1"],
  ["Ziyu Wang", "1"],
  ["Bohai Gu", "1"],
  ["Haodong Wang", "1"],
  ["Guoxin Zhang", "2"],
  ["Pengfei Wan", "2"],
  ["Song Guo", "1,✉"],
];
export default function Hero() {
  return (
    <section id="overview" className="cover">
      <div className="cover-art" aria-hidden="true">
        <svg
          className="cover-wave-field"
          viewBox="0 0 1728 1080"
          preserveAspectRatio="xMidYMid slice"
        >
          <defs>
            <linearGradient
              id="cover-wave-body"
              x1="0"
              y1="920"
              x2="1650"
              y2="160"
              gradientUnits="userSpaceOnUse"
            >
              <stop stopColor="#74b9ee" />
              <stop offset=".46" stopColor="#73d0be" />
              <stop offset=".76" stopColor="#cadb8d" />
              <stop offset="1" stopColor="#f5b17f" />
            </linearGradient>
            <linearGradient
              id="cover-wave-fold"
              x1="500"
              y1="1000"
              x2="1590"
              y2="250"
              gradientUnits="userSpaceOnUse"
            >
              <stop stopColor="#4b94cf" stopOpacity=".24" />
              <stop offset=".55" stopColor="#299d9d" stopOpacity=".4" />
              <stop offset="1" stopColor="#db894f" stopOpacity=".3" />
            </linearGradient>
            <linearGradient id="cover-wave-light" x1="0" y1="0" x2="0" y2="1">
              <stop stopColor="#fffef8" stopOpacity=".64" />
              <stop offset="1" stopColor="#fffef8" stopOpacity="0" />
            </linearGradient>
          </defs>
          <path
            d="M-180 88C190-105 514 42 727 268S1086 555 1350 311S1669-80 1920 38V-100H-180Z"
            fill="#deedf8"
          />
          <path
            d="M-180 610C164 353 394 1121 851 876S1328 304 1520 129S1834 47 1910 184L1890 614C1602 335 1431 726 1090 997S397 1225-180 845Z"
            fill="url(#cover-wave-body)"
          />
          <path
            d="M-180 610C164 353 394 1121 851 876S1328 304 1520 129S1834 47 1910 184C1713 102 1575 324 1436 568S1110 1056 781 1064S163 590-180 743Z"
            fill="url(#cover-wave-light)"
          />
          <path
            d="M-180 743C163 590 452 1074 781 1064S1297 812 1436 568S1713 102 1910 184L1890 614C1602 335 1431 726 1090 997S397 1225-180 845Z"
            fill="url(#cover-wave-fold)"
          />
          <path
            d="M-180 610C164 353 394 1121 851 876S1328 304 1520 129S1834 47 1910 184"
            fill="none"
            stroke="#fffefa"
            strokeWidth="3"
            opacity=".8"
          />
          <path
            d="M-180 743C163 590 452 1074 781 1064S1297 812 1436 568S1713 102 1910 184"
            fill="none"
            stroke="#72aeb7"
            strokeWidth="1.5"
            opacity=".24"
          />
        </svg>
      </div>
      <div className="cover-shell">
        <div className="cover-inner">
          <div className="cover-copy">
            <h1>
              <WaveMark />
              <span>
                Uni<span className="cover-word-accent">WAVE</span>
              </span>
            </h1>
            <div className="cover-details">
              <p className="cover-paper-title">
                Unifying <strong>World as Video</strong> for Embodied
                Intelligence
              </p>
              <div className="cover-authors">
                {authors.map(([name, note]) => (
                  <span key={name}>
                    {name}
                    <sup>{note}</sup>
                  </span>
                ))}
              </div>
              <div className="cover-affiliations">
                <a
                  className="cover-affiliation hkust-affiliation"
                  href="https://hkust.edu.hk/"
                  target="_blank"
                  rel="noreferrer"
                  title="The Hong Kong University of Science and Technology (HKUST)"
                >
                  <sup>1</sup>
                  <img
                    src={asset("/brand/hkust.svg")}
                    width="145"
                    height="46"
                    alt="The Hong Kong University of Science and Technology (HKUST)"
                  />
                </a>
                <span className="affiliation-divider" />
                <a
                  className="cover-affiliation kling-affiliation"
                  href="https://kling.ai/"
                  target="_blank"
                  rel="noreferrer"
                  title="KlingAI"
                >
                  <sup>2</sup>
                  <img
                    src={asset("/brand/kling-wordmark.svg")}
                    width="164"
                    height="44"
                    alt="KlingAI"
                  />
                </a>
              </div>
              <div className="cover-notes">
                <span>* Equal contribution</span>
                <a href="mailto:songguo@cse.ust.hk">
                  <Mail size={12} /> Corresponding author
                </a>
                <span>† Work conducted during an internship at KlingAI</span>
              </div>
              <ResourceLinks showCode showCitation />
            </div>
          </div>
          <HeroConcept />
        </div>
        <div className="cover-thesis">
          <h2>
            <span className="quote-open">“</span>Video generation models are
            <br className="quote-break" />{" "}
            <em>
              pixel-space world policy generators.
              <span className="quote-close">”</span>
            </em>
          </h2>
        </div>
      </div>
      <a className="cover-scroll" href="#film">
        <span>Explore UniWAVE</span>
        <span className="explore-arrow" aria-hidden="true">
          <svg viewBox="0 0 24 24" fill="none">
            <path d="M12 4v15m-6-6 6 6 6-6" />
          </svg>
        </span>
      </a>
    </section>
  );
}
