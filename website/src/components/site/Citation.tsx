import { useState } from "react";
import { Check, Copy } from "lucide-react";
import { ResourceLinks } from "../shared/ResourceLinks";

const bibtex = `@misc{miao2026uniwaveunifyingworldvideo,
      title={UniWAVE: Unifying World as Video for Embodied Intelligence},
      author={Yikun Miao and Hongrui Yin and Zhiming Liu and Teng Xi and Xiaoyi Pang and Quanxin Shou and Ziyu Wang and Bohai Gu and Haodong Wang and Guoxin Zhang and Pengfei Wan and Song Guo},
      year={2026},
      eprint={2612.11656},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.11656},
}`;
export default function Citation() {
  const [copied, setCopied] = useState(false);
  const [copyError, setCopyError] = useState(false);
  return (
    <section id="citation" className="section citation-section">
      <div className="citation-copy">
        <p className="section-kicker">05 / Paper & citation</p>
        <h2>
          Building an imagined world
          <br />
          <em>and acting in it.</em>
        </h2>
        <p className="citation-intro">
          If you find UniWAVE useful in your research, please consider citing
          our work.
        </p>
        <ResourceLinks showCode />
      </div>
      <div className="citation-code">
        <div>
          <span>BibTeX</span>
          <button
            onClick={async () => {
              try {
                await navigator.clipboard.writeText(bibtex);
                setCopied(true);
                setCopyError(false);
                window.setTimeout(() => setCopied(false), 2200);
              } catch {
                setCopyError(true);
              }
            }}
          >
            {copied ? <Check size={15} /> : <Copy size={15} />}{" "}
            {copied ? "Copied" : "Copy citation"}
          </button>
        </div>
        <pre tabIndex={0}>{bibtex}</pre>
        {copyError && (
          <p role="status">Select the citation text above to copy it.</p>
        )}
      </div>
    </section>
  );
}
