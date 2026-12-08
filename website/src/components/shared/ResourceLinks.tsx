import { Braces, Github } from "lucide-react";
import { asset } from "../../lib/assets";
import "../../styles/resource-links.css";

export function ResourceLinks({
  showCode = false,
  showCitation = false,
}: {
  showCode?: boolean;
  showCitation?: boolean;
}) {
  return (
    <div className="resource-links">
      <a
        className="resource-link resource-paper"
        href="https://arxiv.org/pdf/2612.11656"
        target="_blank"
        rel="noreferrer"
      >
        <span className="resource-icon">
          <img
            src={asset("/brand/arxiv-mark.svg")}
            alt=""
            width="24"
            height="32"
          />
        </span>
        <span>Paper</span>
      </a>
      {showCode && (
        <a
          className="resource-link resource-code"
          href="https://github.com/joshmiao/UniWAVE"
          target="_blank"
          rel="noreferrer"
          aria-label="UniWAVE code on GitHub"
        >
          <span className="resource-icon" aria-hidden="true">
            <Github size={28} />
          </span>
          <span>Code</span>
        </a>
      )}
      <a
        className="resource-link resource-model"
        href="https://huggingface.co/joshmiao/UniWAVE"
        target="_blank"
        rel="noreferrer"
        aria-label="UniWAVE model weights on Hugging Face"
      >
        <span className="resource-icon">
          <img
            src={asset("/brand/huggingface.svg")}
            alt=""
            width="32"
            height="32"
          />
        </span>
        <span>
          {showCitation ? "Model" : "Model weights"}
        </span>
      </a>
      {showCitation && (
        <a className="resource-link resource-citation" href="#citation">
          <span className="resource-icon">
            <Braces size={28} />
          </span>
          <span>BibTeX</span>
        </a>
      )}
    </div>
  );
}
