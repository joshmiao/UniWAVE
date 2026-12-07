import {
  useLayoutEffect,
  useRef,
  useState,
  type ReactNode,
  type CSSProperties,
} from "react";
import { ArrowDown, ArrowUp, ChevronDown } from "lucide-react";
import {
  acwmMetrics,
  acwmRows,
  dojoRows,
  idmMetrics,
  idmRows,
  idmUnfilteredMeans,
  twinCleanRows,
  twinFullRows,
} from "../../data/results";
import type { Metric, ResultRow } from "../../data/results";
import { WaveMark } from "../shared/WaveMark";
import { useRowPopover } from "../shared/RowPopover";
import "../../styles/results.css";

type Option<T extends string> = { value: T; label: string };
function Switch<T extends string>({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: T;
  options: Option<T>[];
  onChange: (value: T) => void;
}) {
  const root = useRef<HTMLDivElement>(null);
  const [indicator, setIndicator] = useState({
    x: 0,
    y: 0,
    width: 0,
    height: 0,
  });
  useLayoutEffect(() => {
    const element = root.current;
    if (!element) return;
    const update = () => {
      const button = element.querySelector<HTMLButtonElement>(
        '[aria-pressed="true"]',
      );
      if (!button) return;
      const next = {
        x: button.offsetLeft,
        y: button.offsetTop,
        width: button.offsetWidth,
        height: button.offsetHeight,
      };
      setIndicator((old) =>
        old.x === next.x &&
        old.y === next.y &&
        old.width === next.width &&
        old.height === next.height
          ? old
          : next,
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
      className="result-switch"
      role="group"
      aria-label={label}
      style={
        {
          "--result-x": `${indicator.x}px`,
          "--result-y": `${indicator.y}px`,
          "--result-width": `${indicator.width}px`,
          "--result-height": `${indicator.height}px`,
        } as CSSProperties
      }
    >
      <span className="result-switch-indicator" aria-hidden="true" />
      {options.map((option) => (
        <button
          key={option.value}
          aria-pressed={value === option.value}
          onClick={() => onChange(option.value)}
        >
          {option.label}
        </button>
      ))}
    </div>
  );
}
function format(value: number, metric: Metric) {
  return value.toFixed(metric.decimals);
}
function compare(a: ResultRow, b: ResultRow, index: number, metric: Metric) {
  return (a.values[index] - b.values[index]) * (metric.lower ? 1 : -1);
}

function MetricList({
  metrics,
  values,
  columns = 3,
}: {
  metrics: Metric[];
  values: number[];
  columns?: 2 | 3;
}) {
  return (
    <div className="popover-metrics" data-columns={columns}>
      {metrics.map((metric, index) => (
        <span className="popover-metric" key={metric.label}>
          <small title={metric.label}>
            {metric.short
              .replace("Gen. standard", "Gen. std")
              .replace("Gen. random", "Gen. rand")}
          </small>
          <b>
            {format(values[index], metric)}
            {metric.unit && ` ${metric.unit}`}
          </b>
        </span>
      ))}
    </div>
  );
}

function InverseDetails({
  filtered,
  unfiltered,
}: {
  filtered: number[];
  unfiltered: number[];
}) {
  return (
    <table className="popover-comparison">
      <tbody>
        {[
          { label: "Filtered", values: filtered },
          { label: "Unfiltered", values: unfiltered },
        ].map(({ label, values }) => (
          <tr key={label}>
            <th scope="row">{label}:</th>
            {[0, 2, 4].map((metricIndex, i) => (
              <td key={metricIndex}>
                <span className="popover-metric">
                  <small title={idmMetrics[metricIndex].label}>
                    {["Pos.", "Angle", "Grip."][i]}
                  </small>
                  <b>
                    {format(values[i], idmMetrics[metricIndex])}
                    {idmMetrics[metricIndex].unit &&
                      ` ${idmMetrics[metricIndex].unit}`}
                  </b>
                </span>
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function ResultsTable({
  rows,
  metrics,
  caption,
  defaultIndex = metrics.length - 1,
  allowFilter = true,
  showTools = true,
  supplement,
  supplementTitle,
  supplementLayout = "metrics",
}: {
  rows: ResultRow[];
  metrics: Metric[];
  caption: string;
  defaultIndex?: number;
  allowFilter?: boolean;
  showTools?: boolean;
  supplement?: (row: ResultRow) => ReactNode;
  supplementTitle?: string;
  supplementLayout?: "metrics" | "comparison";
}) {
  const inspection = useRowPopover();
  const inspected = rows.find((row) => row.name === inspection.active);
  const [sort, setSort] = useState({ index: defaultIndex, reversed: false });
  const [filter, setFilter] = useState<"all" | "no-extra">("all");
  const sorted = [...rows]
    .filter((row) => filter === "all" || !row.embodied)
    .sort(
      (a, b) =>
        compare(a, b, sort.index, metrics[sort.index]) *
        (sort.reversed ? -1 : 1),
    );
  const best = metrics.map((metric, index) =>
    (metric.lower ? Math.min : Math.max)(
      ...rows.map((row) => row.values[index]),
    ),
  );
  return (
    <div className="result-table-module">
      {showTools && (
        <div className="result-table-tools">
          <span>
            <small>
              <strong>Bold = best</strong> · Select a column to sort
            </small>
          </span>
          {allowFilter && (
            <Switch
              label="Embodied pretraining filter"
              value={filter}
              onChange={(value) => {
                inspection.close();
                setFilter(value);
              }}
              options={[
                { value: "all", label: "All methods" },
                { value: "no-extra", label: "No embodied pretraining" },
              ]}
            />
          )}
        </div>
      )}
      <span className="table-scroll-cue">
        Scroll horizontally to compare all metrics{" "}
        <span aria-hidden="true">→</span>
      </span>
      <div
        tabIndex={0}
        style={{ "--metric-count": metrics.length } as CSSProperties}
        className={`result-table-scroll ${metrics.length > 4 ? "wide-metrics" : ""}`}
        role="region"
        aria-label={`${caption}. All reported methods.`}
      >
        <table className="research-table">
          <caption className="sr-only">
            {caption}. Bold values are best among all reported methods. Select a
            metric to sort.
          </caption>
          <colgroup>
            <col className="rank-col" />
            <col className="method-col" />
            <col className="pretrain-col" />
            {metrics.map((m) => (
              <col key={m.label} />
            ))}
          </colgroup>
          <thead>
            <tr>
              <th scope="col" className="rank-heading">
                #
              </th>
              <th scope="col">Method</th>
              <th scope="col" className="pretrain-heading">
                Embodied
                <br />
                pretraining
              </th>
              {metrics.map((metric, index) => (
                <th
                  key={metric.label}
                  scope="col"
                  className={sort.index === index ? "is-sorted" : ""}
                  aria-sort={
                    sort.index === index
                      ? Boolean(metric.lower) !== sort.reversed
                        ? "ascending"
                        : "descending"
                      : "none"
                  }
                >
                  <button
                    onClick={() =>
                      setSort({
                        index,
                        reversed: sort.index === index ? !sort.reversed : false,
                      })
                    }
                    aria-label={`Sort by ${metric.label}, ${Boolean(metric.lower) !== (sort.index === index ? !sort.reversed : false) ? "lowest" : "highest"} first`}
                  >
                    <span>{metric.short}</span>
                    <small>
                      {metric.unit && <span>{metric.unit}</span>}
                      {metric.lower ? (
                        <ArrowDown size={12} />
                      ) : (
                        <ArrowUp size={12} />
                      )}
                      <ChevronDown
                        size={11}
                        className={`sort-arrow ${sort.index === index ? "selected" : ""} ${sort.reversed ? "reversed" : ""}`}
                      />
                    </small>
                  </button>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {sorted.map((row, rowIndex) => {
              const ours = row.family === "UniWAVE";
              const rank = rowIndex + 1;
              const detail = supplement?.(row);
              return (
                <tr
                  key={row.name}
                  {...inspection.rowProps(row.name, Boolean(detail))}
                  tabIndex={detail ? 0 : undefined}
                  data-inspectable={detail ? "true" : undefined}
                  className={
                    ours
                      ? row.name === "UniWAVE"
                        ? "row-uniwave"
                        : "row-variant"
                      : ""
                  }
                >
                  <td className="rank-cell">
                    <span>{rank}</span>
                  </td>
                  <th scope="row">
                    <div className="method-cell">
                      {ours && <WaveMark />}
                      <span className="method-name-stack">
                        <span>{row.name}</span>
                        <small className="mobile-pretrain">
                          Pretraining{" "}
                          <b data-used={row.embodied}>
                            {row.embodied ? "Yes" : "No"}
                          </b>
                        </small>
                      </span>
                    </div>
                  </th>
                  <td className="pretrain-cell">
                    <span
                      className={row.embodied ? "has-pretrain" : "no-pretrain"}
                      aria-label={
                        row.embodied
                          ? "Uses embodied pretraining"
                          : "No embodied pretraining"
                      }
                      title={
                        row.embodied
                          ? "Uses embodied pretraining"
                          : "No embodied pretraining"
                      }
                    >
                      {row.embodied ? "Yes" : "No"}
                    </span>
                  </td>
                  {row.values.map((value, index) => (
                    <td
                      key={index}
                      className={`metric-cell ${index === sort.index ? "sorted-metric" : ""}`}
                    >
                      <span
                        className={value === best[index] ? "best-value" : ""}
                      >
                        {format(value, metrics[index])}
                      </span>
                    </td>
                  ))}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {inspected &&
        supplement &&
        inspection.popover(inspected.name, supplement(inspected), {
          subtitle: supplementTitle,
          layout: supplementLayout,
        })}
    </div>
  );
}

export default function ResultsSection() {
  const [benchmark, setBenchmark] = useState<"dojo" | "twin">("dojo");
  const [dojoMetric, setDojoMetric] = useState<"score" | "success">("score");
  const [training, setTraining] = useState<"full" | "clean">("full");
  const isDojo = benchmark === "dojo";
  const metrics: Metric[] = isDojo
    ? [
        "Generalization · standard",
        "Generalization · randomized",
        "Precision",
        "Long horizon",
        "Memory",
        "Open vocabulary",
        "Overall",
      ].map((label, i) => ({
        label,
        short: [
          "Gen. standard",
          "Gen. random",
          "Precision",
          "Long horizon",
          "Memory",
          "Open vocab.",
          "Overall",
        ][i],
        decimals: 2,
        unit: dojoMetric === "success" ? "%" : undefined,
      }))
    : ["Clean", "Randomized", "Average"].map((label) => ({
        label,
        short: label,
        decimals: 2,
        unit: "%",
      }));
  const rows = isDojo
    ? dojoRows.map((row) => ({
        ...row,
        values: row.values.filter(
          (_, i) => i % 2 === (dojoMetric === "score" ? 1 : 0),
        ),
      }))
    : training === "full"
      ? twinFullRows
      : twinCleanRows;
  return (
    <section
      id="results"
      className="section research-results"
      aria-labelledby="policy-results-title"
    >
      <header className="section-heading">
        <p className="section-kicker">03 / Results</p>
        <h2 id="policy-results-title">Policy performance</h2>
        <p className="section-intro">
          UniWAVE adapts a pretrained video model directly to bimanual
          manipulation,
          <strong> without additional embodied pretraining.</strong> RoboDojo
          evaluates five capability dimensions across 42 tasks; RoboTwin 2.0
          tests 50 tasks in clean and randomized environments.
        </p>
      </header>
      <div className="benchmark-workspace">
        <div className="benchmark-toolbar">
          <Switch
            label="Benchmark"
            value={benchmark}
            onChange={setBenchmark}
            options={[
              { value: "dojo", label: "RoboDojo" },
              { value: "twin", label: "RoboTwin 2.0" },
            ]}
          />
          {isDojo ? (
            <Switch
              label="RoboDojo metric"
              value={dojoMetric}
              onChange={setDojoMetric}
              options={[
                { value: "score", label: "Task score" },
                { value: "success", label: "Success rate" },
              ]}
            />
          ) : (
            <Switch
              label="Training setting"
              value={training}
              onChange={setTraining}
              options={[
                { value: "full", label: "Full" },
                { value: "clean", label: "Clean-only" },
              ]}
            />
          )}
        </div>
        <div
          className={`benchmark-overview benchmark-highlight ${isDojo ? "dojo-highlight" : ""}`}
          aria-live="polite"
        >
          <div className="benchmark-context">
            <h3>{isDojo ? "RoboDojo" : "RoboTwin 2.0"}</h3>
            <p>
              {isDojo
                ? "Overall performance"
                : training === "full"
                  ? "Full training"
                  : "Clean-only training"}
            </p>
          </div>
          {["UniWAVE", "UniWAVE w/o PM"].map((name) => {
            const row = rows.find((r) => r.name === name)!;
            return (
              <div
                className={`benchmark-model ${name === "UniWAVE" ? "main-model" : ""}`}
                key={name}
              >
                <h4>{name}</h4>
                <div className="benchmark-model-values">
                  {(isDojo
                    ? [
                        {
                          label: "Task score",
                          value: dojoRows.find((r) => r.name === name)!
                            .values[13],
                        },
                        {
                          label: "Success rate",
                          value: dojoRows.find((r) => r.name === name)!
                            .values[12],
                        },
                      ]
                    : [
                        { label: "Clean", value: row.values[0] },
                        { label: "Randomized", value: row.values[1] },
                      ]
                  ).map((m) => (
                    <div key={m.label}>
                      <strong>
                        {m.value.toFixed(2)}
                        {(!isDojo || m.label === "Success rate") && (
                          <span>%</span>
                        )}
                      </strong>
                      <span>{m.label}</span>
                    </div>
                  ))}
                </div>
              </div>
            );
          })}
        </div>
        <ResultsTable
          key={`${benchmark}-${training}-${dojoMetric}`}
          rows={rows}
          metrics={metrics}
          caption={
            isDojo
              ? `RoboDojo · ${dojoMetric === "score" ? "task score" : "success rate (%)"}`
              : "Success rate (%)"
          }
          supplementTitle={
            isDojo
              ? dojoMetric === "score"
                ? "Success rate (%)"
                : "Task score"
              : training === "full"
                ? "Clean-only training"
                : "Full training"
          }
          supplement={(row) => {
            if (isDojo) {
              const original = dojoRows.find((r) => r.name === row.name)!;
              return (
                <MetricList
                  metrics={metrics.map((metric) => ({
                    ...metric,
                    unit: undefined,
                  }))}
                  values={metrics.map(
                    (_, i) =>
                      original.values[i * 2 + (dojoMetric === "score" ? 0 : 1)],
                  )}
                />
              );
            }
            const other = (
              training === "full" ? twinCleanRows : twinFullRows
            ).find((r) => r.name === row.name);
            return other ? (
              <MetricList metrics={metrics} values={other.values} />
            ) : null;
          }}
        />
      </div>
    </section>
  );
}

function ModelingResult({ inverse = false }: { inverse?: boolean }) {
  const [condition, setCondition] = useState<"seen" | "perturbed">("seen");
  const rows = (inverse ? idmRows : acwmRows)[condition];
  const metrics = inverse ? idmMetrics : acwmMetrics;
  const id = inverse ? "inverse-dynamics" : "world-modeling";
  const detailCondition = inverse
    ? condition
    : condition === "seen"
      ? "perturbed"
      : "seen";
  return (
    <section
      id={id}
      className="section research-results world-results"
      aria-labelledby={`${id}-title`}
    >
      <header className="section-heading">
        <p className="section-kicker">
          Results / {inverse ? "Inverse dynamics" : "World modeling"}
        </p>
        <h3 id={`${id}-title`}>
          {inverse
            ? "Inverse dynamics modeling"
            : "Action-conditioned world modeling"}
        </h3>
        <p className="section-intro">
          {inverse
            ? "UniWAVE recovers robot commands from the observed visual future. Position, rotation and gripper errors are reported as mean and P95; lower is better."
            : "UniWAVE predicts visual futures from the current observation and future commands. Higher PSNR/SSIM indicate better image fidelity; lower LPIPS/FVD indicate smaller perceptual and video-distribution differences."}{" "}
          Seen actions replay expert commands; perturbed actions test novel
          trajectories. Each setting averages two collection conditions.
        </p>
      </header>
      <div className="benchmark-workspace">
        <div className="modeling-result-toolbar">
          <span className="result-table-hint">
            <small>
              <strong>Bold = best</strong> · Select a column to sort
            </small>
          </span>
          <Switch
            label={
              inverse
                ? "Inverse dynamics action condition"
                : "World modeling action condition"
            }
            value={condition}
            onChange={setCondition}
            options={[
              { value: "seen", label: "Seen actions" },
              { value: "perturbed", label: "Perturbed actions" },
            ]}
          />
        </div>
        <ResultsTable
          key={`${id}-${condition}`}
          rows={rows}
          metrics={metrics}
          defaultIndex={0}
          allowFilter={false}
          showTools={false}
          caption={`${inverse ? "Inverse dynamics" : "Action-conditioned world modeling"}, ${condition} actions`}
          supplementTitle={`${detailCondition === "seen" ? "Seen" : "Perturbed"} actions${inverse ? " · mean errors" : ""}`}
          supplementLayout={inverse ? "comparison" : "metrics"}
          supplement={(row) => {
            const detail = (inverse ? idmRows : acwmRows)[detailCondition].find(
              (r) => r.name === row.name,
            );
            if (!detail) return null;
            if (inverse) {
              const filtered = [0, 2, 4].map((i) => detail.values[i]);
              const unfiltered =
                row.family === "UniWAVE"
                  ? filtered
                  : idmUnfilteredMeans[detailCondition][row.name];
              return unfiltered ? (
                <InverseDetails filtered={filtered} unfiltered={unfiltered} />
              ) : null;
            }
            return (
              <MetricList
                metrics={metrics}
                values={detail.values}
                columns={2}
              />
            );
          }}
        />
      </div>
    </section>
  );
}

export function WorldResultsSection() {
  return (
    <>
      <ModelingResult />
      <ModelingResult inverse />
    </>
  );
}
