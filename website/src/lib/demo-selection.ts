import type { CaseSummary, Mode, MediaStream } from "../data/cases";

export const demoConditions = [
  {
    id: "moderate_expert_command_replay",
    label: "Replay · 6 cm pair",
    description:
      "Unperturbed expert commands, paired with the 6 cm perturbation collection.",
  },
  {
    id: "larger_expert_command_replay",
    label: "Replay · 15 cm pair",
    description:
      "Unperturbed expert commands, paired with the 15 cm perturbation collection.",
  },
  {
    id: "moderate_new_trajectory",
    label: "Perturbed · 6 cm",
    description:
      "Trajectories collected with 6 cm position perturbations and 20° rotation perturbations.",
  },
  {
    id: "larger_new_trajectory",
    label: "Perturbed · 15 cm",
    description:
      "Trajectories collected with 15 cm position perturbations and 45° rotation perturbations.",
  },
] as const;

/** Distances refer to the two supplied collection settings, never inferred from trajectories. */
export function collectionDistance(sample: CaseSummary): 6 | 15 | null {
  return sample.sourceGroup.startsWith("moderate_")
    ? 6
    : sample.sourceGroup.startsWith("larger_")
      ? 15
      : null;
}
export function availableDemoCases(
  catalog: CaseSummary[],
  mode: Mode,
): CaseSummary[] {
  const source = catalog.filter((c) => c.mode === mode);
  if (mode === "policy") return source.filter((c) => c.category === "primary");
  const choices = new Map<string, CaseSummary>();
  for (const sample of source) {
    const distance = collectionDistance(sample);
    if (distance === null) continue;
    // A replay and a perturbed trajectory are distinct experimental conditions,
    // even when they belong to the same 6 cm / 15 cm collection pair.
    const key = `${sample.taskId}-${sample.sourceGroup}`;
    const current = choices.get(key);
    if (
      !current ||
      (sample.category === "primary" && current.category !== "primary")
    )
      choices.set(key, sample);
  }
  return [...choices.values()].sort(
    (a, b) =>
      a.title.localeCompare(b.title) ||
      collectionDistance(a)! - collectionDistance(b)!,
  );
}

/** Only native wrist streams are eligible; composite mosaics are not wrist cameras. */
export function wristStreamsFor(
  streams: MediaStream[],
  source: MediaStream,
): MediaStream[] {
  if (source.kind === "action") return [];
  return ["left_wrist", "right_wrist"].flatMap((camera) => {
    const stream = streams.find(
      (s) =>
        s.camera === camera &&
        s.kind === source.kind &&
        s.model === source.model &&
        s.role === source.role,
    );
    return stream ? [stream] : [];
  });
}
