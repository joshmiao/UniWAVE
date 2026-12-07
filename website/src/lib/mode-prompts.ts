/** Fixed task-independent prompts from the paper's supplementary prompt table. */
export const fixedModePrompts = {
  acwm: "Generate future RGB observations conditioned on the current RGB observation, current robot state, and the given future robot actions.",
  idm: "Recover the robot actions from the observed RGB video, conditioned on the current robot state.",
} as const;

/** Short illustrations for the architecture figure, not literal model inputs. */
export const illustratedModePrompts = {
  policy: "Cover the blocks from left to right.",
  acwm: "Predict the visual future from the given actions.",
  idm: "Recover actions from the observed video.",
} as const;

// Policy displays the task instruction; ACWM and IDM display their fixed prompt.
export function displayModePrompt(
  mode: "policy" | "acwm" | "idm",
  task: string,
) {
  return mode === "policy" ? task : fixedModePrompts[mode];
}
