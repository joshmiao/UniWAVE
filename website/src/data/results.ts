export type ResultRow = {
  name: string;
  family: "VLA" | "WAM" | "World model" | "UniWAVE";
  embodied: boolean;
  values: number[];
};

export type Metric = {
  label: string;
  short: string;
  decimals: number;
  unit?: string;
  lower?: boolean;
};
const row = (
  name: string,
  family: ResultRow["family"],
  embodied: boolean,
  values: number[],
): ResultRow => ({ name, family, embodied, values });

// Values follow the manuscript tables, including their reported rounding.
export const dojoRows: ResultRow[] = [
  row(
    "StarVLA-α",
    "VLA",
    false,
    [
      4.67, 7.54, 0, 0.33, 4.33, 9.9, 6.5, 14.15, 2.44, 3.34, 0.58, 0.67, 3.24,
      6.4,
    ],
  ),
  row(
    "X-VLA",
    "VLA",
    true,
    [
      12.22, 17.9, 1.33, 3.04, 12, 18.32, 9.75, 16.53, 3.56, 4.76, 0.5, 0.55,
      6.52, 10.13,
    ],
  ),
  row(
    "π₀.₅",
    "VLA",
    true,
    [
      14.89, 20.93, 1.44, 5.82, 5.5, 12.4, 14.67, 23.54, 4.67, 5.89, 1.67, 1.98,
      6.93, 11.44,
    ],
  ),
  row(
    "Spatial Forcing",
    "VLA",
    true,
    [
      14.89, 21.25, 3.78, 6.98, 10.58, 17.32, 14.58, 23.26, 4.11, 5.43, 1.58,
      1.78, 8.04, 12.38,
    ],
  ),
  row(
    "Hy-Embodied-0.5-VLA",
    "VLA",
    true,
    [
      16.56, 21.98, 0.22, 1.57, 8, 13.81, 14.92, 25.74, 12.11, 13.37, 0.58,
      0.65, 8.8, 13.07,
    ],
  ),
  row(
    "Xiaomi-Robotics-1",
    "VLA",
    true,
    [
      28, 35.65, 6, 11.44, 18.83, 26.69, 23.67, 38.39, 6.56, 7.81, 3.58, 3.94,
      13.93, 20.07,
    ],
  ),
  row(
    "Galaxea G0.5",
    "VLA",
    true,
    [
      21.44, 27.72, 4.22, 9.2, 20.42, 28.25, 32.25, 44.12, 7.33, 8.61, 1.58,
      1.73, 14.88, 20.23,
    ],
  ),
  row(
    "DM0.5",
    "VLA",
    true,
    [
      17.89, 23.49, 4, 8.06, 16.75, 24.82, 19.5, 33.7, 47.44, 47.74, 2.08, 2.43,
      19.34, 24.9,
    ],
  ),
  row(
    "Fast-WAM",
    "WAM",
    false,
    [
      2.11, 4.33, 0.11, 0.34, 0, 1.96, 5.17, 9.14, 3.44, 3.55, 0.42, 0.42, 2.03,
      3.48,
    ],
  ),
  row(
    "AHA-WAM",
    "WAM",
    false,
    [
      6.22, 10.32, 0.33, 1.26, 2.42, 5.86, 2.67, 8.61, 2.78, 2.97, 0.83, 0.88,
      2.39, 4.82,
    ],
  ),
  row(
    "GigaWorld-Policy",
    "WAM",
    false,
    [
      5.78, 10.28, 0, 0.41, 1.83, 6.15, 8.92, 15.51, 2.22, 3.46, 0.5, 0.54,
      3.27, 6.2,
    ],
  ),
  row(
    "X-WAM",
    "WAM",
    false,
    [
      5.33, 11.24, 1.33, 3.54, 1.83, 6.72, 9.08, 17.47, 4.67, 6.32, 0.25, 0.57,
      3.83, 7.69,
    ],
  ),
  row(
    "OpenWAM-α",
    "WAM",
    true,
    [
      25.56, 33.16, 4.11, 8.26, 9.25, 18.45, 25.33, 34.93, 9.11, 10.41, 1.08,
      1.41, 11.92, 17.18,
    ],
  ),
  row(
    "UniWAVE",
    "UniWAVE",
    false,
    [
      26.89, 35.01, 4.44, 7.01, 21, 31.14, 28.33, 42.9, 38.89, 39.17, 1.67,
      2.21, 21.11, 27.29,
    ],
  ),
  row(
    "UniWAVE w/o PM",
    "UniWAVE",
    false,
    [
      26.56, 33.75, 4.22, 7.5, 19.58, 30.7, 25.75, 41.37, 36.11, 36.44, 0.83,
      1.2, 19.53, 26.07,
    ],
  ),
];

export const twinCleanRows: ResultRow[] = [
  row("StarVLA", "VLA", false, [46.52, 3.16, 24.84]),
  row("EventVLA", "VLA", false, [65.58, 15.74, 40.66]),
  row("GR00T-N1.7", "VLA", true, [43.6, 20.7, 32.15]),
  row("GalaxeaVLA (G0)", "VLA", true, [62.72, 12.72, 37.72]),
  row("Xiaomi-Robotics-0", "VLA", true, [62.86, 18.22, 40.54]),
  row("X-VLA", "VLA", true, [67.96, 20.95, 44.46]),
  row("Spatial Forcing", "VLA", true, [77.18, 26.74, 51.96]),
  row("π₀.₅", "VLA", true, [70.66, 46, 58.33]),
  row("GigaBrain-0.7", "VLA", true, [66.8, 67.92, 67.36]),
  row("Qwen-RobotManip", "VLA", true, [73.2, 62.6, 67.9]),
  row("Qwen-RobotManip-Context", "VLA", true, [84.7, 69.4, 77.05]),
  row("AHA-WAM", "WAM", false, [64.32, 3.2, 33.76]),
  row("Fast-WAM", "WAM", false, [77.76, 1.92, 39.84]),
  row("X-WAM", "WAM", true, [69.98, 25.84, 47.91]),
  row("4D-WAM", "WAM", true, [81.5, 41.8, 61.65]),
  row("OpenWAM-α", "WAM", true, [89.4, 48.7, 69.05]),
  row("OLA-Sem (UniWAM)", "WAM", true, [75.12, 67.56, 71.34]),
  row("UniWAVE", "UniWAVE", false, [91.32, 35.6, 63.46]),
  row("UniWAVE w/o PM", "UniWAVE", false, [90.2, 33.2, 61.7]),
];

export const twinFullRows: ResultRow[] = [
  row("StarVLA", "VLA", false, [88.18, 88.32, 88.25]),
  row("X-VLA", "VLA", true, [72.8, 72.84, 72.82]),
  row("π₀.₅", "VLA", true, [82.7, 76.8, 79.75]),
  row("Qwen-RobotManip", "VLA", true, [93.4, 92.5, 92.95]),
  row("Galaxea G0.5", "VLA", true, [93.7, 92.8, 93.25]),
  row("Qwen-RobotManip-Context", "VLA", true, [93.7, 94, 93.85]),
  row("Fast-WAM", "WAM", false, [91.9, 91.8, 91.85]),
  row("ImageWAM", "WAM", false, [93.2, 93.56, 93.38]),
  row("Motus", "WAM", true, [88.66, 87.02, 87.84]),
  row("X-WAM", "WAM", true, [89.76, 90.68, 90.22]),
  row("LaWAM", "WAM", true, [92.64, 89.8, 91.22]),
  row("LingBot-VA", "WAM", true, [92.93, 91.55, 92.24]),
  row("LingBot-VA 2.0", "WAM", true, [93.8, 93.4, 93.6]),
  row("OpenWAM-α", "WAM", true, [93.74, 93.46, 93.6]),
  row("Next Forcing", "WAM", true, [94.1, 93.5, 93.8]),
  row("ABot-M0.5", "WAM", true, [94, 94.2, 94.1]),
  row("Flex-π (joint)", "WAM", true, [94.34, 94.84, 94.59]),
  row("UniWAVE", "UniWAVE", false, [94.5, 94.06, 94.28]),
  row("UniWAVE w/o PM", "UniWAVE", false, [95.24, 95.22, 95.23]),
];

export const acwmMetrics: Metric[] = [
  { label: "PSNR", short: "PSNR", decimals: 2, unit: "dB" },
  { label: "SSIM", short: "SSIM", decimals: 4 },
  { label: "LPIPS", short: "LPIPS", decimals: 4, lower: true },
  { label: "FVD", short: "FVD", decimals: 2, lower: true },
];
export const idmMetrics: Metric[] = [
  {
    label: "Position · mean",
    short: "Position mean",
    decimals: 2,
    unit: "mm",
    lower: true,
  },
  {
    label: "Position · P95",
    short: "Position P95",
    decimals: 2,
    unit: "mm",
    lower: true,
  },
  {
    label: "Angle · mean",
    short: "Angle mean",
    decimals: 2,
    unit: "°",
    lower: true,
  },
  {
    label: "Angle · P95",
    short: "Angle P95",
    decimals: 2,
    unit: "°",
    lower: true,
  },
  { label: "Gripper · mean", short: "Gripper mean", decimals: 4, lower: true },
  { label: "Gripper · P95", short: "Gripper P95", decimals: 4, lower: true },
];
export const acwmRows = {
  seen: [
    row("Cosmos", "World model", true, [27.52, 0.8581, 0.0918, 117.78]),
    row("DreamDojo", "World model", true, [29.94, 0.898, 0.0624, 65.11]),
    row("UniWAVE", "UniWAVE", false, [31.88, 0.9137, 0.0482, 49.71]),
    row("UniWAVE w/o PM", "UniWAVE", false, [31.88, 0.9133, 0.0498, 49.33]),
  ],
  perturbed: [
    row("Cosmos", "World model", true, [17.57, 0.6308, 0.2389, 301.23]),
    row("DreamDojo", "World model", true, [20.76, 0.7302, 0.1366, 131.26]),
    row("UniWAVE", "UniWAVE", false, [23.31, 0.7864, 0.0881, 86.3]),
    row("UniWAVE w/o PM", "UniWAVE", false, [23.19, 0.7812, 0.0919, 87.14]),
  ],
};
export const idmRows = {
  seen: [
    row("Fast-WAM", "WAM", false, [2.44, 7.05, 0.86, 2.98, 0.0045, 0.0152]),
    row("OpenWAM", "WAM", true, [3.24, 7.94, 0.97, 2.3, 0.0059, 0.0233]),
    row("UniWAVE", "UniWAVE", false, [1.15, 4.47, 0.64, 2.54, 0.002, 0.0099]),
    row(
      "UniWAVE w/o PM",
      "UniWAVE",
      false,
      [1.27, 4.97, 0.71, 2.83, 0.0018, 0.0088],
    ),
  ],
  perturbed: [
    row("Fast-WAM", "WAM", false, [5.73, 14.29, 2.96, 6.97, 0.0291, 0.0748]),
    row("OpenWAM", "WAM", true, [4.13, 9.25, 1.97, 4.59, 0.024, 0.0478]),
    row("UniWAVE", "UniWAVE", false, [4.86, 11.45, 2.32, 6.37, 0.0173, 0.0446]),
    row(
      "UniWAVE w/o PM",
      "UniWAVE",
      false,
      [4.56, 10.03, 2.92, 7.32, 0.0186, 0.0507],
    ),
  ],
};

// Unfiltered means averaged over the appendix's reported 6 cm and 15 cm
// conditions, rounded to the displayed precision. UniWAVE passes all validity
// checks, so its filtered and unfiltered values are identical.
export const idmUnfilteredMeans: Record<
  "seen" | "perturbed",
  Record<string, [number, number, number]>
> = {
  seen: {
    "Fast-WAM": [3.44, 1.25, 0.0051],
    OpenWAM: [2.38, 0.88, 0.0045],
  },
  perturbed: {
    "Fast-WAM": [9.49, 5.02, 0.0355],
    OpenWAM: [5.95, 2.63, 0.0234],
  },
};
