export const MODEL_VERSION = "wdbc-logistic-v3";

export const features = [
  {
    key: "radius_mean",
    label: "Radius mean",
    helper: "Mean distance from nucleus center to perimeter."
  },
  {
    key: "texture_mean",
    label: "Texture mean",
    helper: "Standard deviation of gray-scale values."
  },
  {
    key: "perimeter_mean",
    label: "Perimeter mean",
    helper: "Cell nucleus perimeter."
  },
  {
    key: "area_mean",
    label: "Area mean",
    helper: "Cell nucleus area."
  },
  {
    key: "smoothness_mean",
    label: "Smoothness mean",
    helper: "Local variation in radius lengths."
  },
  {
    key: "compactness_mean",
    label: "Compactness mean",
    helper: "Perimeter squared divided by area minus 1."
  },
  {
    key: "concavity_mean",
    label: "Concavity mean",
    helper: "Severity of concave portions of the contour."
  },
  {
    key: "concave_points_mean",
    label: "Concave points mean",
    helper: "Number of concave portions of the contour."
  },
  {
    key: "symmetry_mean",
    label: "Symmetry mean",
    helper: "Symmetry of the cell nucleus."
  },
  {
    key: "fractal_dimension_mean",
    label: "Fractal dimension mean",
    helper: "Coastline approximation of the nucleus boundary."
  }
];

export const csvFeatures = [
  ...features,
  { key: "radius_se", label: "Radius SE" },
  { key: "texture_se", label: "Texture SE" },
  { key: "perimeter_se", label: "Perimeter SE" },
  { key: "area_se", label: "Area SE" },
  { key: "smoothness_se", label: "Smoothness SE" },
  { key: "compactness_se", label: "Compactness SE" },
  { key: "concavity_se", label: "Concavity SE" },
  { key: "concave_points_se", label: "Concave points SE" },
  { key: "symmetry_se", label: "Symmetry SE" },
  { key: "fractal_dimension_se", label: "Fractal dimension SE" },
  { key: "radius_worst", label: "Radius worst" },
  { key: "texture_worst", label: "Texture worst" },
  { key: "perimeter_worst", label: "Perimeter worst" },
  { key: "area_worst", label: "Area worst" },
  { key: "smoothness_worst", label: "Smoothness worst" },
  { key: "compactness_worst", label: "Compactness worst" },
  { key: "concavity_worst", label: "Concavity worst" },
  { key: "concave_points_worst", label: "Concave points worst" },
  { key: "symmetry_worst", label: "Symmetry worst" },
  { key: "fractal_dimension_worst", label: "Fractal dimension worst" }
];

export const emptyMeasurement = Object.fromEntries(features.map((feature) => [feature.key, ""]));

export function validateMeasurements(measurements) {
  const errors = {};
  for (const feature of features) {
    const value = Number(measurements[feature.key]);
    if (!Number.isFinite(value) || value < 0) {
      errors[feature.key] = "Enter a non-negative number.";
    }
  }
  return errors;
}

export function parsePatientCsv(text) {
  const lines = text
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);

  if (lines.length < 2) {
    throw new Error("CSV needs a header row and at least one patient row.");
  }

  const headers = splitCsvLine(lines[0]).map(normalizeHeader);
  const missing = csvFeatures.filter((feature) => !headers.includes(feature.key)).map((feature) => feature.key);
  if (missing.length > 0) {
    throw new Error(`CSV is missing columns: ${missing.join(", ")}`);
  }

  return lines.slice(1).map((line, index) => {
    const cells = splitCsvLine(line);
    const record = {};
    csvFeatures.forEach((feature) => {
      const columnIndex = headers.indexOf(feature.key);
      const raw = cells[columnIndex] ?? "";
      const value = Number(raw);
      if (!Number.isFinite(value) || value < 0) {
        throw new Error(`Invalid ${feature.key} value on CSV row ${index + 2}.`);
      }
      record[feature.key] = value;
    });
    return record;
  });
}

export function csvTemplate() {
  const headers = csvFeatures.map((feature) => feature.key).join(",");
  const example = [
    17.99,
    10.38,
    122.8,
    1001,
    0.1184,
    0.2776,
    0.3001,
    0.1471,
    0.2419,
    0.07871,
    1.095,
    0.9053,
    8.589,
    153.4,
    0.006399,
    0.04904,
    0.05373,
    0.01587,
    0.03003,
    0.006193,
    25.38,
    17.33,
    184.6,
    2019,
    0.1622,
    0.6656,
    0.7119,
    0.2654,
    0.4601,
    0.1189
  ].join(",");
  return `${headers}\n${example}\n`;
}

function splitCsvLine(line) {
  const cells = [];
  let current = "";
  let quoted = false;

  for (let index = 0; index < line.length; index += 1) {
    const char = line[index];
    const next = line[index + 1];
    if (char === '"' && quoted && next === '"') {
      current += '"';
      index += 1;
    } else if (char === '"') {
      quoted = !quoted;
    } else if (char === "," && !quoted) {
      cells.push(current.trim());
      current = "";
    } else {
      current += char;
    }
  }
  cells.push(current.trim());
  return cells;
}

function normalizeHeader(header) {
  return header.trim().toLowerCase().replaceAll(" ", "_").replaceAll("-", "_").replaceAll(".", "");
}
