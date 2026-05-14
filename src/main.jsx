import React, { useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  AlertTriangle,
  ArrowDownToLine,
  BarChart3,
  CheckCircle2,
  ClipboardList,
  Database,
  FileUp,
  Loader2,
  Save,
  ShieldCheck,
  Stethoscope
} from "lucide-react";
import {
  csvTemplate,
  emptyMeasurement,
  features,
  parsePatientCsv,
  validateMeasurements
} from "./ml";
import { loadModel, predictBatch, predictPatient } from "./api";
import {
  fetchPatientCases,
  isSupabaseConfigured,
  savePatientCase
} from "./supabaseClient";
import "./styles.css";

const initialDoctorForm = {
  doctorName: "",
  patientCode: "",
  age: "",
  sex: "Female",
  clinicalNotes: ""
};

function App() {
  const [model, setModel] = useState(null);
  const [modelError, setModelError] = useState("");
  const [doctorForm, setDoctorForm] = useState(initialDoctorForm);
  const [measurements, setMeasurements] = useState(emptyMeasurement);
  const [activeFullMeasurements, setActiveFullMeasurements] = useState(null);
  const [fieldErrors, setFieldErrors] = useState({});
  const [prediction, setPrediction] = useState(null);
  const [cases, setCases] = useState([]);
  const [batchRows, setBatchRows] = useState([]);
  const [toast, setToast] = useState("");
  const [saving, setSaving] = useState(false);
  const fileInputRef = useRef(null);

  useEffect(() => {
    let mounted = true;

    loadModel()
      .then((loadedModel) => {
        if (!mounted) return;
        setModel(loadedModel);
        setMeasurements(formatExample(loadedModel.examples.benign));
        setActiveFullMeasurements(loadedModel.examples.benign);
      })
      .catch((error) => {
        if (mounted) setModelError(error.message);
      });

    return () => {
      mounted = false;
    };
  }, []);

  useEffect(() => {
    fetchPatientCases().then(({ data }) => setCases(data ?? []));
  }, []);

  useEffect(() => {
    if (!toast) return undefined;
    const timeout = window.setTimeout(() => setToast(""), 4200);
    return () => window.clearTimeout(timeout);
  }, [toast]);

  const canAnalyze = Boolean(model);

  const metricCards = useMemo(() => {
    if (!model) return [];
    return [
      {
        label: "Accuracy",
        value: model.validation.accuracy,
        detail: "Held-out validation"
      },
      {
        label: "Precision",
        value: model.validation.precision,
        detail: "Malignant prediction quality"
      },
      {
        label: "Recall",
        value: model.validation.recall,
        detail: "Malignant cases detected"
      },
      {
        label: "Specificity",
        value: model.validation.specificity,
        detail: "Benign cases recognized"
      },
      {
        label: "Balanced accuracy",
        value: model.validation.balancedAccuracy,
        detail: "Class-balanced holdout score"
      },
      {
        label: "ROC AUC",
        value: model.validation.rocAuc,
        detail: "Ranking quality across thresholds"
      }
    ].filter((metric) => Number.isFinite(metric.value));
  }, [model]);

  const featureSummary = getFeatureSummary(model);

  function updateDoctorForm(key, value) {
    setDoctorForm((current) => ({ ...current, [key]: value }));
  }

  function updateMeasurement(key, value) {
    setMeasurements((current) => ({ ...current, [key]: value }));

    // Once the doctor edits the form manually, stop relying on the old full CSV row.
    // Manual mode sends the visible 10 mean features only.
    setActiveFullMeasurements(null);

    setFieldErrors((current) => {
      const next = { ...current };
      delete next[key];
      return next;
    });
  }

  async function analyzePatient() {
    if (!model) return;

    const errors = validateMeasurements(measurements);
    const formErrors = {};

    if (!doctorForm.doctorName.trim()) {
      formErrors.doctorName = "Doctor name is required.";
    }

    if (!doctorForm.patientCode.trim()) {
      formErrors.patientCode = "Patient code is required.";
    }

    const nextErrors = { ...errors, ...formErrors };
    setFieldErrors(nextErrors);

    if (Object.keys(nextErrors).length > 0) {
      setToast("Please complete the required patient and measurement fields.");
      return;
    }

    const visibleMeasurements = Object.fromEntries(
      features.map((feature) => [feature.key, Number(measurements[feature.key])])
    );

    // If the current case came from a single-row CSV, send the full 30-feature row.
    // If the doctor edited the form manually, send only the 10 visible mean features.
    const payloadMeasurements = activeFullMeasurements
      ? {
          ...activeFullMeasurements,
          ...visibleMeasurements
        }
      : visibleMeasurements;

    try {
      const result = await predictPatient(payloadMeasurements);
      setPrediction(result);
      setBatchRows([]);
      setToast(
        activeFullMeasurements
          ? "Analyzed patient using full CSV measurements."
          : "Analyzed patient using manual mean measurements."
      );
    } catch (error) {
      setToast(error.message);
    }
  }

  async function saveCase() {
    if (!prediction) {
      setToast("Analyze a patient before saving the case.");
      return;
    }

    setSaving(true);

    const visibleMeasurements = Object.fromEntries(
      features.map((feature) => [feature.key, Number(measurements[feature.key])])
    );

    const savedMeasurements = activeFullMeasurements
      ? {
          ...activeFullMeasurements,
          ...visibleMeasurements
        }
      : visibleMeasurements;

    const payload = {
      doctor_name: doctorForm.doctorName.trim(),
      patient_code: doctorForm.patientCode.trim(),
      age: doctorForm.age ? Number(doctorForm.age) : null,
      sex: doctorForm.sex,
      clinical_notes: doctorForm.clinicalNotes.trim() || null,
      measurements: savedMeasurements,
      probability: prediction.probability,
      risk_level: prediction.riskLevel,
      recommendation: prediction.recommendation,
      top_drivers: prediction.topDrivers,
      model_version: model.modelVersion
    };

    if (!isSupabaseConfigured) {
      const localCase = {
        ...payload,
        id: crypto.randomUUID(),
        created_at: new Date().toISOString()
      };

      setCases((current) => [localCase, ...current].slice(0, 20));
      setToast("Case stored in local preview mode. Add Supabase keys to save remotely.");
      setSaving(false);
      return;
    }

    const { data, error } = await savePatientCase(payload);
    setSaving(false);

    if (error) {
      setToast(`Supabase save failed: ${error.message}`);
      return;
    }

    setCases((current) => [data, ...current].slice(0, 20));
    setToast("Patient case saved to Supabase.");
  }

  function loadExample(type) {
    if (!model) return;

    const example = model.examples[type];

    setMeasurements(formatExample(example));
    setActiveFullMeasurements(example);
    setPrediction(null);
    setBatchRows([]);
    setFieldErrors({});
    setToast(`${type === "benign" ? "Lower-risk" : "Higher-risk"} example loaded.`);
  }

  async function handleCsvUpload(event) {
    if (!model) return;

    const file = event.target.files?.[0];
    if (!file) return;

    try {
      const text = await file.text();
      const rows = parsePatientCsv(text);

      if (rows.length === 0) {
        throw new Error("CSV does not contain patient rows.");
      }

      // Single-row CSV:
      // Treat it as one patient case, load values into the form, analyze it,
      // and show the result in the main prediction card.
      if (rows.length === 1) {
        const firstRow = rows[0];

        setMeasurements(
          Object.fromEntries(
            features.map((feature) => [
              feature.key,
              String(firstRow[feature.key] ?? "")
            ])
          )
        );

        setActiveFullMeasurements(firstRow);

        const result = await predictPatient(firstRow);

        setPrediction(result);
        setBatchRows([]);
        setFieldErrors({});
        setToast("CSV patient row loaded and analyzed using full 30-feature input.");
        return;
      }

      // Multi-row CSV:
      // Keep CSV upload as batch analysis.
      const analyzed = await predictBatch(rows);

      setBatchRows(analyzed.rows);
      setPrediction(null);
      setActiveFullMeasurements(null);
      setFieldErrors({});
      setToast(`Analyzed ${analyzed.rows.length} CSV patient rows.`);
    } catch (error) {
      setToast(error.message);
    } finally {
      event.target.value = "";
    }
  }

  function downloadTemplate() {
    const blob = new Blob([csvTemplate()], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");

    link.href = url;
    link.download = "patient_fna_template.csv";
    link.click();

    URL.revokeObjectURL(url);
  }

  return (
    <main className="app-shell">
      <section className="topbar" aria-label="Application header">
        <div>
          <p className="eyebrow">Biomedical Data Analytics</p>
          <h1>Breast Cancer Risk Analytics</h1>
          <p className="header-copy">
            A clinical dashboard for doctor-entered FNA measurements, ML risk prediction, and Supabase case tracking.
          </p>
        </div>

        <div className="status-cluster" aria-label="System status">
          <StatusPill
            icon={<Database size={17} />}
            label={isSupabaseConfigured ? "Supabase connected" : "Local preview mode"}
            tone={isSupabaseConfigured ? "ok" : "warn"}
          />

          <StatusPill
            icon={<ShieldCheck size={17} />}
            label={model ? `${model.modelVersion ?? "Model"} trained` : "Training model"}
            tone={model ? "ok" : "neutral"}
          />

          {featureSummary ? (
            <StatusPill
              icon={<BarChart3 size={17} />}
              label={`${featureSummary.selected}/${featureSummary.input} features selected`}
              tone="neutral"
            />
          ) : null}
        </div>
      </section>

      {modelError ? (
        <section className="error-state" role="alert">
          <AlertTriangle size={24} />
          <div>
            <h2>Dataset could not be loaded</h2>
            <p>{modelError}</p>
          </div>
        </section>
      ) : null}

      {!model && !modelError ? (
        <section className="loading-state" aria-live="polite">
          <Loader2 className="spin" size={28} />
          <span>Training the risk model from the UCI WDBC dataset...</span>
        </section>
      ) : null}

      {model ? (
        <>
          <section className="metrics-grid" aria-label="Model validation metrics">
            {metricCards.map((metric) => (
              <article className="metric-card" key={metric.label}>
                <span>{metric.label}</span>
                <strong>{formatPercent(metric.value)}</strong>
                <small>{metric.detail}</small>
              </article>
            ))}
          </section>

          <section className="workspace">
            <form className="entry-panel" onSubmit={(event) => event.preventDefault()}>
              <div className="section-heading">
                <Stethoscope size={22} />
                <div>
                  <h2>Doctor Case Entry</h2>
                  <p>Record patient context and FNA measurements for analysis.</p>
                </div>
              </div>

              <div className="form-grid compact">
                <Field
                  label="Doctor name"
                  value={doctorForm.doctorName}
                  onChange={(value) => updateDoctorForm("doctorName", value)}
                  error={fieldErrors.doctorName}
                  required
                />

                <Field
                  label="Patient code"
                  value={doctorForm.patientCode}
                  onChange={(value) => updateDoctorForm("patientCode", value)}
                  error={fieldErrors.patientCode}
                  required
                />

                <Field
                  label="Age"
                  type="number"
                  value={doctorForm.age}
                  onChange={(value) => updateDoctorForm("age", value)}
                  min="1"
                  max="120"
                />

                <label className="field">
                  <span>Sex</span>
                  <select
                    value={doctorForm.sex}
                    onChange={(event) => updateDoctorForm("sex", event.target.value)}
                  >
                    <option>Female</option>
                    <option>Male</option>
                    <option>Other</option>
                  </select>
                </label>
              </div>

              <label className="field">
                <span>Clinical notes</span>
                <textarea
                  value={doctorForm.clinicalNotes}
                  onChange={(event) => updateDoctorForm("clinicalNotes", event.target.value)}
                  rows="3"
                  placeholder="Relevant symptoms, imaging context, family history, or biopsy notes"
                />
              </label>

              <div className="section-subheading">
                <ClipboardList size={20} />
                <h3>FNA Mean Measurements</h3>
              </div>

              {activeFullMeasurements ? (
                <p className="csv-mode-note">
                  Full 30-feature CSV/example data is active. The form displays the 10 mean features, while prediction uses all available measurements.
                </p>
              ) : null}

              <div className="measurement-grid">
                {features.map((feature) => (
                  <label className="field measure-field" key={feature.key}>
                    <span>{feature.label}</span>
                    <input
                      inputMode="decimal"
                      type="number"
                      min="0"
                      step="any"
                      value={measurements[feature.key]}
                      onChange={(event) => updateMeasurement(feature.key, event.target.value)}
                      aria-invalid={Boolean(fieldErrors[feature.key])}
                    />
                    <small>{feature.helper}</small>
                    {fieldErrors[feature.key] ? <em>{fieldErrors[feature.key]}</em> : null}
                  </label>
                ))}
              </div>

              <div className="action-row">
                <button
                  className="primary-action"
                  type="button"
                  onClick={analyzePatient}
                  disabled={!canAnalyze}
                >
                  <Activity size={18} />
                  Analyze Patient
                </button>

                <button
                  className="secondary-action"
                  type="button"
                  onClick={saveCase}
                  disabled={saving || !prediction}
                >
                  {saving ? <Loader2 className="spin" size={18} /> : <Save size={18} />}
                  Save Case
                </button>
              </div>

              <div className="utility-row">
                <button type="button" onClick={() => loadExample("benign")}>
                  Lower-risk example
                </button>

                <button type="button" onClick={() => loadExample("malignant")}>
                  Higher-risk example
                </button>

                <button type="button" onClick={() => fileInputRef.current?.click()}>
                  <FileUp size={17} />
                  Upload CSV
                </button>

                <button type="button" onClick={downloadTemplate}>
                  <ArrowDownToLine size={17} />
                  Template
                </button>

                <input
                  ref={fileInputRef}
                  className="visually-hidden"
                  type="file"
                  accept=".csv"
                  onChange={handleCsvUpload}
                />
              </div>
            </form>

            <aside className="results-panel" aria-label="Prediction results">
              <PredictionCard prediction={prediction} />
              <Insights prediction={prediction} />
              <ModelDetails model={model} />
              <BatchResults rows={batchRows} />
            </aside>
          </section>

          <section className="history-section">
            <div className="section-heading">
              <BarChart3 size={22} />
              <div>
                <h2>Saved Case History</h2>
                <p>Recent predictions loaded from Supabase, or local preview cases when keys are not configured.</p>
              </div>
            </div>

            <CasesTable cases={cases} />
          </section>
        </>
      ) : null}

      {toast ? (
        <div className="toast" role="status" aria-live="polite">
          {toast}
        </div>
      ) : null}
    </main>
  );
}

function StatusPill({ icon, label, tone }) {
  return (
    <span className={`status-pill ${tone}`}>
      {icon}
      {label}
    </span>
  );
}

function Field({ label, value, onChange, error, required, type = "text", ...props }) {
  return (
    <label className="field">
      <span>
        {label}
        {required ? <b aria-label="required">*</b> : null}
      </span>

      <input
        type={type}
        value={value}
        onChange={(event) => onChange(event.target.value)}
        aria-invalid={Boolean(error)}
        {...props}
      />

      {error ? <em>{error}</em> : null}
    </label>
  );
}

function PredictionCard({ prediction }) {
  if (!prediction) {
    return (
      <section className="prediction-card empty">
        <CheckCircle2 size={28} />
        <h2>Ready for analysis</h2>
        <p>Enter a doctor case, add FNA measurements, then run the model to generate a risk assessment.</p>
      </section>
    );
  }

  return (
    <section className={`prediction-card ${prediction.riskTone}`}>
      <p className="eyebrow">Current prediction</p>

      <div className="risk-score">
        <strong>{formatPercent(prediction.probability)}</strong>
        <span>{prediction.riskLevel}</span>
      </div>

      <div
        className="risk-meter"
        aria-label={`Risk probability ${formatPercent(prediction.probability)}`}
      >
        <span style={{ width: `${Math.round(prediction.probability * 100)}%` }} />
      </div>

      <p>{prediction.recommendation}</p>
    </section>
  );
}

function Insights({ prediction }) {
  if (!prediction) {
    return (
      <section className="insight-panel">
        <h2>Feature insights</h2>
        <p className="muted">The top risk drivers and cohort positions will appear after analysis.</p>
      </section>
    );
  }

  return (
    <section className="insight-panel">
      <h2>Feature insights</h2>

      <div className="driver-list">
        {prediction.topDrivers.map((driver) => (
          <article className="driver-row" key={driver.key}>
            <div>
              <strong>{driver.label}</strong>
              <span>{driver.signal}</span>
            </div>
            <span>{driver.value.toPrecision(4)}</span>
          </article>
        ))}
      </div>

      <div className="feature-table" role="table" aria-label="Feature contribution table">
        <div className="feature-row header" role="row">
          <span>Feature</span>
          <span>Percentile</span>
          <span>Signal</span>
        </div>

        {prediction.insights.map((insight) => (
          <div className="feature-row" role="row" key={insight.key}>
            <span>{insight.label}</span>
            <span>{Math.round(insight.percentile)}%</span>
            <span>{insight.signal}</span>
          </div>
        ))}
      </div>
    </section>
  );
}

function ModelDetails({ model }) {
  if (!model?.preprocessingSummary || !model?.trainingConfig || !model?.featureRanking?.length) {
    return null;
  }

  const prep = model.preprocessingSummary;
  const best = model.trainingConfig.bestHyperparameters ?? {};
  const topFeatures = model.featureRanking.slice(0, 4);

  return (
    <section className="model-panel">
      <div>
        <h2>Model preprocessing</h2>
        <p className="muted">
          {prep.selectedFeatureCount} of {prep.inputFeatureCount} WDBC features retained after correlation filtering.
        </p>
      </div>

      <div className="model-stats">
        <span>
          <strong>{prep.droppedCorrelatedCount}</strong>
          Dropped correlated
        </span>

        <span>
          <strong>{formatNumber(prep.maxSelectedAbsCorrelation)}</strong>
          Max selected corr.
        </span>

        <span>
          <strong>
            {best.lr ?? "-"} / {best.l2 ?? "-"}
          </strong>
          LR / L2
        </span>
      </div>

      <div className="ranking-list" aria-label="Top model features">
        {topFeatures.map((feature) => (
          <article className="ranking-row" key={feature.key}>
            <span>#{feature.rank}</span>
            <strong>{feature.label}</strong>
            <small>{feature.direction}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function getFeatureSummary(model) {
  if (!model) return null;

  if (model.preprocessingSummary) {
    return {
      input: model.preprocessingSummary.inputFeatureCount,
      selected: model.preprocessingSummary.selectedFeatureCount
    };
  }

  if (model.selectedFeatures?.length && model.features?.length) {
    return {
      input: model.features.length,
      selected: model.selectedFeatures.length
    };
  }

  if (model.features?.length) {
    return {
      input: model.features.length,
      selected: model.features.length
    };
  }

  return null;
}

function BatchResults({ rows }) {
  if (rows.length === 0) return null;

  const highCount = rows.filter((row) => row.result.riskTone === "high").length;
  const average = rows.reduce((sum, row) => sum + row.result.probability, 0) / rows.length;

  return (
    <section className="batch-panel">
      <h2>CSV batch analysis</h2>

      <p>
        {rows.length} rows analyzed. Average malignant-risk estimate:{" "}
        <strong>{formatPercent(average)}</strong>. Higher-risk rows:{" "}
        <strong>{highCount}</strong>.
      </p>

      <div className="batch-list">
        {rows.slice(0, 8).map((row) => (
          <article className="batch-row" key={row.id}>
            <span>Row {row.id}</span>
            <strong>{formatPercent(row.result.probability)}</strong>
            <small>{row.result.riskLevel}</small>
          </article>
        ))}
      </div>
    </section>
  );
}

function CasesTable({ cases }) {
  if (!cases.length) {
    return (
      <div className="empty-history">
        <Database size={24} />
        <p>No saved cases yet. Analyze a patient and save the case to begin the history.</p>
      </div>
    );
  }

  return (
    <div className="case-table" role="table" aria-label="Saved patient cases">
      <div className="case-row header" role="row">
        <span>Patient</span>
        <span>Doctor</span>
        <span>Risk</span>
        <span>Probability</span>
        <span>Saved</span>
      </div>

      {cases.map((patientCase) => (
        <div className="case-row" role="row" key={patientCase.id}>
          <span>{patientCase.patient_code}</span>
          <span>{patientCase.doctor_name}</span>
          <span>{patientCase.risk_level}</span>
          <span>{formatPercent(Number(patientCase.probability))}</span>
          <span>{new Date(patientCase.created_at).toLocaleString()}</span>
        </div>
      ))}
    </div>
  );
}

function formatExample(example) {
  return Object.fromEntries(
    features.map((feature) => [feature.key, Number(example[feature.key]).toPrecision(5)])
  );
}

function formatPercent(value) {
  return `${Math.round(value * 1000) / 10}%`;
}

function formatNumber(value) {
  return Number(value).toLocaleString(undefined, { maximumFractionDigits: 3 });
}

createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);