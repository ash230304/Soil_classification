import { useEffect, useState, type FormEvent } from "react";
import { NavLink, Route, Routes } from "react-router-dom";
import {
  Activity,
  BarChart3,
  Database,
  History,
  Info,
  Leaf,
  Menu,
  Search,
  Sprout,
  Trash2,
  X,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const API = "http://localhost:8000";
const COLORS = ["#2f6b4f", "#83a76f", "#d1ae72", "#c77c62", "#6f7d63"];

async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(`${API}${path}`);
  if (!response.ok) throw new Error(`API request failed: ${response.status}`);
  return response.json();
}

function Shell() {
  const [open, setOpen] = useState(false);
  const nav = [
    ["/", "Overview", Activity],
    ["/analyzer", "Soil Analyzer", Sprout],
    ["/models", "Model Comparison", BarChart3],
    ["/dataset", "Dataset Explorer", Database],
    ["/history", "Prediction History", History],
    ["/about", "About Project", Info],
  ] as const;
  return (
    <div className="app-shell">
      <aside className={open ? "sidebar open" : "sidebar"}>
        <div className="brand">
          <div className="brand-mark"><Leaf size={20} /></div>
          <div><strong>SoilSense</strong><span>AI</span></div>
          <button className="icon-button close" onClick={() => setOpen(false)}><X size={18} /></button>
        </div>
        <nav>
          {nav.map(([path, label, Icon]) => (
            <NavLink key={path} to={path} end={path === "/"} onClick={() => setOpen(false)}>
              <Icon size={18} /><span>{label}</span>
            </NavLink>
          ))}
        </nav>
        <div className="sidebar-footer">
          <span className="status-dot" /> API connected
        </div>
      </aside>
      {open && <button className="scrim" aria-label="Close menu" onClick={() => setOpen(false)} />}
      <main>
        <header className="topbar">
          <button className="icon-button menu" onClick={() => setOpen(true)}><Menu size={20} /></button>
          <div className="topbar-title">Agricultural Intelligence</div>
          <div className="avatar">SE</div>
        </header>
        <div className="content">
          <Routes>
            <Route path="/" element={<Overview />} />
            <Route path="/analyzer" element={<Analyzer />} />
            <Route path="/models" element={<Models />} />
            <Route path="/dataset" element={<Dataset />} />
            <Route path="/history" element={<HistoryPage />} />
            <Route path="/about" element={<About />} />
          </Routes>
        </div>
      </main>
    </div>
  );
}

function PageHeading({ eyebrow, title, description }: { eyebrow: string; title: string; description?: string }) {
  return <div className="page-heading"><span>{eyebrow}</span><h1>{title}</h1>{description && <p>{description}</p>}</div>;
}

function Overview() {
  const [data, setData] = useState<any>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    getJson<any>("/api/overview").then(setData).catch((err) => setError(err.message));
  }, []);
  if (error) return <div className="error-state">{error}</div>;
  if (!data) return <div className="loading">Loading overview...</div>;
  return (
    <>
      <PageHeading eyebrow="PROJECT OVERVIEW" title="Soil intelligence overview" description="Live metrics from the trained local dataset." />
      <div className="metrics-grid">
        <Metric label="Dataset records" value={data.dataset_records.toLocaleString()} />
        <Metric label="Soil categories" value={data.soil_categories} />
        <Metric label="Trained algorithms" value={data.trained_algorithms} />
        <Metric label="Best model" value={data.best_model} />
      </div>
      <div className="dashboard-grid">
        <section className="card wide">
          <div className="card-title"><div><span>CLASS DISTRIBUTION</span><h2>Dataset balance</h2></div></div>
          <div className="chart-wrap">
            <ResponsiveContainer width="100%" height={260}>
              <PieChart>
                <Pie data={data.class_distribution} dataKey="value" nameKey="name" innerRadius={64} outerRadius={96} paddingAngle={2}>
                  {data.class_distribution.map((_: any, i: number) => <Cell key={i} fill={COLORS[i % COLORS.length]} />)}
                </Pie>
                <Tooltip /><Legend />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </section>
        <section className="card">
          <div className="card-title"><div><span>RECENT ACTIVITY</span><h2>Predictions</h2></div></div>
          <div className="activity-list">
            {data.recent_predictions.length === 0 ? <p className="muted">No predictions yet.</p> : data.recent_predictions.map((item: any) => (
              <div className="activity-item" key={item.id}>
                <div className="activity-icon"><Sprout size={16} /></div>
                <div><strong>{item.predicted_class}</strong><span>{item.model_used}</span></div>
                <b>{Math.round(item.confidence * 100)}%</b>
              </div>
            ))}
          </div>
        </section>
      </div>
      <div className="notice"><Info size={18} /><span>{data.disclaimer}</span></div>
    </>
  );
}

function Metric({ label, value }: { label: string; value: string | number }) {
  return <div className="metric"><span>{label}</span><strong>{value}</strong></div>;
}

const ANALYZER_FIELDS = [
  ["temperature", "Temperature", "°C", 24.8, 36],
  ["humidity", "Humidity", "%", 2.3, 65],
  ["conductivity", "Conductivity", "µS/cm", 64, 900],
  ["ph", "pH", "pH", 6, 8.4],
  ["nitrogen", "Nitrogen", "mg/kg", 1, 145],
  ["phosphorus", "Phosphorus", "mg/kg", 31, 359],
  ["potassium", "Potassium", "mg/kg", 24, 354],
] as const;

function Analyzer() {
  const defaults: Record<string, number> = {
    temperature: 31.5, humidity: 35, conductivity: 585, ph: 7.4,
    nitrogen: 83, phosphorus: 220, potassium: 213,
  };
  const [form, setForm] = useState(defaults);
  const [result, setResult] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  async function submit(event: FormEvent) {
    event.preventDefault();
    setLoading(true); setError("");
    try {
      const response = await fetch(`${API}/api/predict`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(form),
      });
      if (!response.ok) throw new Error((await response.json()).detail || "Prediction failed");
      setResult(await response.json());
    } catch (err: any) {
      setError(err.message);
    } finally { setLoading(false); }
  }
  return (
    <>
      <PageHeading eyebrow="SOIL ANALYZER" title="Analyze soil condition" description="Use values within the ranges observed in the dataset." />
      <div className="analyzer-grid">
        <form className="card form-card" onSubmit={submit}>
          <div className="section-title"><Sprout size={18} /><div><span>ENVIRONMENT</span><h2>Sensor measurements</h2></div></div>
          <div className="field-grid">
            {ANALYZER_FIELDS.map(([key, label, unit, min, max]) => (
              <label className="field" key={key}>
                <span>{label}<b>{unit}</b></span>
                <input type="number" step="0.1" min={min} max={max} value={form[key]}
                  onChange={(event) => setForm({ ...form, [key]: Number(event.target.value) })} />
              </label>
            ))}
          </div>
          {error && <div className="inline-error">{error}</div>}
          <div className="form-actions">
            <button type="button" className="secondary" onClick={() => setForm(defaults)}>Reset</button>
            <button type="submit" className="primary" disabled={loading}>{loading ? "Analyzing..." : "Analyze soil"}</button>
          </div>
        </form>
        <section className="card result-card">
          {!result ? (
            <div className="empty-result"><div><Sprout size={28} /></div><h2>Ready for analysis</h2><p>Enter sensor readings and run the selected model.</p></div>
          ) : (
            <>
              <span className="result-label">PREDICTED SOIL CONDITION</span>
              <h2>{result.predicted_class}</h2>
              <div className="confidence"><div style={{ width: `${result.confidence * 100}%` }} /></div>
              <div className="confidence-row"><span>Model score</span><strong>{Math.round(result.confidence * 100)}%</strong></div>
              <div className="probability-list">
                {Object.entries(result.probabilities).sort((a: any, b: any) => b[1] - a[1]).map(([name, value]: any) => (
                  <div key={name}><span>{name}</span><div><i style={{ width: `${value * 100}%` }} /></div><b>{Math.round(value * 100)}%</b></div>
                ))}
              </div>
              <div className="notice compact"><Info size={16} /><span>{result.disclaimer}</span></div>
            </>
          )}
        </section>
      </div>
    </>
  );
}

function Models() {
  const [metrics, setMetrics] = useState<any>(null);
  useEffect(() => { getJson<any>("/api/models/metrics").then(setMetrics); }, []);
  if (!metrics) return <div className="loading">Loading model results...</div>;
  const data = Object.entries(metrics).map(([name, values]: [string, any]) => ({
    name: name.replace("Gaussian ", "Gaussian "),
    accuracy: +(values.accuracy * 100).toFixed(1),
    macro_f1: +(values.f1_macro * 100).toFixed(1),
    cv_macro_f1: +(values.cv_macro_f1_mean * 100).toFixed(1),
  }));
  return (
    <>
      <PageHeading eyebrow="MODEL LAB" title="Model comparison" description="Selection uses cross-validated macro F1 on the training data." />
      <div className="card chart-card">
        <div className="card-title"><div><span>VALIDATION RESULTS</span><h2>Accuracy and macro F1</h2></div></div>
        <ResponsiveContainer width="100%" height={340}>
          <BarChart data={data} margin={{ left: 0, right: 16 }}>
            <CartesianGrid strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey="name" tick={{ fontSize: 12 }} />
            <YAxis domain={[0, 100]} tick={{ fontSize: 12 }} />
            <Tooltip /><Legend />
            <Bar dataKey="accuracy" name="Test accuracy" fill="#2f6b4f" radius={[4, 4, 0, 0]} />
            <Bar dataKey="macro_f1" name="Test macro F1" fill="#83a76f" radius={[4, 4, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div className="table-card card">
        <table><thead><tr><th>Algorithm</th><th>Test accuracy</th><th>Macro F1</th><th>CV macro F1</th><th>Training time</th></tr></thead>
          <tbody>{Object.entries(metrics).map(([name, values]: [string, any]) => (
            <tr key={name}><td>{name}</td><td>{(values.accuracy * 100).toFixed(2)}%</td><td>{(values.f1_macro * 100).toFixed(2)}%</td><td>{(values.cv_macro_f1_mean * 100).toFixed(2)}%</td><td>{values.training_seconds.toFixed(3)} s</td></tr>
          ))}</tbody>
        </table>
      </div>
    </>
  );
}

function Dataset() {
  const [summary, setSummary] = useState<any>(null);
  const [preview, setPreview] = useState<any>(null);
  useEffect(() => {
    getJson<any>("/api/dataset/summary").then(setSummary);
    getJson<any>("/api/dataset/preview?page=1&page_size=10").then(setPreview);
  }, []);
  if (!summary || !preview) return <div className="loading">Loading dataset...</div>;
  return (
    <>
      <PageHeading eyebrow="DATA EXPLORER" title="Dataset inspection" description={`${summary.record_count.toLocaleString()} records across ${summary.feature_count} supported sensor features.`} />
      <div className="dashboard-grid dataset-grid">
        <section className="card"><h2>Class distribution</h2><div className="chart-wrap">
          <ResponsiveContainer width="100%" height={250}><BarChart data={summary.class_distribution}>
            <CartesianGrid strokeDasharray="3 3" vertical={false}/><XAxis dataKey="name"/><YAxis/><Tooltip/>
            <Bar dataKey="value" fill="#2f6b4f" radius={[4,4,0,0]}/>
          </BarChart></ResponsiveContainer>
        </div></section>
        <section className="card"><h2>Data quality</h2><div className="quality-list">
          {summary.missing.map((item: any) => <div key={item.feature}><span>{item.feature}</span><b>{item.count}</b></div>)}
        </div></section>
      </div>
      <section className="table-card card"><div className="card-title"><div><span>DATA PREVIEW</span><h2>First 10 records</h2></div></div>
        <div className="table-scroll"><table><thead><tr>{preview.columns.map((column: string) => <th key={column}>{column}</th>)}</tr></thead>
          <tbody>{preview.rows.map((row: any, i: number) => <tr key={i}>{preview.columns.map((column: string) => <td key={column}>{row[column]}</td>)}</tr>)}</tbody></table></div>
      </section>
    </>
  );
}

function HistoryPage() {
  const [records, setRecords] = useState<any[]>([]);
  const [search, setSearch] = useState("");
  const [selectedClass, setSelectedClass] = useState("");
  async function load() {
    const params = new URLSearchParams();
    if (search) params.set("search", search);
    if (selectedClass) params.set("soil_class", selectedClass);
    setRecords(await getJson<any[]>(`/api/predictions?${params}`));
  }
  useEffect(() => { load(); }, [search, selectedClass]);
  async function remove(id: number) {
    await fetch(`${API}/api/predictions/${id}`, { method: "DELETE" });
    load();
  }
  return (
    <>
      <PageHeading eyebrow="PREDICTION LOG" title="Prediction history" description="Persisted results from local soil analyses." />
      <div className="history-toolbar">
        <div className="search"><Search size={17}/><input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search predictions" /></div>
        <select value={selectedClass} onChange={(event) => setSelectedClass(event.target.value)}>
          <option value="">All classes</option>{["Excellent","Good","Moderate","Poor","Marginal"].map((item) => <option key={item}>{item}</option>)}
        </select>
      </div>
      <section className="table-card card">
        {records.length === 0 ? <div className="empty-table">No prediction records found.</div> :
          <div className="table-scroll"><table><thead><tr><th>ID</th><th>Predicted class</th><th>Model</th><th>Confidence</th><th>Date</th><th></th></tr></thead>
            <tbody>{records.map((item) => <tr key={item.id}>
              <td>#{item.id}</td><td><strong>{item.predicted_class}</strong></td><td>{item.model_used}</td><td>{Math.round(item.confidence * 100)}%</td>
              <td>{new Date(item.created_at).toLocaleString()}</td><td><button className="icon-button danger" onClick={() => remove(item.id)} aria-label="Delete prediction"><Trash2 size={16}/></button></td>
            </tr>)}</tbody></table></div>}
      </section>
    </>
  );
}

function About() {
  return (
    <>
      <PageHeading eyebrow="ACADEMIC PROJECT" title="About SoilSense AI" description="A complete machine-learning demonstration with verified local data." />
      <div className="about-grid">
        <section className="card"><span>PROBLEM STATEMENT</span><h2>Soil condition classification</h2><p>SoilSense compares five classifiers using temperature, humidity, conductivity, pH, nitrogen, phosphorus, and potassium readings to predict a soil-condition category.</p></section>
        <section className="card"><span>METHODOLOGY</span><h2>Leakage-aware evaluation</h2><p>The project excludes derived SQI columns and pH classes, uses a stratified 80/20 split, performs cross-validation, and selects the best model using macro F1.</p></section>
        <section className="card"><span>LIMITATIONS</span><h2>Scope and generalization</h2><p>The workbook does not document sampling geography or license. Predictions are not laboratory-grade testing and should not be interpreted as USDA texture or taxonomic soil classification.</p></section>
        <section className="card"><span>ALGORITHMS</span><h2>Five-model comparison</h2><p>Support Vector Machine, Random Forest, K-Nearest Neighbors, Decision Tree, and Gaussian Naive Bayes are trained using scikit-learn pipelines.</p></section>
      </div>
    </>
  );
}

export default function App() {
  return <Shell />;
}
