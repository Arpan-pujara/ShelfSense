import { useMemo, useState } from "react";
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, type EvalRun } from "../api";
import { Card, Empty, ErrorBox, Stat } from "../components/ui";
import { fmtDate, pct, useAsync } from "../hooks";

type Task = EvalRun["task"];
const TASKS: { id: Task; label: string; primary: string[] }[] = [
  { id: "detection", label: "Detection", primary: ["map50", "recall", "precision"] },
  { id: "classification", label: "SKU classification", primary: ["top1", "top5", "macro_f1"] },
  { id: "retrieval", label: "Retrieval", primary: ["recall@1", "recall@5", "mrr"] },
];
const LABELS: Record<string, string> = {
  map50: "mAP@50", recall: "Recall", precision: "Precision", top1: "Top-1", top5: "Top-5",
  macro_f1: "Macro F1", "recall@1": "Recall@1", "recall@5": "Recall@5", "recall@10": "Recall@10", mrr: "MRR",
  n_images: "Images", n_queries: "Queries", conf_threshold: "Conf. threshold", p50_latency_ms: "p50 latency (ms)",
  p95_latency_ms: "p95 latency (ms)", n_gt: "GT boxes", n_pred: "Predictions", ap50: "AP@50", f1: "F1", train_loss: "Train loss", epoch: "Best epoch",
};
const COLORS = ["#b98cff", "#f5b942", "#f7a8d8", "#7fe0b0", "#93c5fd"];
const isRate = (k: string) => !/latency|n_|epoch|loss|threshold/.test(k);

function ApiKeySettings() {
  const [key, setKey] = useState(() => localStorage.getItem("shelfsense.apiKey") ?? "");
  const [saved, setSaved] = useState(false);
  return (
    <Card title="Settings">
      <form className="row" onSubmit={(e) => { e.preventDefault(); localStorage.setItem("shelfsense.apiKey", key); setSaved(true); }}>
        <input type="password" placeholder="API key (if the API requires one)" value={key} onChange={(e) => { setKey(e.target.value); setSaved(false); }} />
        <button>{saved ? "Saved" : "Save"}</button>
      </form>
      <p className="muted small">Stored in this browser only and sent as <code>X-API-Key</code> on write requests.</p>
    </Card>
  );
}

export function EvalPage() {
  const [task, setTask] = useState<Task>("detection");
  const runs = useAsync(() => api.evals(task), [task]);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const spec = TASKS.find((t) => t.id === task)!;
  const run = runs.data?.find((r) => r.id === selectedId) ?? runs.data?.[0] ?? null;

  const trend = useMemo(
    () => [...(runs.data ?? [])].reverse().map((r) => ({ name: `#${r.id}`, ...r.metrics })),
    [runs.data],
  );
  const prCurves = Object.entries(run?.curves?.pr ?? {});
  const perClass = Object.entries(run?.per_class ?? {});
  const classCols = perClass.length ? Object.keys(perClass[0][1]) : [];

  return (
    <div className="page">
      <h1>Evaluation</h1>
      <p className="lede">Offline results registered by the training pipeline. Detection is scored on stores held out of training.</p>
      <div className="tabs" role="tablist">
        {TASKS.map((t) => (
          <button key={t.id} role="tab" aria-selected={t.id === task} className={t.id === task ? "on" : ""} onClick={() => { setTask(t.id); setSelectedId(null); }}>
            {t.label}
          </button>
        ))}
      </div>
      <ErrorBox error={runs.error} />
      {runs.data && runs.data.length === 0 && (
        <Empty>No {spec.label.toLowerCase()} runs yet. Run the matching <code>shelfsense_ml</code> evaluation with <code>--api-url</code>.</Empty>
      )}
      {run && (
        <>
          <div className="stats">
            {spec.primary.filter((k) => k in run.metrics).map((k) => (
              <Stat key={k} label={LABELS[k] ?? k} value={pct(run.metrics[k])} />
            ))}
            {Object.entries(run.metrics)
              .filter(([k]) => !spec.primary.includes(k))
              .slice(0, 3)
              .map(([k, v]) => <Stat key={k} label={LABELS[k] ?? k} value={isRate(k) ? pct(v) : Number(v.toFixed(2))} />)}
          </div>
          <div className="grid-2">
            <Card title={`Run #${run.id}`}>
              <dl className="kv">
                <dt>Model</dt><dd>{run.model_name}</dd>
                <dt>Version</dt><dd className="mono">{run.model_version}</dd>
                <dt>Dataset</dt><dd>{run.dataset}</dd>
                <dt>Split</dt><dd>{run.split}</dd>
                <dt>Date</dt><dd>{fmtDate(run.created_at)}</dd>
              </dl>
              {run.notes && <p className="muted small">{run.notes}</p>}
            </Card>
            <Card title="Trend across runs">
              {trend.length < 2 ? <p className="muted">Register more runs to see a trend.</p> : (
                <ResponsiveContainer width="100%" height={220}>
                  <LineChart data={trend} margin={{ top: 8, right: 16, bottom: 0, left: -12 }}>
                    <CartesianGrid stroke="#2c2145" vertical={false} />
                    <XAxis dataKey="name" tick={{ fontSize: 12 }} />
                    <YAxis domain={[0, 1]} tickFormatter={(v) => `${Math.round(v * 100)}%`} tick={{ fontSize: 12 }} />
                    <Tooltip formatter={(v: number) => pct(v)} />
                    <Legend />
                    {spec.primary.map((k, i) => <Line key={k} dataKey={k} name={LABELS[k] ?? k} stroke={COLORS[i]} strokeWidth={2} dot={{ r: 3 }} />)}
                  </LineChart>
                </ResponsiveContainer>
              )}
            </Card>
          </div>
          {prCurves.length > 0 && (
            <Card title="Precision–recall at IoU 0.5">
              <ResponsiveContainer width="100%" height={280}>
                <LineChart margin={{ top: 8, right: 16, bottom: 16, left: -12 }}>
                  <CartesianGrid stroke="#2c2145" />
                  <XAxis type="number" dataKey="r" domain={[0, 1]} tickFormatter={(v) => `${Math.round(v * 100)}%`} label={{ value: "Recall", position: "insideBottom", offset: -8 }} tick={{ fontSize: 12 }} />
                  <YAxis type="number" domain={[0, 1]} tickFormatter={(v) => `${Math.round(v * 100)}%`} tick={{ fontSize: 12 }} />
                  <Tooltip formatter={(v: number) => pct(v)} labelFormatter={(v) => `recall ${pct(Number(v))}`} />
                  <Legend verticalAlign="top" />
                  {prCurves.map(([cls, pts], i) => (
                    <Line key={cls} name={cls} data={pts.map(([r, p]) => ({ r, p }))} dataKey="p" stroke={COLORS[i % COLORS.length]} strokeWidth={2} dot={false} type="stepAfter" />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </Card>
          )}
          {perClass.length > 0 && (
            <Card title={`Per class · ${perClass.length}`}>
              <div className="scroll">
                <table>
                  <thead><tr><th>Class</th>{classCols.map((c) => <th key={c} className="num">{LABELS[c] ?? c}</th>)}</tr></thead>
                  <tbody>
                    {perClass.slice(0, 500).map(([cls, m]) => (
                      <tr key={cls}>
                        <td className="mono">{cls}</td>
                        {classCols.map((c) => <td key={c} className="num">{isRate(c) ? pct(m[c]) : m[c]}</td>)}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          )}
          <Card title="All runs">
            <table className="clickable">
              <thead><tr><th>#</th><th>When</th><th>Model</th><th>Split</th>{spec.primary.map((k) => <th key={k} className="num">{LABELS[k] ?? k}</th>)}</tr></thead>
              <tbody>
                {runs.data!.map((r) => (
                  <tr key={r.id} onClick={() => setSelectedId(r.id)} className={r.id === run.id ? "sel" : ""}>
                    <td>{r.id}</td><td>{fmtDate(r.created_at)}</td><td className="mono">{r.model_version}</td><td>{r.split}</td>
                    {spec.primary.map((k) => <td key={k} className="num">{pct(r.metrics[k])}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </Card>
        </>
      )}
      <ApiKeySettings />
    </div>
  );
}
