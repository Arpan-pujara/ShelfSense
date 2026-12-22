import { NavLink, Outlet } from "react-router-dom";
import { api } from "../api";
import { useAsync } from "../hooks";

const NAV = [
  ["/", "Shelf analysis"],
  ["/search", "Product search"],
  ["/scans", "Scan history"],
  ["/evaluation", "Evaluation"],
  ["/catalog", "Catalog"],
] as const;

export function Layout() {
  const health = useAsync(() => api.health(), []);
  const h = health.data;
  const tone = health.error ? "bad" : h?.stub_models ? "warn" : "good";
  return (
    <div className="shell">
      <aside className="side">
        <div className="brand">
          <span className="logo" aria-hidden /> ShelfSense <em>dashboard</em>
        </div>
        <a className="lab" href="https://www.phanova.in/lab" target="_blank" rel="noopener noreferrer">
          PHANOVA LAB · EXPERIMENT
        </a>
        <nav>
          {NAV.map(([to, label]) => (
            <NavLink key={to} to={to} end={to === "/"}>
              {label}
            </NavLink>
          ))}
        </nav>
        <div className={`health ${tone}`} title={h?.warnings.join("\n") || undefined}>
          <span className="dot" />
          {health.error ? "API unreachable" : h ? (h.stub_models ? "Stub models" : "Models live") : "Checking…"}
          {h && (
            <dl>
              <dt>detector</dt><dd>{h.models.detector ?? "—"}</dd>
              <dt>classifier</dt><dd>{h.models.classifier ?? "kNN fallback"}</dd>
              <dt>embedder</dt><dd>{h.models.embedder ?? "—"}</dd>
            </dl>
          )}
        </div>
        <p className="credit">
          A <a href="https://www.phanova.in/lab" target="_blank" rel="noopener noreferrer">Phanova Lab</a> prototype by Arpan Pujara
        </p>
      </aside>
      <main className="main">
        <Outlet />
      </main>
    </div>
  );
}
