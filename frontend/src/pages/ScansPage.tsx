import { useState } from "react";
import { api } from "../api";
import { Card, Empty, ErrorBox } from "../components/ui";
import { fmtDate, pct, useAsync } from "../hooks";
import { ScanResult } from "./ShelfPage";

export function ScansPage() {
  const [store, setStore] = useState("");
  const [selected, setSelected] = useState<number | null>(null);
  const list = useAsync(() => api.scans(store || undefined), [store]);
  const detail = useAsync(() => (selected ? api.scan(selected) : Promise.resolve(null)), [selected]);

  return (
    <div className="page">
      <h1>Scan history</h1>
      <Card title="Recent scans" actions={<input placeholder="Filter by store" value={store} onChange={(e) => setStore(e.target.value)} />}>
        <ErrorBox error={list.error} />
        {list.data && list.data.length === 0 && <Empty>No scans yet.</Empty>}
        {list.data && list.data.length > 0 && (
          <table className="clickable">
            <thead>
              <tr><th>#</th><th>When</th><th>Store</th><th>Aisle</th><th className="num">Products</th><th className="num">Gaps</th><th className="num">OOS</th><th className="num">Latency</th></tr>
            </thead>
            <tbody>
              {list.data.map((s) => (
                <tr key={s.id} onClick={() => setSelected(s.id)} className={selected === s.id ? "sel" : ""}>
                  <td>{s.id}</td>
                  <td>{fmtDate(s.created_at)}</td>
                  <td>{s.store_id ?? "—"}</td>
                  <td>{s.aisle ?? "—"}</td>
                  <td className="num">{s.n_products}</td>
                  <td className="num">{s.n_gaps}</td>
                  <td className={`num ${s.oos_ratio > 0.1 ? "warn-text" : ""}`}>{pct(s.oos_ratio)}</td>
                  <td className="num">{s.latency_ms.toFixed(0)} ms</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Card>
      {detail.data && <ScanResult scan={detail.data} />}
    </div>
  );
}
