import { useState } from "react";
import { useAsync } from "../hooks";
import { api, mediaUrl, type ShelfScan } from "../api";
import { DetectionOverlay } from "../components/DetectionOverlay";
import { Card, ErrorBox, ImageDrop, Stat } from "../components/ui";
import { pct } from "../hooks";

export function ScanResult({ scan }: { scan: ShelfScan }) {
  const [minScore, setMinScore] = useState(0);
  const s = scan.summary;
  const facings = Object.entries(s.facings);
  const catalog = useAsync(() => api.products({ limit: 500 }), []);
  const names = new Map(catalog.data?.items.map((p) => [p.sku, p.name]) ?? []);
  const TOP = 10;
  return (
    <div className="stack">
      <div className="stats">
        <Stat label="Products" value={s.n_products} />
        <Stat label="Gaps" value={s.n_gaps} tone={s.n_gaps ? "warn" : "good"} />
        <Stat label="Out-of-stock" value={pct(s.oos_ratio)} hint="gap area share" tone={s.oos_ratio > 0.1 ? "warn" : "good"} />
        <Stat label="Unrecognised" value={s.unknown_products} />
        <Stat label="Latency" value={`${scan.latency_ms.toFixed(0)} ms`} />
      </div>
      <Card
        title={`Scan #${scan.id}${scan.store_id ? ` · ${scan.store_id}` : ""}${scan.aisle ? ` / ${scan.aisle}` : ""}`}
        actions={
          <label className="inline">
            min score {minScore.toFixed(2)}
            <input type="range" min={0} max={0.95} step={0.05} value={minScore} onChange={(e) => setMinScore(+e.target.value)} />
          </label>
        }
      >
        <DetectionOverlay
          src={mediaUrl(scan.image_url) ?? ""}
          width={scan.width}
          height={scan.height}
          detections={scan.detections}
          minScore={minScore}
        />
        <div className="legend">
          <span className="sw product" /> product <span className="sw unknown" /> unrecognised <span className="sw gap" /> gap
          <span className="muted right">{scan.model_version}</span>
        </div>
      </Card>
      <Card title="Facings by SKU" actions={facings.length > TOP ? <span className="muted small">top {TOP} of {facings.length}</span> : undefined}>
        {facings.length ? (
          <table>
            <thead><tr><th>SKU</th><th>Product</th><th className="num">Facings</th><th>Share</th></tr></thead>
            <tbody>
              {facings.slice(0, TOP).map(([sku, n]) => (
                <tr key={sku}>
                  <td className="mono">{sku}</td>
                  <td>{names.get(sku) ?? "—"}</td>
                  <td className="num">{n}</td>
                  <td><div className="bar"><div style={{ width: pct(n / Math.max(s.n_products, 1), 0) }} /></div></td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <p className="muted">No products matched the catalog. Add products on the Catalog page.</p>
        )}
      </Card>
    </div>
  );
}

export function ShelfPage() {
  const [file, setFile] = useState<File | null>(null);
  const [store, setStore] = useState("");
  const [aisle, setAisle] = useState("");
  const [scan, setScan] = useState<ShelfScan | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const run = async () => {
    if (!file) return;
    setBusy(true);
    setError(null);
    try {
      setScan(await api.analyzeShelf(file, store, aisle));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="page">
      <h1>Shelf analysis</h1>
      <p className="lede">Detect products and out-of-stock gaps on a shelf photo and match each facing to a catalog SKU.</p>
      <div className="grid-2">
        <Card title="Shelf photo">
          <ImageDrop onFile={setFile} label="Drop a shelf photo or click to choose" />
          <div className="row">
            <input placeholder="Store ID" value={store} onChange={(e) => setStore(e.target.value)} />
            <input placeholder="Aisle" value={aisle} onChange={(e) => setAisle(e.target.value)} />
            <button className="primary" disabled={!file || busy} onClick={run}>{busy ? "Analysing…" : "Analyse"}</button>
          </div>
          <ErrorBox error={error} />
        </Card>
        {!scan && (
          <Card title="How it works">
            <ol className="steps">
              <li><b>RT-DETR</b> finds every product facing and every empty slot.</li>
              <li>Each facing goes to the fine-tuned <b>ViT</b> SKU classifier.</li>
              <li>Low-confidence facings fall back to nearest-neighbour search over <b>CLIP/SigLIP</b> embeddings in pgvector, so new SKUs work without retraining.</li>
            </ol>
          </Card>
        )}
      </div>
      {scan && <ScanResult scan={scan} />}
    </div>
  );
}
