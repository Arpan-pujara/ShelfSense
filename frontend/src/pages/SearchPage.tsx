import { useState } from "react";
import { api, mediaUrl, type SearchResponse } from "../api";
import { Card, Empty, ErrorBox, ImageDrop } from "../components/ui";
import { pct } from "../hooks";

export function SearchPage() {
  const [res, setRes] = useState<SearchResponse | null>(null);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const go = async (p: Promise<SearchResponse>) => {
    setBusy(true);
    setError(null);
    try {
      setRes(await p);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="page">
      <h1>Product search</h1>
      <p className="lede">Find catalog products from a photo (or a text description) using image embeddings in pgvector.</p>
      <div className="grid-2">
        <Card title="Search by image">
          <ImageDrop onFile={(f) => go(api.searchImage(f))} label="Drop a product photo" />
        </Card>
        <Card title="Search by text">
          <form className="row" onSubmit={(e) => { e.preventDefault(); if (text.trim()) go(api.searchText(text.trim())); }}>
            <input placeholder="e.g. green tea bottle" value={text} onChange={(e) => setText(e.target.value)} />
            <button className="primary" disabled={busy || !text.trim()}>Search</button>
          </form>
          <p className="muted small">Text search needs a CLIP/SigLIP embedder; stub mode returns arbitrary order.</p>
        </Card>
      </div>
      <ErrorBox error={error} />
      {res && (
        <Card title={`Results · ${res.results.length}`} actions={<span className="muted small">{res.model} · {res.latency_ms.toFixed(0)} ms</span>}>
          {res.results.length === 0 ? (
            <Empty>No products indexed yet.</Empty>
          ) : (
            <div className="results">
              {res.results.map((h, i) => (
                <figure key={h.product.id} className={i === 0 ? "top" : ""}>
                  {h.product.image_url && <img src={mediaUrl(h.product.image_url)} alt={h.product.name} loading="lazy" />}
                  <figcaption>
                    <b>{h.product.name}</b>
                    <span className="mono small">{h.product.sku}</span>
                    <span className="small">sim {h.similarity.toFixed(3)}{h.classifier_prob !== null && ` · clf ${pct(h.classifier_prob, 0)}`}</span>
                  </figcaption>
                </figure>
              ))}
            </div>
          )}
        </Card>
      )}
    </div>
  );
}
