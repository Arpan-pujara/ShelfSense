import { useState } from "react";
import { api, mediaUrl } from "../api";
import { Card, Empty, ErrorBox, ImageDrop } from "../components/ui";
import { useAsync } from "../hooks";

const PAGE = 48;

export function CatalogPage() {
  const [q, setQ] = useState("");
  const [offset, setOffset] = useState(0);
  const list = useAsync(() => api.products({ q, limit: PAGE, offset }), [q, offset]);
  const [form, setForm] = useState({ sku: "", name: "", brand: "", category: "" });
  const [image, setImage] = useState<File | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const add = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!image) return;
    setBusy(true);
    setError(null);
    try {
      await api.createProduct({ ...form, image });
      setForm({ sku: "", name: "", brand: "", category: "" });
      list.reload();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const remove = async (id: number) => {
    if (!confirm("Delete this product and its embeddings?")) return;
    try {
      await api.deleteProduct(id);
      list.reload();
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const total = list.data?.total ?? 0;
  return (
    <div className="page">
      <h1>Catalog</h1>
      <div className="grid-2">
        <Card title="Add product">
          <form className="stack" onSubmit={add}>
            <ImageDrop onFile={setImage} label="Packshot image" />
            <div className="row">
              <input required placeholder="SKU" value={form.sku} onChange={(e) => setForm({ ...form, sku: e.target.value })} />
              <input required placeholder="Name" value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} />
            </div>
            <div className="row">
              <input placeholder="Brand" value={form.brand} onChange={(e) => setForm({ ...form, brand: e.target.value })} />
              <input placeholder="Category" value={form.category} onChange={(e) => setForm({ ...form, category: e.target.value })} />
              <button className="primary" disabled={!image || busy}>{busy ? "Indexing…" : "Add & index"}</button>
            </div>
          </form>
          <p className="muted small">Bulk load with <code>python -m shelfsense_ml.build_index</code>. Set your API key under Evaluation → Settings if the API requires one.</p>
          <ErrorBox error={error} />
        </Card>
        <Card title={`Products · ${total}`} actions={<input placeholder="Search name or SKU" value={q} onChange={(e) => { setQ(e.target.value); setOffset(0); }} />}>
          <ErrorBox error={list.error} />
          {list.data && list.data.items.length === 0 && <Empty>No products.</Empty>}
          <div className="results compact">
            {list.data?.items.map((p) => (
              <figure key={p.id}>
                {p.image_url && <img src={mediaUrl(p.image_url)} alt={p.name} loading="lazy" />}
                <figcaption>
                  <b>{p.name}</b>
                  <span className="mono small">{p.sku}</span>
                  <span className="small muted">{[p.brand, p.category].filter(Boolean).join(" · ")}</span>
                  <button className="link danger" onClick={() => remove(p.id)}>Delete</button>
                </figcaption>
              </figure>
            ))}
          </div>
          {total > PAGE && (
            <div className="row pager">
              <button disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>Previous</button>
              <span className="muted small">{offset + 1}–{Math.min(offset + PAGE, total)} of {total}</span>
              <button disabled={offset + PAGE >= total} onClick={() => setOffset(offset + PAGE)}>Next</button>
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}
