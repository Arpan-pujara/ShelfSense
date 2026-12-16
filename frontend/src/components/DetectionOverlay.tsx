import { useState } from "react";
import type { Detection } from "../api";

interface Props {
  src: string;
  width: number;
  height: number;
  detections: Detection[];
  minScore?: number;
}

/** Shelf image with detection boxes drawn in image coordinates (SVG viewBox keeps them aligned at any size). */
export function DetectionOverlay({ src, width, height, detections, minScore = 0 }: Props) {
  const [hover, setHover] = useState<number | null>(null);
  const shown = detections.map((d, i) => ({ d, i })).filter(({ d }) => d.score >= minScore);
  const stroke = Math.max(2, width / 400);
  const h = hover !== null ? detections[hover] : null;
  return (
    <div className="overlay">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Shelf detections">
        <image href={src} width={width} height={height} />
        {shown.map(({ d, i }) => (
          <rect
            key={i}
            x={d.x1}
            y={d.y1}
            width={d.x2 - d.x1}
            height={d.y2 - d.y1}
            className={`box ${d.label} ${hover === i ? "hot" : ""} ${d.label === "product" && !d.sku ? "unknown" : ""}`}
            strokeWidth={stroke}
            onMouseEnter={() => setHover(i)}
            onMouseLeave={() => setHover(null)}
          />
        ))}
      </svg>
      <div className="overlay-info">
        {h ? (
          <>
            <b>{h.label === "gap" ? "Out-of-stock gap" : h.sku ?? "Unrecognised product"}</b>
            <span>det {(h.score * 100).toFixed(0)}%</span>
            {h.sku_confidence !== null && <span>sku {(h.sku_confidence * 100).toFixed(0)}%</span>}
          </>
        ) : (
          <span className="muted">Hover a box for details</span>
        )}
      </div>
    </div>
  );
}
