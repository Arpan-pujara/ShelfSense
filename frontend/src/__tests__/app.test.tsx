import { render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { DetectionOverlay } from "../components/DetectionOverlay";
import { EvalPage } from "../pages/EvalPage";
import { pct } from "../hooks";

describe("pct", () => {
  it("formats rates and handles missing values", () => {
    expect(pct(0.9123)).toBe("91.2%");
    expect(pct(undefined)).toBe("—");
    expect(pct(Number.NaN)).toBe("—");
  });
});

describe("DetectionOverlay", () => {
  it("draws one rect per detection above the score threshold", () => {
    const dets = [
      { label: "product" as const, score: 0.9, x1: 0, y1: 0, x2: 10, y2: 10, sku: "A", sku_confidence: 0.8 },
      { label: "gap" as const, score: 0.3, x1: 10, y1: 0, x2: 20, y2: 10, sku: null, sku_confidence: null },
    ];
    const { container, rerender } = render(<DetectionOverlay src="x.jpg" width={20} height={10} detections={dets} />);
    expect(container.querySelectorAll("rect")).toHaveLength(2);
    rerender(<DetectionOverlay src="x.jpg" width={20} height={10} detections={dets} minScore={0.5} />);
    expect(container.querySelectorAll("rect")).toHaveLength(1);
  });
});

describe("EvalPage", () => {
  it("shows the latest detection run's metrics", async () => {
    const run = {
      id: 3, task: "detection", model_name: "rtdetr", model_version: "rtdetr-l@abc", dataset: "shelves",
      split: "test (held-out stores)", metrics: { map50: 0.912, recall: 0.887, precision: 0.9 },
      per_class: { gap: { ap50: 0.84, recall: 0.8 } }, curves: {}, notes: null, created_at: "2026-12-01T10:00:00Z",
    };
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify([run]), { status: 200 })));
    render(<MemoryRouter><EvalPage /></MemoryRouter>);
    await waitFor(() => expect(screen.getAllByText("91.2%").length).toBeGreaterThan(0));
    expect(screen.getAllByText("88.7%").length).toBeGreaterThan(0);
    expect(screen.getAllByText("rtdetr-l@abc").length).toBeGreaterThan(0);
  });
});
