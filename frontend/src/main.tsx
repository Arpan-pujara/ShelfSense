import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import { Layout } from "./components/Layout";
import { CatalogPage } from "./pages/CatalogPage";
import { EvalPage } from "./pages/EvalPage";
import { ScansPage } from "./pages/ScansPage";
import { SearchPage } from "./pages/SearchPage";
import { ShelfPage } from "./pages/ShelfPage";
import "./styles.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<ShelfPage />} />
          <Route path="search" element={<SearchPage />} />
          <Route path="scans" element={<ScansPage />} />
          <Route path="evaluation" element={<EvalPage />} />
          <Route path="catalog" element={<CatalogPage />} />
        </Route>
      </Routes>
    </BrowserRouter>
  </StrictMode>,
);
