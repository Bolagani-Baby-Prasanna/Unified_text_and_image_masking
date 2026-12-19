import { Navigate, Route, Routes, useLocation } from "react-router-dom";
import Sidebar from "./components/Sidebar";
import Topbar from "./components/Topbar";
import Dashboard from "./pages/Dashboard";
import Upload from "./pages/Upload";
import Analysis from "./pages/Analysis";
import Summary from "./pages/Summary";
import Questions from "./pages/Questions";
import Library from "./pages/Library";
import DocumentPreview from "./pages/DocumentPreview";

export default function App() {
  const location = useLocation();
  return <div className="app-shell"><Sidebar /><div className="main-shell"><Topbar /><main className="page-content" key={location.pathname}><Routes>
    <Route path="/" element={<Dashboard />} />
    <Route path="/upload" element={<Upload />} />
    <Route path="/analysis" element={<Analysis />} />
    <Route path="/summary" element={<Summary />} />
    <Route path="/questions" element={<Questions />} />
    <Route path="/library" element={<Library />} />
    <Route path="/preview" element={<DocumentPreview />} />
    <Route path="*" element={<Navigate to="/" replace />} />
  </Routes></main><footer className="app-footer"><span>© 2026 DocInsight AI</span><span>Multimodal Document Understanding <i /> Demonstration frontend</span></footer></div></div>;
}
