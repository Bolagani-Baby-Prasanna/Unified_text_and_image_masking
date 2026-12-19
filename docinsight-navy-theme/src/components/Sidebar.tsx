import { NavLink } from "react-router-dom";
import {
  BrainCircuit, ChevronLeft, FileSearch, FileText, FolderOpen, LayoutDashboard,
  MessageCircleQuestion, NotebookText, Settings2, UploadCloud
} from "lucide-react";

const links = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard, end: true },
  { to: "/upload", label: "Upload document", icon: UploadCloud },
  { to: "/analysis", label: "Document analysis", icon: FileText },
  { to: "/preview", label: "Document Preview", icon: FileSearch },
  { to: "/summary", label: "AI summary", icon: NotebookText },
  { to: "/questions", label: "Ask questions", icon: MessageCircleQuestion },
  { to: "/library", label: "Document library", icon: FolderOpen },
];

export default function Sidebar() {
  return (
    <aside className="sidebar">
      <div className="brand">
        <div className="brand-mark"><BrainCircuit size={21} /></div>
        <div><strong>DocInsight <span>AI</span></strong><small>Document intelligence</small></div>
      </div>
      <div className="workspace-label">WORKSPACE</div>
      <nav className="nav-list">
        {links.map(({ to, label, icon: Icon, end }) => (
          <NavLink key={to} to={to} end={end} className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}>
            <Icon size={18} strokeWidth={1.9} />
            <span>{label}</span>
          </NavLink>
        ))}
      </nav>
      <div className="sidebar-bottom">
        <div className="user-card">
          <div className="avatar">DP</div>
          <div className="user-meta"><strong>Project workspace</strong><small>Demo environment</small></div>
          <Settings2 size={17} className="muted-icon" />
        </div>
      </div>
      <div className="sidebar-collapse"><ChevronLeft size={15} /> <span>DocInsight AI · Demo</span></div>
    </aside>
  );
}
