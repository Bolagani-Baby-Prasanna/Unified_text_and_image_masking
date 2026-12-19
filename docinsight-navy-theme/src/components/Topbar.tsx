import { Bell, CircleHelp, Search } from "lucide-react";

export default function Topbar() {
  return (
    <header className="topbar">
      <div className="breadcrumb"><span>Workspace</span><b>/</b><strong>Document intelligence</strong></div>
      <div className="topbar-actions">
        <div className="search-box"><Search size={16} /><input aria-label="Search" placeholder="Search documents..." /></div>
        <button className="icon-button" aria-label="Help"><CircleHelp size={18} /></button>
        <button className="icon-button notification" aria-label="Notifications"><Bell size={18} /><i /></button>
        <div className="top-avatar">DP</div>
      </div>
    </header>
  );
}
