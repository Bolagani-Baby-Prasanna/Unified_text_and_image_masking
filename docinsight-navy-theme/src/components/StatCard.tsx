import type { LucideIcon } from "lucide-react";

export default function StatCard({ label, value, note, icon: Icon, tone }: {
  label: string; value: string | number; note: string; icon: LucideIcon; tone: string;
}) {
  return (
    <div className="stat-card">
      <div className={`stat-icon ${tone}`}><Icon size={19} /></div>
      <div className="stat-copy"><span>{label}</span><strong>{value}</strong><small>{note}</small></div>
    </div>
  );
}
