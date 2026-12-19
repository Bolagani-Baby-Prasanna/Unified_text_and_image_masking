import type { DocumentStatus } from "../types";

export default function StatusBadge({ status }: { status: DocumentStatus }) {
  const label = status.charAt(0).toUpperCase() + status.slice(1);
  return <span className={`status-badge ${status}`}><i />{label}</span>;
}
