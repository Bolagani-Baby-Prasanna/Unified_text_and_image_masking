import type { DocumentStatus } from "../types";

export default function StatusBadge({ status }: { status: DocumentStatus }) {
  return <span className={`status-badge ${status.toLowerCase()}`}><i />{status}</span>;
}
