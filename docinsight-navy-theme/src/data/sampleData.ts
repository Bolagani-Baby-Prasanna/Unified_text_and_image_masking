import type { DocumentRecord } from "../types";

export const sampleDocuments: DocumentRecord[] = [
  {
    id: "DOC-1025",
    name: "invoice_sample.pdf",
    type: "Invoice",
    mimeType: "application/pdf",
    size: 248000,
    uploadedAt: new Date(Date.now() - 1000 * 60 * 35).toISOString(),
    status: "completed",
    pages: 2,
    extractedText:
      "INVOICE\\nInvoice Number: INV-1025\\nDate: 12/12/2026\\nCustomer: John Smith\\nBilling Address: 18 Lake View Road\\nDescription: Consulting services\\nSubtotal: ₹14,000\\nTax: ₹1,400\\nTotal Amount: ₹15,400\\nPayment Terms: Due within 15 days.",
    summary:
      "This sample invoice is addressed to John Smith and records consulting services. The invoice date is 12 December 2026 and the total payable amount is ₹15,400, including ₹1,400 tax. Payment is due within 15 days."
  },
  {
    id: "DOC-1024",
    name: "receipt_december.jpg",
    type: "Receipt",
    mimeType: "image/jpeg",
    size: 182000,
    uploadedAt: new Date(Date.now() - 1000 * 60 * 60 * 5).toISOString(),
    status: "completed",
    pages: 1,
    extractedText:
      "PAYMENT RECEIPT\\nReceipt No: RC-204\\nDate: 10/12/2026\\nPaid by: A. Kumar\\nAmount: ₹2,450\\nPayment Method: UPI",
    summary:
      "This sample receipt confirms a payment of ₹2,450 by A. Kumar on 10 December 2026 using UPI."
  },
  {
    id: "DOC-1023",
    name: "project_report.pdf",
    type: "Report",
    mimeType: "application/pdf",
    size: 524000,
    uploadedAt: new Date(Date.now() - 1000 * 60 * 60 * 24).toISOString(),
    status: "processing",
    pages: 5
  }
];
