import { useState } from "react";
import { uploadPdf } from "../api";
import { ProviderMode } from "../types";

interface UploadModalProps {
  isOpen: boolean;
  provider: ProviderMode;
  onClose: () => void;
}

export function UploadModal({ isOpen, provider, onClose }: UploadModalProps) {
  const [adminKey, setAdminKey] = useState("");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [status, setStatus] = useState("");
  const [isUploading, setIsUploading] = useState(false);

  if (!isOpen) return null;

  async function handleUpload() {
    if (!selectedFile) {
      setStatus("Please choose a PDF file first.");
      return;
    }

    setIsUploading(true);
    setStatus("Running Multimodal PDF OCR & indexing into Pinecone...");

    try {
      const result = await uploadPdf(selectedFile, adminKey, provider);
      setStatus(`Indexed ${result.file}: ${result.chunks} chunks.`);
    } catch (error) {
      const message = error instanceof Error ? error.message : "Upload failed";
      setStatus(`Error: ${message}`);
    } finally {
      setIsUploading(false);
    }
  }

  return (
    <div className="modal">
      <div className="modal-card">
        <div className="modal-head">
          <h2>Upload PDF Document</h2>
          <button type="button" onClick={onClose}>
            ×
          </button>
        </div>
        <p className="muted">
          PDF files only (.pdf). Unstructured + OCR extracts text, tables, and
          images, summarizes them, and indexes into Pinecone + BM25.
        </p>

        <input
          type="password"
          placeholder="Admin API key"
          value={adminKey}
          onChange={(e) => setAdminKey(e.target.value)}
        />

        <input
          type="file"
          accept=".pdf,application/pdf"
          onChange={(e) => setSelectedFile(e.target.files?.[0] || null)}
        />

        <button
          type="button"
          className="send-btn full"
          disabled={isUploading}
          onClick={handleUpload}
        >
          {isUploading ? "Indexing PDF..." : "Index PDF Document"}
        </button>

        {status && <div className="upload-status">{status}</div>}
      </div>
    </div>
  );
}
