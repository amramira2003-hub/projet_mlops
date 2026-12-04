'use client';

import { useState, useRef, DragEvent } from 'react';
import { predictBatch, BatchResponse } from '@/services/api';

export default function FileUploader() {
  const [file, setFile] = useState<File | null>(null);
  const [dragover, setDragover] = useState(false);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<BatchResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const handleFile = (f: File) => {
    if (!f.name.endsWith('.csv')) {
      setError('Veuillez déposer un fichier CSV.');
      return;
    }
    setFile(f);
    setError(null);
    setResult(null);
  };

  const onDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragover(false);
    const f = e.dataTransfer.files[0];
    if (f) handleFile(f);
  };

  const handleProcess = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      const res = await predictBatch(file);
      setResult(res);
    } catch (e: any) {
      setError(e.message || 'Échec du traitement');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 24, maxWidth: 1000, margin: '0 auto' }}>
      <div
        className={`drop-zone ${dragover ? 'dragover' : ''}`}
        onDrop={onDrop}
        onDragOver={(e) => { e.preventDefault(); setDragover(true); }}
        onDragLeave={() => setDragover(false)}
        onClick={() => inputRef.current?.click()}
      >
        <div className="drop-zone-icon">📤</div>
        <div style={{ fontSize: 15, fontWeight: 700, marginBottom: 6 }}>
          Glisser-déposer un fichier CSV Olist ici
        </div>
        <div style={{ fontSize: 12, color: 'var(--text-3)' }}>Format CSV • jusqu’à 200 Mo</div>
        <input
          ref={inputRef}
          type="file"
          accept=".csv"
          style={{ display: 'none' }}
          onChange={(e) => { const f = e.target.files?.[0]; if (f) handleFile(f); }}
        />
      </div>

      {file && (
        <div className="alert alert-info" style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          <span>📄</span>
          <span style={{ flex: 1 }}><strong>{file.name}</strong> — {(file.size / 1024).toFixed(1)} KB</span>
          <button className="btn-primary" onClick={handleProcess} disabled={loading}>
            {loading ? 'Traitement...' : 'Lancer la prédiction batch'}
          </button>
        </div>
      )}

      {error && <div className="alert alert-error">⚠ {error}</div>}

      {result && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 16 }}>
            <div className="stat-block">
              <div className="stat-value">{result.total}</div>
              <div className="stat-label">Commandes analysées</div>
            </div>
            <div className="stat-block">
              <div className="stat-value" style={{ color: 'var(--fraud)' }}>{result.delays_detected}</div>
              <div className="stat-label">Retards prédits</div>
            </div>
            <div className="stat-block">
              <div className="stat-value">{((result.delays_detected / Math.max(result.total, 1)) * 100).toFixed(1)}%</div>
              <div className="stat-label">Taux de retard prédit</div>
            </div>
          </div>

          {result.csv_url && (
            <a href={result.csv_url} download="delay_results.csv" className="btn-secondary" style={{ alignSelf: 'flex-start', textDecoration: 'none' }}>
              ⬇ Télécharger le CSV enrichi
            </a>
          )}
        </div>
      )}
    </div>
  );
}
