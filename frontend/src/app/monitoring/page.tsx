'use client';

import { useState, useEffect, useCallback } from 'react';

const API_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

export default function MonitoringPage() {
  const [activeTab, setActiveTab] = useState<'overview' | 'report'>('overview');
  const [driftStatus, setDriftStatus] = useState<any>(null);
  const [modelMeta, setModelMeta] = useState<any>(null);
  const [health, setHealth] = useState<any>(null);
  const [metrics, setMetrics] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  const fetchAll = useCallback(async () => {
    try {
      const [dr, mr, hr, ms] = await Promise.allSettled([
        fetch(`${API_URL}/drift-status`).then((r) => r.json()),
        fetch(`${API_URL}/model-metadata`).then((r) => r.json()),
        fetch(`${API_URL}/health`).then((r) => r.json()),
        fetch(`${API_URL}/metrics-summary`).then((r) => r.json()),
      ]);
      if (dr.status === 'fulfilled') setDriftStatus(dr.value);
      if (mr.status === 'fulfilled') setModelMeta(mr.value);
      if (hr.status === 'fulfilled') setHealth(hr.value);
      if (ms.status === 'fulfilled') setMetrics(ms.value);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchAll();
    const id = setInterval(fetchAll, 30000);
    return () => clearInterval(id);
  }, [fetchAll]);

  const isDrift = driftStatus?.drift_detected ?? false;

  return (
    <div style={{ maxWidth: 1100, margin: '0 auto' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 24 }}>
        <div>
          <h1 className="section-title">◈ Monitoring MLOps</h1>
          <p className="section-subtitle" style={{ marginBottom: 0 }}>
            Performance du modèle, métriques API et détection de dérive Evidently AI.
          </p>
        </div>
        <button className="btn-secondary" onClick={fetchAll}>↻ Rafraîchir</button>
      </div>

      <div style={{ display: 'flex', gap: 8, marginBottom: 24 }}>
        <button className={activeTab === 'overview' ? 'btn-primary' : 'btn-secondary'} onClick={() => setActiveTab('overview')}>
          Métriques Live
        </button>
        <button className={activeTab === 'report' ? 'btn-primary' : 'btn-secondary'} onClick={() => setActiveTab('report')}>
          Rapport Evidently
        </button>
      </div>

      {activeTab === 'overview' && !loading && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 16 }}>
          <div className="stat-block">
            <div className="stat-value">{health?.model_loaded ? 'READY' : '503'}</div>
            <div className="stat-label">État API / Modèle</div>
          </div>
          <div className="stat-block">
            <div className="stat-value" style={{ fontSize: 20 }}>{modelMeta?.algorithm ?? '—'}</div>
            <div className="stat-label">Champion v{modelMeta?.version ?? '?'} (seuil {modelMeta?.threshold?.toFixed?.(3) ?? '—'})</div>
          </div>
          <div className="stat-block">
            <div className="stat-value">{((metrics?.delay_rate ?? 0) * 100).toFixed(1)}%</div>
            <div className="stat-label">Taux de retard prédit</div>
          </div>
          <div className="stat-block">
            <div className="stat-value" style={{ color: isDrift ? 'var(--fraud)' : 'var(--safe)' }}>
              {isDrift ? 'DRIFT' : 'STABLE'}
            </div>
            <div className="stat-label">Score dérive : {((metrics?.drift_score ?? 0) * 100).toFixed(1)}%</div>
          </div>
        </div>
      )}

      {activeTab === 'report' && (
        <div className="card" style={{ overflow: 'hidden' }}>
          <iframe src={`${API_URL}/drift-report`} width="100%" height={700} frameBorder="0" title="Evidently Drift Report" />
        </div>
      )}
    </div>
  );
}
