'use client';

interface StatusCardProps {
  isDelayed: boolean;
  probability?: number;
  threshold?: number;
}

export default function StatusCard({ isDelayed, probability, threshold }: StatusCardProps) {
  return (
    <div className={`result-card ${isDelayed ? 'fraud' : 'safe'}`}>
      <span className="result-icon">{isDelayed ? '⏰' : '✅'}</span>
      <div className={`result-title ${isDelayed ? 'fraud' : 'safe'}`}>
        {isDelayed ? 'Risque de Retard Détecté' : 'Livraison Prévue à l’Heure'}
      </div>
      {probability !== undefined && (
        <div style={{ marginTop: 12 }}>
          <div style={{ fontSize: 11, textTransform: 'uppercase', letterSpacing: '0.1em', color: 'var(--text-3)', marginBottom: 8 }}>
            Probabilité de retard {threshold !== undefined ? `(seuil ${(threshold * 100).toFixed(1)}%)` : ''}
          </div>
          <div style={{ position: 'relative', height: 6, background: 'rgba(0,0,0,0.08)', borderRadius: 3, overflow: 'hidden' }}>
            <div
              style={{
                position: 'absolute', left: 0, top: 0, height: '100%',
                width: `${(probability * 100).toFixed(1)}%`,
                background: isDelayed ? 'linear-gradient(90deg, #c0392b, #e67e22)' : 'linear-gradient(90deg, #1e7e4e, #27ae60)',
                borderRadius: 3,
              }}
            />
          </div>
          <div style={{ fontSize: 22, fontWeight: 800, marginTop: 8, color: isDelayed ? 'var(--fraud)' : 'var(--safe)' }}>
            {(probability * 100).toFixed(1)}%
          </div>
        </div>
      )}
      <p className="result-message">
        {isDelayed
          ? 'Cette commande présente un risque élevé de dépassement de la date promise.'
          : 'Les délais logistiques semblent compatibles avec la date estimée.'}
      </p>
    </div>
  );
}
