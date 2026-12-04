'use client';

import Link from 'next/link';

export default function HomePage() {
  const features = [
    {
      href: '/predict',
      icon: '⬡',
      title: 'Prédiction Unitaire',
      description: 'Saisir les caractéristiques d’une commande Olist et estimer immédiatement le risque de retard.',
      tag: 'Temps Réel',
      tagClass: 'badge-blue',
    },
    {
      href: '/batch',
      icon: '⊞',
      title: 'Analyse Batch CSV',
      description: 'Importer un fichier CSV de commandes et obtenir les prédictions et probabilités de retard.',
      tag: 'Batch',
      tagClass: 'badge-bulk',
    },
    {
      href: '/monitoring',
      icon: '◈',
      title: 'Monitoring & Drift',
      description: 'Suivre la latence API, le taux de retard prédit, l’état Kubernetes et les rapports Evidently.',
      tag: 'Observabilité',
      tagClass: 'badge-live',
    },
  ];

  return (
    <div style={{ maxWidth: 960, margin: '48px auto 0' }}>
      <div style={{ marginBottom: 64 }}>
        <div className="badge badge-blue" style={{ marginBottom: 20 }}>
          Plateforme MLOps • Olist E-Commerce
        </div>
        <h1 style={{ fontSize: 'clamp(36px, 5vw, 58px)', fontWeight: 800, letterSpacing: '-2px', lineHeight: 1.08, marginBottom: 20 }}>
          Prédire les Retards.<br />
          <span style={{ color: '#2d5be3' }}>Fiabiliser la Livraison.</span>
        </h1>
        <p style={{ fontSize: 15, color: 'var(--text-3)', maxWidth: 520, lineHeight: 1.7, marginBottom: 32 }}>
          Modèle entraîné sur 96 470 commandes Olist pour anticiper dès l’achat les risques de retard par rapport à la date promise.
        </p>
        <div style={{ display: 'flex', gap: 10 }}>
          <Link href="/predict" className="btn-primary" style={{ textDecoration: 'none' }}>Tester une commande</Link>
          <Link href="/monitoring" className="btn-secondary" style={{ textDecoration: 'none' }}>Voir le Monitoring</Link>
        </div>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 16 }}>
        {features.map(({ href, icon, title, description, tag, tagClass }) => (
          <Link key={href} href={href} style={{ textDecoration: 'none' }}>
            <div className="card" style={{ padding: 24, height: '100%' }}>
              <div style={{ fontSize: 22, marginBottom: 14 }}>{icon}</div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 10 }}>
                <h3 style={{ fontSize: 16, fontWeight: 700, color: 'var(--text-1)' }}>{title}</h3>
                <span className={`badge ${tagClass}`}>{tag}</span>
              </div>
              <p style={{ fontSize: 13, color: 'var(--text-3)', lineHeight: 1.65 }}>{description}</p>
            </div>
          </Link>
        ))}
      </div>
    </div>
  );
}
