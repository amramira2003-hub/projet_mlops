import FileUploader from '@/components/FileUploader';

export default function BatchPage() {
  return (
    <div style={{ maxWidth: 1000, margin: '0 auto' }}>
      <div style={{ marginBottom: 32 }}>
        <h1 className="section-title">⊞ Analyse Batch CSV</h1>
        <p className="section-subtitle">
          Importez un fichier CSV contenant plusieurs commandes Olist pour obtenir les prédictions en lot.
        </p>
      </div>
      <FileUploader />
    </div>
  );
}
