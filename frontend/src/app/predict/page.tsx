import PredictionForm from '@/components/PredictionForm';

export default function PredictPage() {
  return (
    <div style={{ maxWidth: 1000, margin: '0 auto' }}>
      <div style={{ marginBottom: 32 }}>
        <h1 className="section-title">⬡ Analyser une commande</h1>
        <p className="section-subtitle">
          Renseignez les informations connues à l’achat pour estimer la probabilité de retard de livraison.
        </p>
      </div>
      <PredictionForm />
    </div>
  );
}
