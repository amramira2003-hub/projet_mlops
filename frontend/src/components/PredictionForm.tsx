'use client';

import { useState } from 'react';
import { predictOrder, PredictRequest } from '@/services/api';
import StatusCard from './StatusCard';

const BR_STATES = [
  'SP', 'RJ', 'MG', 'RS', 'PR', 'SC', 'BA', 'DF', 'ES', 'GO',
  'PE', 'CE', 'PA', 'MT', 'MA', 'MS', 'PB', 'PI', 'RN', 'AL',
  'SE', 'TO', 'RO', 'AM', 'AP', 'AC', 'RR',
];

const CATEGORIES = [
  'bed_bath_table', 'health_beauty', 'sports_leisure', 'furniture_decor',
  'computers_accessories', 'housewares', 'watches_gifts', 'telephony',
  'garden_tools', 'auto', 'toys', 'cool_stuff', 'perfumery', 'baby',
  'electronics', 'stationery', 'fashion_bags_accessories', 'pet_shop',
  'office_furniture', 'unknown',
];

function NumberInput({ label, value, onChange, step = 1, decimals = 0 }: {
  label: string; value: number; onChange: (v: number) => void; step?: number; decimals?: number;
}) {
  return (
    <div className="form-group">
      <label className="form-label">{label}</label>
      <div className="number-input-wrapper">
        <button className="number-btn" onClick={() => onChange(parseFloat((value - step).toFixed(decimals + 1)))}>−</button>
        <input
          type="number"
          value={decimals > 0 ? value.toFixed(decimals) : String(value)}
          onChange={(e) => onChange(parseFloat(e.target.value) || 0)}
          step={step}
        />
        <button className="number-btn" onClick={() => onChange(parseFloat((value + step).toFixed(decimals + 1)))}>+</button>
      </div>
    </div>
  );
}

export default function PredictionForm() {
  const [form, setForm] = useState<PredictRequest>({
    order_purchase_timestamp: '2018-03-15 14:30:00',
    customer_state: 'RJ',
    seller_state: 'SP',
    product_category: 'bed_bath_table',
    distance_km: 360,
    promised_days: 12,
    seller_margin_days: 4,
    n_items: 1,
    n_sellers: 1,
    price_sum: 120,
    freight_sum: 18.5,
    weight_g: 1200,
    volume_cm3: 8000,
  });

  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<{ isDelayed: boolean; probability?: number; threshold?: number } | null>(null);
  const [error, setError] = useState<string | null>(null);

  const set = (key: keyof PredictRequest, val: any) => setForm((prev) => ({ ...prev, [key]: val }));

  const handleSubmit = async () => {
    setLoading(true);
    setResult(null);
    setError(null);
    try {
      const res = await predictOrder(form);
      setResult({ isDelayed: res.is_delayed, probability: res.probability, threshold: res.threshold });
    } catch (e: any) {
      setError(e.message || 'Erreur inconnue');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="card" style={{ padding: '32px', maxWidth: 900, margin: '0 auto' }}>
      <div className="form-grid">
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div className="form-group">
            <label className="form-label">État du client</label>
            <select className="form-select" value={form.customer_state} onChange={(e) => set('customer_state', e.target.value)}>
              {BR_STATES.map((s) => <option key={s} value={s}>{s}</option>)}
            </select>
          </div>
          <div className="form-group">
            <label className="form-label">État du vendeur</label>
            <select className="form-select" value={form.seller_state} onChange={(e) => set('seller_state', e.target.value)}>
              {BR_STATES.map((s) => <option key={s} value={s}>{s}</option>)}
            </select>
          </div>
          <div className="form-group">
            <label className="form-label">Catégorie produit</label>
            <select className="form-select" value={form.product_category} onChange={(e) => set('product_category', e.target.value)}>
              {CATEGORIES.map((c) => <option key={c} value={c}>{c}</option>)}
            </select>
          </div>
          <NumberInput label="Distance (km)" value={form.distance_km} onChange={(v) => set('distance_km', Math.max(0, v))} step={50} decimals={1} />
          <NumberInput label="Délai promis (jours)" value={form.promised_days} onChange={(v) => set('promised_days', Math.max(1, v))} step={1} decimals={1} />
          <NumberInput label="Marge vendeur (jours)" value={form.seller_margin_days} onChange={(v) => set('seller_margin_days', Math.max(0, v))} step={1} decimals={1} />
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div className="form-group">
            <label className="form-label">Date & heure d’achat</label>
            <input
              className="form-input"
              type="text"
              value={form.order_purchase_timestamp}
              onChange={(e) => set('order_purchase_timestamp', e.target.value)}
            />
          </div>
          <NumberInput label="Nombre d’articles" value={form.n_items} onChange={(v) => set('n_items', Math.max(1, Math.round(v)))} step={1} />
          <NumberInput label="Nombre de vendeurs" value={form.n_sellers} onChange={(v) => set('n_sellers', Math.max(1, Math.round(v)))} step={1} />
          <NumberInput label="Prix total (R$)" value={form.price_sum} onChange={(v) => set('price_sum', Math.max(0, v))} step={10} decimals={2} />
          <NumberInput label="Frais de port (R$)" value={form.freight_sum} onChange={(v) => set('freight_sum', Math.max(0, v))} step={5} decimals={2} />
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12 }}>
            <NumberInput label="Poids (g)" value={form.weight_g} onChange={(v) => set('weight_g', Math.max(0, v))} step={100} />
            <NumberInput label="Volume (cm³)" value={form.volume_cm3} onChange={(v) => set('volume_cm3', Math.max(0, v))} step={500} />
          </div>
        </div>
      </div>

      <div style={{ marginTop: 28 }}>
        <button className="btn-primary" onClick={handleSubmit} disabled={loading}>
          {loading ? <span className="spinner" /> : null}
          {loading ? 'Analyse en cours...' : 'Prédire le risque de retard'}
        </button>
      </div>

      {error && <div className="alert alert-error" style={{ marginTop: 24 }}>⚠ {error}</div>}
      {result && (
        <div style={{ marginTop: 24 }}>
          <StatusCard isDelayed={result.isDelayed} probability={result.probability} threshold={result.threshold} />
        </div>
      )}
    </div>
  );
}
