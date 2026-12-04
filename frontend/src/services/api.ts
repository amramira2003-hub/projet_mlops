const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

export interface PredictRequest {
  order_purchase_timestamp: string;
  customer_state: string;
  seller_state: string;
  product_category: string;
  distance_km: number;
  promised_days: number;
  seller_margin_days: number;
  n_items: number;
  n_sellers: number;
  price_sum: number;
  freight_sum: number;
  weight_g: number;
  volume_cm3: number;
}

export interface PredictionResponse {
  is_delayed: boolean;
  probability?: number;
  threshold?: number;
}

export interface BatchResponse {
  total: number;
  delays_detected: number;
  results?: Array<{
    index: number;
    is_delayed: boolean;
    probability?: number;
  }>;
  csv_url?: string;
}

export async function predictOrder(data: PredictRequest): Promise<PredictionResponse> {
  const response = await fetch(`${API_BASE_URL}/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  });

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(`Prediction failed: ${errorText}`);
  }

  const result = await response.json();
  return {
    is_delayed: result.predictions[0] === 1,
    probability: result.probabilities ? result.probabilities[0] : undefined,
    threshold: result.threshold,
  };
}

export async function predictBatch(file: File): Promise<BatchResponse> {
  const formData = new FormData();
  formData.append('file', file);

  const response = await fetch(`${API_BASE_URL}/predictCSV`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(`CSV prediction failed: ${errorText}`);
  }

  const blob = await response.blob();
  const text = await blob.text();
  const lines = text.trim().split('\n');
  const headers = lines[0].split(',');
  const predictIndex = headers.findIndex((h) => h.trim() === 'predict');
  const probaIndex = headers.findIndex((h) => h.trim() === 'delay_probability');

  let delays = 0;
  const results: Array<{ index: number; is_delayed: boolean; probability?: number }> = [];

  lines.slice(1).forEach((line, i) => {
    const values = line.split(',');
    const prediction = parseInt(values[predictIndex], 10) === 1;
    const probability = probaIndex >= 0 ? parseFloat(values[probaIndex]) : undefined;
    if (prediction) delays++;
    results.push({ index: i + 1, is_delayed: prediction, probability });
  });

  const csvBlob = new Blob([text], { type: 'text/csv' });
  const csv_url = URL.createObjectURL(csvBlob);

  return {
    total: lines.length - 1,
    delays_detected: delays,
    results,
    csv_url,
  };
}

export async function checkHealth() {
  const response = await fetch(`${API_BASE_URL}/health`);
  return response.json();
}

export async function getModelInfo() {
  const response = await fetch(`${API_BASE_URL}/model-info`);
  return response.json();
}
