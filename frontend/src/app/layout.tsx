import type { Metadata } from 'next';
import type { ReactNode } from 'react';
import '../styles/globals.css';
import Navbar from '../components/NavBar';
import AnimatedBackground from '../components/AnimatedBackground';

export const metadata: Metadata = {
  title: 'DelayGuard — Olist Delivery Delay MLOps',
  description: 'Prédiction des retards de livraison e-commerce Olist propulsée par MLflow, DVC, Evidently & Kubernetes.',
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="fr">
      <body>
        <AnimatedBackground />
        <div className="page-wrapper">
          <Navbar />
          <main className="main-content">{children}</main>
        </div>
      </body>
    </html>
  );
}
