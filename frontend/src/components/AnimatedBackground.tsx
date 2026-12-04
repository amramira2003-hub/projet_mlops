'use client';

import { useEffect, useRef } from 'react';

export default function AnimatedBackground() {
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    container.innerHTML = '';

    const lines = [
      { left: 5, height: 25, delay: 0, duration: 7 },
      { left: 14, height: 55, delay: 0.8, duration: 11 },
      { left: 23, height: 65, delay: 0.3, duration: 13 },
      { left: 32, height: 30, delay: 4, duration: 7.5 },
      { left: 41, height: 50, delay: 2.8, duration: 9.5 },
      { left: 50, height: 60, delay: 3.5, duration: 12 },
      { left: 58, height: 45, delay: 0.2, duration: 10 },
      { left: 67, height: 35, delay: 4.2, duration: 9 },
      { left: 76, height: 62, delay: 3.8, duration: 15 },
      { left: 85, height: 50, delay: 2, duration: 10 },
    ];

    lines.forEach((line) => {
      const el = document.createElement('div');
      el.className = 'rain-line';
      el.style.cssText = `left:${line.left}%;height:${line.height}vh;animation-delay:${line.delay}s;animation-duration:${line.duration}s;`;
      container.appendChild(el);
    });
  }, []);

  return (
    <div className="app-bg">
      <div className="rain-container" ref={containerRef} />
    </div>
  );
}
