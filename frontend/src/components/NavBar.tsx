'use client';

import Link from 'next/link';
import { usePathname } from 'next/navigation';

export default function Navbar() {
  const pathname = usePathname();

  const links = [
    { href: '/predict', label: 'Prédiction' },
    { href: '/batch', label: 'Batch CSV' },
    { href: '/monitoring', label: 'Monitoring' },
  ];

  return (
    <nav className="navbar">
      <Link href="/" className="navbar-logo">
        <div className="navbar-logo-icon">📦</div>
        <span className="navbar-logo-text">
          Delay<span>Guard</span>
        </span>
      </Link>

      <div className="navbar-nav">
        {links.map(({ href, label }) => {
          const isActive = pathname === href || (href !== '/' && pathname.startsWith(href));
          return (
            <Link key={href} href={href} className={`nav-link ${isActive ? 'active' : ''}`}>
              {label}
            </Link>
          );
        })}
      </div>
    </nav>
  );
}
