import type { ReactNode } from 'react';

export function SiteHeader({ children, home = './', skipLabel = 'Skip to the lesson', navLabel = 'Course navigation' }: {
  children: ReactNode;
  home?: string;
  skipLabel?: string;
  navLabel?: string;
}) {
  return <>
    <a className="skip" href="#main">{skipLabel}</a>
    <header className="site-header">
      <div className="wrap topbar">
        <a className="wordmark" href={home} aria-label="Signal Bay home">
          <span className="mark" aria-hidden="true">✦</span> Signal Bay
        </a>
        <nav aria-label={navLabel}>{children}</nav>
      </div>
    </header>
  </>;
}
