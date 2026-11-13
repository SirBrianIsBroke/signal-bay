import { StrictMode, useLayoutEffect, type ReactNode } from 'react';
import { createRoot } from 'react-dom/client';
import './styles.css';

function Page({ children }: { children: ReactNode }) {
  useLayoutEffect(() => {
    // An incoming hash can be resolved only once React has mounted the page.
    document.getElementById(location.hash.slice(1))?.scrollIntoView({ behavior: 'instant' });
  }, []);
  return children;
}

export function mount(page: ReactNode) {
  const root = document.getElementById('root');
  if (!root) throw new Error('Missing Signal Bay root.');
  createRoot(root).render(<StrictMode><Page>{page}</Page></StrictMode>);
}
