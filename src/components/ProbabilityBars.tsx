import { percent } from '../math';

export function ProbabilityBars({ id, label, entries, format = percent }: {
  id: string;
  label: string;
  entries: { label: string; probability: number; detail?: string }[];
  format?: (probability: number) => string;
}) {
  return <ul id={id} className="bars" aria-label={label} hidden={entries.length === 0}>
    {entries.map(({ label, probability, detail }) => (
      <li key={label}>
        <div className="bar-label">
          <code>{label}</code>
          <span className="bar-value">{detail && <small>{detail} · </small>}{format(probability)}</span>
        </div>
        <div className="bar-track" aria-hidden="true">
          <div className="bar-fill" style={{ width: percent(probability) }} />
        </div>
      </li>
    ))}
  </ul>;
}
