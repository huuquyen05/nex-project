import {
  FEATURE_SPECS,
  formatFeatureRange,
  formatFeatureValue,
  isFeatureInRange,
  type FeatureResult,
  type FeatureSpec,
} from './features';

interface FeatureRow {
  spec: FeatureSpec;
  root: HTMLDivElement;
  value: HTMLSpanElement;
}

function byId<T extends HTMLElement>(id: string): T {
  const element = document.getElementById(id);
  if (!element) throw new Error(`Missing #${id} in the page.`);
  return element as T;
}

export class FeaturePanel {
  private readonly panel = byId<HTMLElement>('feature-panel');
  private readonly list = byId<HTMLDivElement>('feature-list');
  private readonly status = byId<HTMLSpanElement>('feature-status');
  private readonly rows: FeatureRow[] = [];

  constructor() {
    for (const spec of FEATURE_SPECS) {
      const root = document.createElement('div');
      root.className = 'feature-row';
      root.title = `${spec.label}: ${formatFeatureRange(spec)}`;

      const label = document.createElement('span');
      label.className = 'feature-label';
      label.textContent = spec.label;

      const value = document.createElement('span');
      value.className = 'feature-value';
      value.textContent = '—';

      const target = document.createElement('span');
      target.className = 'feature-target';
      target.textContent = formatFeatureRange(spec);

      const dot = document.createElement('span');
      dot.className = 'feature-dot';
      dot.setAttribute('aria-hidden', 'true');

      root.append(label, value, target, dot);
      this.list.append(root);
      this.rows.push({ spec, root, value });
    }

    this.update(null);
  }

  update(result: FeatureResult | null): void {
    const matched = result?.matched ?? false;
    const count = result?.inRangeCount ?? 0;
    this.panel.classList.toggle('is-matched', matched);

    if (!result) {
      this.setStatus('NO POSE', '');
    } else if (!result.fullBody) {
      this.setStatus('SHOW FULL BODY', 'is-warning');
    } else if (matched) {
      this.setStatus('POSE MATCH', 'is-match');
    } else {
      this.setStatus(`${count} / ${FEATURE_SPECS.length} IN RANGE`, 'is-tracking');
    }

    for (const row of this.rows) {
      const value = result?.values[row.spec.key] ?? Number.NaN;
      const pass = result ? isFeatureInRange(row.spec, value) : false;

      row.value.textContent = result ? formatFeatureValue(row.spec, value) : '—';
      row.root.classList.toggle('is-pass', pass);
      row.root.classList.toggle('is-fail', Boolean(result) && !pass);
    }
  }

  private setStatus(text: string, modifier: string): void {
    this.status.textContent = text;
    this.status.className = `feature-status ${modifier}`.trim();
  }
}
