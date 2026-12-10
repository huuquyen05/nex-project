import {
  FEATURE_SPECS,
  formatFeatureRange,
  type FeatureKey,
} from './features';

const GUIDE_DESCRIPTIONS: Record<FeatureKey, string> = {
  torsoLean: 'Angle between the torso line and a vertical guide.',
  shoulderTilt: 'Acute angle of the shoulder line versus horizontal.',
  frontality: 'Shoulder width divided by torso length; higher means more face-on.',
  hipDepth: 'Hip-midpoint height relative to the knee midpoint, in torso units.',
  kneeFlex: 'Average knee bend (hip–knee–ankle); 180° is a straight leg.',
  hipFlex: 'Average hip bend (shoulder–hip–knee); 180° is a straight hip.',
  stanceWidth: 'Ankle distance divided by shoulder width.',
  kneeSpread: 'Knee distance divided by shoulder width.',
  kneeAsym: 'Absolute difference between the left and right knee angles.',
  raisedWristLift: 'Vertical lift of the raised wrist above the shoulder midpoint.',
  raisedWristElbowGap: 'Vertical gap from the raised elbow to the raised wrist; positive means the wrist is above the elbow.',
  lowWristOffset: 'Vertical offset of the lower wrist from the hip midpoint.',
  wristGap: 'Vertical distance between the two wrists, in torso units.',
  raisedWristLateral: 'Horizontal distance from the shoulder midline to the raised wrist.',
};

function guideImagePath(key: FeatureKey): string {
  return `/feature-guide/${key}.jpg`;
}

function requireElement<T extends HTMLElement>(id: string): T {
  const element = document.getElementById(id);
  if (!element) throw new Error(`Missing #${id} in the page.`);
  return element as T;
}

export function setupFeatureTabs(): void {
  const tabList = requireElement<HTMLDivElement>('feature-tabs');
  const liveTab = requireElement<HTMLButtonElement>('feature-tab-live');
  const guideTab = requireElement<HTMLButtonElement>('feature-tab-guide');
  const livePanel = requireElement<HTMLElement>('feature-live');
  const guidePanel = requireElement<HTMLElement>('feature-guide-panel');
  const tabs = [liveTab, guideTab];
  const panels = [livePanel, guidePanel];

  const activate = (index: number): void => {
    tabs.forEach((tab, tabIndex) => {
      const selected = tabIndex === index;
      tab.classList.toggle('is-active', selected);
      tab.setAttribute('aria-selected', String(selected));
      tab.tabIndex = selected ? 0 : -1;
      panels[tabIndex].hidden = !selected;
    });
  };

  tabs.forEach((tab, index) => {
    tab.addEventListener('click', () => activate(index));
  });

  tabList.addEventListener('keydown', (event: KeyboardEvent) => {
    if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
    event.preventDefault();
    const current = tabs.findIndex((tab) => tab.getAttribute('aria-selected') === 'true');
    const direction = event.key === 'ArrowRight' ? 1 : -1;
    const next = (current + direction + tabs.length) % tabs.length;
    activate(next);
    tabs[next].focus();
  });

  activate(0);
}

export class FeatureGuide {
  private readonly grid = requireElement<HTMLDivElement>('feature-guide-grid');

  constructor() {
    for (const spec of FEATURE_SPECS) {
      const card = document.createElement('figure');
      card.className = 'feature-guide-card';

      const link = document.createElement('a');
      link.className = 'feature-guide-media';
      link.href = guideImagePath(spec.key);
      link.target = '_blank';
      link.rel = 'noopener';
      link.title = `Open the full ${spec.label} diagram`;

      const image = document.createElement('img');
      image.src = guideImagePath(spec.key);
      image.alt = `${spec.label} geometry diagram`;
      image.loading = 'eager';
      image.decoding = 'async';

      const caption = document.createElement('figcaption');
      caption.className = 'feature-guide-body';

      const title = document.createElement('h3');
      title.className = 'feature-guide-title';
      title.textContent = spec.label;

      const range = document.createElement('p');
      range.className = 'feature-guide-range';
      range.textContent = formatFeatureRange(spec);

      const description = document.createElement('p');
      description.className = 'feature-guide-description';
      description.textContent = GUIDE_DESCRIPTIONS[spec.key];

      link.append(image);
      caption.append(title, range, description);
      card.append(link, caption);
      this.grid.append(card);
    }
  }
}
