/**
 * Feature definitions live here so the extraction code only describes geometry.
 *
 * Target windows are calibrated from the stable section of the reference clip
 * (4.4–6.4s), then widened slightly for body/camera variation.
 */
export const FEATURE_KEYS = [
  'torsoLean',
  'shoulderTilt',
  'frontality',
  'hipDepth',
  'kneeFlex',
  'hipFlex',
  'stanceWidth',
  'kneeSpread',
  'kneeAsym',
  'raisedWristLift',
  'raisedWristElbowGap',
  'lowWristOffset',
  'wristGap',
  'raisedWristLateral',
] as const;

export type FeatureKey = (typeof FEATURE_KEYS)[number];

export type FeatureUnit = '' | '°' | '×' | 'TU';

export interface FeatureSpec {
  key: FeatureKey;
  label: string;
  min: number;
  max: number;
  decimals: number;
  unit: FeatureUnit;
  signed?: boolean;
}

export const FEATURE_SPECS: readonly FeatureSpec[] = [
  { key: 'torsoLean', label: 'Torso lean', min: 0, max: 15, decimals: 1, unit: '°' },
  { key: 'shoulderTilt', label: 'Shoulder tilt', min: 0, max: 15, decimals: 1, unit: '°' },
  { key: 'frontality', label: 'Frontality', min: 0.55, max: 1.15, decimals: 2, unit: '×' },
  {
    key: 'hipDepth',
    label: 'Hip depth',
    min: -0.45,
    max: 0.3,
    decimals: 2,
    unit: 'TU',
    signed: true,
  },
  { key: 'kneeFlex', label: 'Knee flexion', min: 65, max: 120, decimals: 0, unit: '°' },
  { key: 'hipFlex', label: 'Hip flexion', min: 65, max: 125, decimals: 0, unit: '°' },
  { key: 'stanceWidth', label: 'Stance width', min: 1.45, max: 2.6, decimals: 2, unit: '×' },
  { key: 'kneeSpread', label: 'Knee spread', min: 1.45, max: 2.6, decimals: 2, unit: '×' },
  { key: 'kneeAsym', label: 'Knee asymmetry', min: 0, max: 20, decimals: 1, unit: '°' },
  { key: 'raisedWristLift', label: 'Raised wrist lift', min: -0.15, max: 0.9, decimals: 2, unit: 'TU', signed: true },
  {
    key: 'raisedWristElbowGap',
    label: 'Raised wrist–elbow gap',
    min: 0,
    max: 0.5,
    decimals: 2,
    unit: 'TU',
    signed: true,
  },
  {
    key: 'lowWristOffset',
    label: 'Low wrist offset',
    min: -0.9,
    max: 0,
    decimals: 2,
    unit: 'TU',
    signed: true,
  },
  { key: 'wristGap', label: 'Wrist height gap', min: 0.25, max: 1.2, decimals: 2, unit: 'TU' },
  {
    key: 'raisedWristLateral',
    label: 'Raised wrist lateral',
    min: 0.35,
    max: 1.1,
    decimals: 2,
    unit: '×',
  },
];

/** Feature-visibility threshold used by full-body and raised-side checks. */
export const FEATURE_MATCH = { minVisibility: 0.35 } as const;
