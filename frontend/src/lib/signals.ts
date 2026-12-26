/** Physiological signals: labels, units and the validator's accepted ranges. */

export type SignalKey =
  | "heart_rate"
  | "oxygen_saturation"
  | "temperature"
  | "systolic_bp"
  | "diastolic_bp"
  | "respiratory_rate"
  | "wbc_count"
  | "lactate"
  | "mean_arterial_pressure";

export type SignalMeta = {
  key: SignalKey;
  label: string;
  short: string;
  unit: string;
  /** Range accepted by the backend validator (values outside are rejected as invalid). */
  min: number;
  max: number;
  step: number;
  kind: "vital" | "lab";
};

// Ranges mirror sepsis_synth.config.DEFAULT_VALID_RANGES.
export const SIGNALS: SignalMeta[] = [
  { key: "heart_rate", label: "Heart rate", short: "HR", unit: "beats/min", min: 20, max: 250, step: 1, kind: "vital" },
  { key: "respiratory_rate", label: "Respiratory rate", short: "RR", unit: "breaths/min", min: 4, max: 60, step: 1, kind: "vital" },
  { key: "temperature", label: "Temperature", short: "Temp", unit: "°C", min: 30, max: 43, step: 0.1, kind: "vital" },
  { key: "oxygen_saturation", label: "Oxygen saturation", short: "SpO₂", unit: "%", min: 50, max: 100, step: 1, kind: "vital" },
  { key: "systolic_bp", label: "Systolic BP", short: "SBP", unit: "mmHg", min: 50, max: 250, step: 1, kind: "vital" },
  { key: "diastolic_bp", label: "Diastolic BP", short: "DBP", unit: "mmHg", min: 20, max: 150, step: 1, kind: "vital" },
  { key: "mean_arterial_pressure", label: "Mean arterial pressure", short: "MAP", unit: "mmHg", min: 30, max: 200, step: 1, kind: "vital" },
  { key: "wbc_count", label: "White cell count", short: "WBC", unit: "×10⁹/L", min: 0.1, max: 100, step: 0.1, kind: "lab" },
  { key: "lactate", label: "Lactate", short: "Lac", unit: "mmol/L", min: 0.1, max: 20, step: 0.1, kind: "lab" },
];

export const SIGNAL_BY_KEY = Object.fromEntries(SIGNALS.map((s) => [s.key, s])) as Record<SignalKey, SignalMeta>;

export const AGE_RANGE = { min: 0, max: 120 };

export const signalLabel = (k: string) => SIGNAL_BY_KEY[k as SignalKey]?.label ?? k;
export const signalUnit = (k: string) => SIGNAL_BY_KEY[k as SignalKey]?.unit ?? "";
