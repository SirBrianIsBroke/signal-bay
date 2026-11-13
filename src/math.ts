export const fixed = (value: number, places = 3) => value.toFixed(places);
export const percent = (fraction: number) => +(fraction * 100).toFixed(1) + '%';
export const vector = (values: number[]) => '[' + values.map((value) => +fixed(value)).join(', ') + ']';
export const sigmoid = (value: number) => 1 / (1 + Math.exp(-value));
export const dot = (left: number[], right: number[]) =>
  left.reduce((sum, value, index) => sum + value * right[index], 0);

export function softmax(values: number[]) {
  const peak = Math.max(...values);
  const exponentials = values.map((value) => Math.exp(value - peak));
  const total = exponentials.reduce((sum, value) => sum + value, 0);
  return exponentials.map((value) => value / total);
}
