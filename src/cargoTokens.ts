// A tiny prefix-count model uses integer IDs all the way through decoding.
const stories: [string, number][] = [
  ['The robot found a battery pack.', 4],
  ['The robot found a battery charger.', 1],
  ['The robot found a beacon transmitter.', 2],
  ['The robot found a map fragment.', 1],
  ['The pilot found a battery pack.', 1],
  ['The pilot found a beacon transmitter.', 3],
  ['The pilot found a beacon receiver.', 2],
  ['The pilot found a map fragment.', 1],
  ['The pilot found a map case.', 1],
];
const chunks = (text: string) => text.match(/ ?\S+/g) ?? [];
export const vocabulary = Array.from(new Set(stories.flatMap(([text]) => chunks(text))));
const tokenIds = new Map(vocabulary.map((token, index) => [token, index]));
export function encode(text: string) {
  return chunks(text).map((token) => {
    const id = tokenIds.get(token);
    if (id === undefined) throw new Error('Unknown cargo-log token: ' + token);
    return id;
  });
}
export const decode = (ids: number[]) => ids.map((id) => vocabulary[id]).join('');
const corpus = stories.map(([text, count]) => ({ ids: encode(text), count }));

export function nextTokens(prefix: number[]) {
  const counts = new Map<number, number>();
  for (const { ids, count } of corpus) {
    const next = ids[prefix.length];
    if (next !== undefined && prefix.every((id, index) => id === ids[index])) {
      counts.set(next, (counts.get(next) ?? 0) + count);
    }
  }
  const total = Array.from(counts.values()).reduce((sum, count) => sum + count, 0);
  return Array.from(counts, ([id, count]) => ({
    id,
    label: vocabulary[id].trimStart(),
    probability: count / total,
    detail: count + ' of ' + total,
  }));
}
