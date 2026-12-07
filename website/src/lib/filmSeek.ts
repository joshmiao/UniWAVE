export type FilmRail = {
  left: number;
  right: number;
  top: number;
  bottom: number;
  start: number;
  end: number;
};

/** Equal-width chapter rails map to their own durations, even across gaps or rows. */
export function filmTimeAtPoint(x: number, y: number, rails: FilmRail[]) {
  let nearest: FilmRail | undefined;
  let distance = Infinity;
  for (const rail of rails) {
    if (rail.right <= rail.left) continue;
    const dx = Math.max(rail.left - x, 0, x - rail.right);
    const dy = Math.max(rail.top - y, 0, y - rail.bottom);
    const nextDistance = dx * dx + dy * dy;
    if (nextDistance < distance) {
      distance = nextDistance;
      nearest = rail;
    }
  }
  if (!nearest) return undefined;
  const fraction = Math.max(
    0,
    Math.min(1, (x - nearest.left) / (nearest.right - nearest.left)),
  );
  return nearest.start + fraction * (nearest.end - nearest.start);
}
