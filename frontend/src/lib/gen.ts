import type { Block, Payload, Pick, PushBlock, Sampling } from './types'

/** What happens in one sub-step of the pass for the last column. */
export type Phase = 'input' | 'attn' | 'mlp' | 'decode' | 'pick' | 'append'

/** Sub-steps of one token, L layers: 0 input, then attention and MLP of every layer,
 *  then the final decode. Once the next token is chosen, two more: pick and append. */
export const decodeSub = (L: number) => 2 * L + 1
export const lastSub = (L: number, picked: boolean) => 2 * L + (picked ? 3 : 1)

export function beat(sub: number, L: number): { phase: Phase; layer: number } {
  if (sub <= 0) return { phase: 'input', layer: -1 }
  if (sub <= 2 * L) return { phase: sub % 2 === 1 ? 'attn' : 'mlp', layer: Math.floor((sub - 1) / 2) }
  return { phase: sub === 2 * L + 1 ? 'decode' : sub === 2 * L + 2 ? 'pick' : 'append', layer: -1 }
}

/** Layers of the last column that are complete at a sub-step. */
export function builtLayers(sub: number, L: number): number {
  const b = beat(sub, L)
  return b.phase === 'input' ? 0 : b.phase === 'attn' ? b.layer : b.phase === 'mlp' ? b.layer + 1 : L
}

export const BEAT_LABEL: Record<Phase, string> = {
  input: 'Input',
  attn: 'attention',
  mlp: 'MLP',
  decode: 'Final decode',
  pick: 'Pick',
  append: 'Append',
}
export const beatLabel = (b: { phase: Phase; layer: number }) =>
  b.layer < 0 ? BEAT_LABEL[b.phase] : `L${b.layer} · ${BEAT_LABEL[b.phase]}`

/** The first T positions of a payload. A position reads only the positions up to itself, so
 *  everything stored for them is what a pass over the shorter sequence gives (to the stored digits). */
export function slicePayload(p: Payload, T: number): Payload {
  if (T >= p.token_ids.length) return p
  const cut = <X,>(a: X[]) => a.slice(0, T)
  const block = (b: Block): Block => ({
    ...b,
    up_ids: b.up_ids.map(cut),
    up: b.up.map(cut),
    down_ids: b.down_ids?.map(cut),
    down: b.down?.map(cut),
    answer: b.answer.map(cut),
    mean: b.mean.map(cut),
    log_z: b.log_z?.map(cut),
    next: b.next?.map((row) => row.slice(0, T - 1)),
  })
  const push = (b: PushBlock): PushBlock => ({
    up_ids: b.up_ids.map(cut),
    up: b.up.map(cut),
    down_ids: b.down_ids.map(cut),
    down: b.down.map(cut),
  })
  const each = (blocks: Record<string, Block>) => Object.fromEntries(Object.entries(blocks).map(([k, b]) => [k, block(b)]))
  return {
    ...p,
    token_ids: cut(p.token_ids),
    attention: p.attention.map((heads) => heads.map((rows) => cut(rows).map(cut))),
    final_scale: cut(p.final_scale),
    head_push: p.head_push.map(push),
    source_push: p.source_push.map(push),
    answer_ids: cut(p.answer_ids),
    lenses: each(p.lenses),
    components: each(p.components) as Payload['components'],
    last_sorted: undefined, // belongs to the last position of the uncut sequence
  }
}

/** What the filters leave: how many of the most probable tokens, and the probability they held before the cut. */
export interface Cut {
  kept: number
  mass: number
}

/** What top-k, then top-p, then min-p leave of softmax(x / temperature). `sorted` holds the centred
 *  logits of the whole vocabulary, largest first. Each filter sees what the one before left, rescaled
 *  to sum 1; all three keep the most probable tokens, so a count describes the result.
 *  The same rules as `keep_mask` in lens/engine.py. Greedy (temperature 0) applies no filter. */
export function keptBy(sorted: ArrayLike<number>, s: Sampling): Cut {
  const V = sorted.length
  if (s.temperature === 0 || V === 0) return { kept: V, mass: 1 }
  // weights relative to the most probable token, which has 1
  const w = new Float64Array(V)
  let total = 0
  for (let i = 0; i < V; i++) total += w[i] = Math.exp((sorted[i] - sorted[0]) / s.temperature)
  let n = s.top_k > 0 ? Math.min(V, s.top_k) : V
  if (s.top_p < 1) {
    let left = 0
    for (let i = 0; i < n; i++) left += w[i]
    // a token stays while the more probable ones together hold less than top_p
    let before = 0
    let m = 0
    while (m < n && before / left < s.top_p) before += w[m++]
    n = Math.max(1, m)
  }
  if (s.min_p > 0) {
    let m = 1
    while (m < n && w[m] >= s.min_p) m++
    n = m
  }
  let mass = 0
  for (let i = 0; i < n; i++) mass += w[i]
  return { kept: n, mass: mass / total }
}

/** The settings behind the prediction of a step, and what they leave: those of the recorded pick,
 *  or for the newest step the settings chosen now, applied to the model's output. */
export function inForce(p: Payload, pick: Pick | undefined, now: Sampling): Sampling & Cut {
  if (pick) {
    const { temperature, top_k, top_p, min_p } = pick
    return { temperature, top_k, top_p, min_p, kept: pick.kept, mass: pick.kept_mass }
  }
  return { ...now, ...(p.last_sorted ? keptBy(p.last_sorted, now) : { kept: Infinity, mass: 1 }) }
}

/** The filters that are switched on, as text. Greedy has none. */
export function filterNames(s: Sampling): string[] {
  if (s.temperature === 0) return []
  const names: string[] = []
  if (s.top_k > 0) names.push(`top-k ${s.top_k}`)
  if (s.top_p < 1) names.push(`top-p ${s.top_p.toFixed(2)}`)
  if (s.min_p > 0) names.push(`min-p ${s.min_p.toFixed(2)}`)
  return names
}

/** Index of the offered temperature nearest to t. */
export function tempIndex(p: Payload, t: number): number {
  let best = 0
  p.temperatures.forEach((x, i) => {
    if (Math.abs(x - t) < Math.abs(p.temperatures[best] - t)) best = i
  })
  return best
}

/** Softmax probability of a centred logit x in a lens cell, at an offered temperature. */
export const probAt = (p: Payload, block: Block, l: number, pos: number, x: number, ti: number) =>
  Math.exp(x / p.temperatures[ti] - block.log_z![l][pos][ti])

export interface Reading {
  id: number
  value: number
}

/** What the pass computes for the last position, layer by layer. */
export function lastColumn(p: Payload, lens: string) {
  const last = p.token_ids.length - 1
  const one = tempIndex(p, 1)
  const block = p.lenses[lens]
  return p.attention.map((heads, l) => ({
    /** attention of the last position to every position, mean over the heads */
    attention: heads[0][last].map((_, j) => heads.reduce((sum, h) => sum + h[last][j], 0) / heads.length),
    /** token that the attention output pushes up most, and by how much (centred logit) */
    attnAdds: { id: p.components.attn.up_ids[l][last][0], value: p.components.attn.up[l][last][0] } as Reading,
    mlpAdds: { id: p.components.mlp.up_ids[l][last][0], value: p.components.mlp.up[l][last][0] } as Reading,
    /** top token of the lens after this layer, with its probability at temperature 1 */
    resid: { id: block.up_ids[l][last][0], value: probAt(p, block, l, last, block.up[l][last][0], one) } as Reading,
  }))
}

/** A token of the prediction: its probability before the filters (`raw`) and after them (`value`). */
export interface Predicted extends Reading {
  raw: number
  cut: boolean
}

/** The model's prediction after the last position: the listed tokens and the rest of the vocabulary.
 *  Temperature 0 (greedy) has no distribution of its own: the model's own is shown, temperature 1.
 *  With `cut`, tokens past the kept ones get 0 and the kept ones are rescaled to sum 1. */
export function prediction(p: Payload, lens: string, temperature: number, cut?: Cut) {
  const block = p.lenses[lens]
  const l = block.up.length - 1
  const last = p.token_ids.length - 1
  const ti = tempIndex(p, temperature === 0 ? 1 : temperature)
  const tokens: Predicted[] = block.up_ids[l][last].map((id, k) => {
    const raw = probAt(p, block, l, last, block.up[l][last][k], ti)
    const out = cut !== undefined && k >= cut.kept
    return { id, raw, cut: out, value: out ? 0 : cut ? Math.min(1, raw / cut.mass) : raw }
  })
  // nothing is left outside the list when the filters keep no more tokens than it shows
  const rest = cut && cut.kept <= tokens.length ? 0 : Math.max(0, 1 - tokens.reduce((sum, t) => sum + t.value, 0))
  return { tokens, rest, temperature: p.temperatures[ti] }
}
