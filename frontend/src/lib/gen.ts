import type { Block, Payload, PushBlock } from './types'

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
  }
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

/** The model's prediction after the last position: the listed tokens and the rest of the vocabulary.
 *  Temperature 0 (greedy) has no distribution of its own: the model's own is shown, temperature 1. */
export function prediction(p: Payload, lens: string, temperature: number) {
  const block = p.lenses[lens]
  const l = block.up.length - 1
  const last = p.token_ids.length - 1
  const ti = tempIndex(p, temperature === 0 ? 1 : temperature)
  const tokens: Reading[] = block.up_ids[l][last].map((id, k) => ({ id, value: probAt(p, block, l, last, block.up[l][last][k], ti) }))
  return { tokens, rest: Math.max(0, 1 - tokens.reduce((sum, t) => sum + t.value, 0)), temperature: p.temperatures[ti] }
}
