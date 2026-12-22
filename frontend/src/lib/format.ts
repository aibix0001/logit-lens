import type { Payload } from './types'

export interface ClassInfo {
  label: string
  letter: string
  color: string
  concept: string
}

export const CLASS_INFO: Record<string, ClassInfo> = {
  name_mover: { label: 'Name mover', letter: 'N', color: '#FFD43B', concept: 'name_mover' },
  negative_name_mover: { label: 'Negative name mover', letter: '−N', color: '#FF8787', concept: 'negative_name_mover' },
  s_inhibition: { label: 'S-inhibition', letter: 'S', color: '#A9E34B', concept: 's_inhibition' },
  induction: { label: 'Induction', letter: 'I', color: '#63E6BE', concept: 'induction_head' },
  duplicate_token: { label: 'Duplicate token', letter: 'D', color: '#F783AC', concept: 'duplicate_token_head' },
  previous_token: { label: 'Previous token', letter: 'P', color: '#B197FC', concept: 'previous_token_head' },
}

export const SCORE_LABEL: Record<string, string> = {
  prev_token_attention: 'Previous-token attention',
  duplicate_token_attention: 'Duplicate-token attention',
  prefix_matching: 'Prefix matching',
  copying: 'Copying (logits)',
  io_attention: 'Attention to indirect object',
  s_attention: 'Attention to subject',
  s2_attention: 'Attention to second subject',
  logit_diff_direct: 'Direct push on IO − S (logits)',
  s_inhibition_patch: 'Path patching into name movers',
}

/** A token as shown on screen. Whitespace is made visible; the exact text goes in the tooltip. */
export function show(text: string): string {
  if (text === '<|endoftext|>') return '<start/end>'
  const trimmed = text.replace(/^ /, '')
  if (trimmed.trim() === '') return text.replace(/ /g, '␣').replace(/\n/g, '⏎').replace(/\t/g, '⇥')
  return trimmed.replace(/\n/g, '⏎')
}

export const exact = (text: string) => JSON.stringify(text)
export const tok = (p: Payload, id: number) => p.vocab[String(id)] ?? `#${id}`
/** A share as a whole percent. One that rounds to zero reads "<1%": only an exact zero may read "0%",
 *  and a softmax share is never exactly zero. */
export const pct = (w: number) => (w < 0.005 ? '<1%' : `${Math.round(w * 100)}%`)
/** The same rule with one decimal place. */
export const pct1 = (w: number) => (w < 0.0005 ? '<0.1%' : `${(w * 100).toFixed(1)}%`)
export const signed = (v: number, digits = 2) => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(digits)}`

export interface Push {
  /** token id: the only unique key, several ids can decode to the same text */
  id: number
  text: string
  raw: string
  value: number
}

/** Display texts for a list of tokens. Tokens that would look the same (" Mary" and "Mary") are shown exactly. */
export function labels(raws: string[]): string[] {
  const shown = raws.map(show)
  return shown.map((text, i) => (shown.indexOf(text) !== shown.lastIndexOf(text) ? exact(raws[i]) : text))
}

function pushes(p: Payload, ids: number[], values: number[], factor: number): Push[] {
  const raws = ids.map((id) => tok(p, id))
  const texts = labels(raws)
  return raws.map((raw, k) => ({ id: ids[k], text: texts[k], raw, value: values[k] * factor }))
}

/** What one source token pushes at the looking position: stored push x attention / final-norm scale. */
export function sourcePush(p: Payload, layer: number, head: number, dst: number, src: number) {
  const factor = p.attention[layer][head][dst][src] / p.final_scale[dst]
  const block = p.source_push[layer]
  return {
    up: pushes(p, block.up_ids[head][src], block.up[head][src], factor),
    down: pushes(p, block.down_ids[head][src], block.down[head][src], factor),
  }
}

/** The head's total push at a position (sum over all sources). */
export function headPush(p: Payload, layer: number, head: number, dst: number) {
  const block = p.head_push[layer]
  return {
    up: pushes(p, block.up_ids[head][dst], block.up[head][dst], 1),
    down: pushes(p, block.down_ids[head][dst], block.down[head][dst], 1),
  }
}

/** Largest logit change in either direction. */
export const strength = (push: { up: Push[]; down: Push[] }) =>
  Math.max(Math.abs(push.up[0]?.value ?? 0), Math.abs(push.down[0]?.value ?? 0))

/** Index of the largest value among the first `count` entries. */
export function argmax(values: number[], count = values.length): number {
  let best = 0
  for (let i = 1; i < count; i++) if (values[i] > values[best]) best = i
  return best
}

/** Scroll `scroller` sideways, and only sideways, until `el` is in view. `lead` is the width
 *  of a sticky column at the left edge that would otherwise cover the element. */
export function reveal(scroller: HTMLElement, el: HTMLElement, lead = 0) {
  const view = scroller.getBoundingClientRect()
  const box = el.getBoundingClientRect()
  const margin = 8
  if (box.left < view.left + lead) scroller.scrollLeft -= view.left + lead - box.left + margin
  else if (box.right > view.right) scroller.scrollLeft += box.right - view.right + margin
}

/** Opacity for a weight in [0, 1], and whether dark text is needed on top of it. */
export function shade(w: number, floor = 0) {
  const a = Math.min(1, floor + (1 - floor) * w)
  return { background: `rgba(230,237,243,${a.toFixed(3)})`, dark: a >= 0.5 }
}

/** Text with its white space made visible, and nothing removed. */
export const visible = (text: string) => text.replace(/ /g, '␣').replace(/\n/g, '⏎').replace(/\t/g, '⇥')
/** A symbol of the vocabulary: its text, or its bytes in hexadecimal when they are not whole characters. */
export const showPiece = (p: { bytes: number[]; text: string | null }) =>
  p.text === null ? p.bytes.map((b) => b.toString(16).toUpperCase().padStart(2, '0')).join(' ') : visible(p.text)
/** A duration in milliseconds. */
export const ms = (v: number) => (v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2))
/** A size in bytes with a unit. */
export const size = (bytes: number) =>
  bytes >= 1048576 ? `${(bytes / 1048576).toFixed(1)} MB` : bytes >= 1024 ? `${(bytes / 1024).toFixed(0)} KB` : `${bytes} bytes`
/** A whole number with thousands separators. */
export const count = (v: number) => v.toLocaleString('en-US')
