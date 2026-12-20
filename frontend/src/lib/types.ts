/** Top pushed-up and pushed-down tokens, indexed [head][position or source][k]. */
export interface PushBlock {
  up_ids: number[][][]
  up: number[][][]
  down_ids: number[][][]
  down: number[][][]
}

/** One lens, indexed [layer][position]([k]). */
export interface LensBlock {
  top_ids: number[][][]
  top_probs: number[][][]
  answer_prob: number[][]
}

/** A layer output decoded on its own, indexed [layer][position]([k]). Values are logit pushes. */
export interface ComponentBlock {
  up_ids: number[][][]
  up: number[][][]
  down_ids: number[][][]
  down: number[][][]
  /** push on the model's final answer at that position */
  answer: number[][]
}

/** What the lens view decodes: the residual stream, or one layer output on its own. */
export type Decode = 'resid' | 'attn' | 'mlp'

/** Everything the backend cached for one prompt. */
export interface Payload {
  prompt: string
  token_ids: number[]
  /** [layer][head][looking token][token looked at] */
  attention: number[][][][]
  /** final-norm denominator per position */
  final_scale: number[]
  /** total push of a head at a position, [layer] */
  head_push: PushBlock[]
  /** push of a source at full attention and unit scale, [layer] */
  source_push: PushBlock[]
  answer_ids: number[]
  lenses: Record<string, LensBlock>
  /** attention-layer and MLP outputs, decoded as direct logit effects */
  components: Record<Exclude<Decode, 'resid'>, ComponentBlock>
  vocab: Record<string, string>
}

export interface HeadInfo {
  class: string | null
  scores: Record<string, number>
}

export interface Meta {
  model: { name: string; n_layers: number; n_heads: number; d_model: number; d_vocab: number; n_ctx: number }
  max_tokens: number
  lenses: string[]
  classes: string[]
  thresholds: {
    order: string[]
    classes: Record<string, Record<string, number>>
    display: { small_direct_effect: number; min_arc_attention: number }
  }
  score_info: Record<string, string>
  heads: HeadInfo[][]
  classification: {
    params: Record<string, number>
    ioi: { prompts: number; mean_logit_diff: number; io_over_s_rate: number }
    name_mover_receivers: number[][]
  }
}

export interface Reference {
  paper: string
  organisation: string
  year: number
  anthropic: boolean
  section: string
  covers: string
  url: string
}

export interface Concept {
  id: string
  term: string
  summary: string
  definition: string
  references: Reference[]
}
