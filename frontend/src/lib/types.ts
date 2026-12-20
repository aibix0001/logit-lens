/** Top pushed-up and pushed-down tokens, indexed [head][position or source][k]. */
export interface PushBlock {
  up_ids: number[][][]
  up: number[][][]
  down_ids: number[][][]
  down: number[][][]
}

/**
 * Decoded logits, indexed [layer][position]([k]). The listed values are centred
 * logits x (logit minus the mean over the vocabulary). From them:
 * logit = x + mean, log-softmax at temperature t = x / t - log_z[t].
 */
export interface Block {
  up_ids: number[][][]
  up: number[][][]
  /** layer outputs only: the most pushed-down tokens */
  down_ids?: number[][][]
  down?: number[][][]
  /** the model's final answer at that position */
  answer: number[][]
  mean: number[][]
  /** [layer][position][temperature], same order as Payload.temperatures */
  log_z: number[][][]
  /** lenses only: the token that follows in the prompt, [layer][position]; no entry for the last position */
  next?: number[][]
}

/** What the lens view decodes: the residual stream, or one layer output on its own. */
export type Decode = 'resid' | 'attn' | 'mlp'

/** The function that turns a decoded logit into the shown value. */
export type Fn = 'prob' | 'logprob' | 'logit' | 'centered'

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
  /** temperatures offered for softmax and log-softmax */
  temperatures: number[]
  lenses: Record<string, Block>
  /** attention-layer and MLP outputs, decoded as direct logit effects */
  components: Record<Exclude<Decode, 'resid'>, Block>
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
