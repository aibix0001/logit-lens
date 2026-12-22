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
  /** lenses only: [layer][position][temperature], same order as Payload.temperatures.
   *  Layer outputs have none: one part of the residual stream has no probabilities. */
  log_z?: number[][][]
  /** lenses only: the token that follows in the sequence, [layer][position]; no entry for the last position */
  next?: number[][]
}

/** What the lens view decodes: the residual stream, or one layer output on its own. */
export type Decode = 'resid' | 'attn' | 'mlp'

/** The function that turns a decoded logit into the shown value. */
export type Fn = 'prob' | 'logprob' | 'logit' | 'centered'

/** Everything the backend cached for one prompt. */
export interface Payload {
  prompt: string
  /** tokens of the prompt, start token included; token_ids from here on were generated */
  n_prompt: number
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
  /** temperatures offered for softmax and log-softmax, ascending; 0 (greedy) is not one of them */
  temperatures: number[]
  lenses: Record<string, Block>
  /** attention-layer and MLP outputs, decoded as direct logit effects */
  components: Record<Exclude<Decode, 'resid'>, Block>
  vocab: Record<string, string>
  /** the model's output at the last position for the whole vocabulary: centred logits, largest
   *  first. Absent on a cut payload (an earlier step), whose last position is another one. */
  last_sorted?: Float64Array
}

/** How the next token is chosen. */
export interface Sampling {
  /** 0 = greedy: the filters are not applied */
  temperature: number
  /** keep the k most probable tokens; 0 = off */
  top_k: number
  /** keep the most probable tokens until they hold this much probability; 1 = off */
  top_p: number
  /** drop tokens below this share of the top probability; 0 = off */
  min_p: number
}

/** The token chosen in one generation step. */
export interface Pick extends Sampling {
  token_id: number
  /** probability the token was drawn with, after the filters; for greedy, the model's own at temperature 1 */
  probability: number
  /** tokens left after the filters */
  kept: number
  /** probability those tokens held before the cut */
  kept_mass: number
  /** largest change of a stored lens value at the earlier positions between the pass before and the pass after */
  drift: number
}

export interface StepResult {
  pick: Omit<Pick, 'drift'>
  payload: Payload
}

export interface HeadInfo {
  class: string | null
  scores: Record<string, number>
}

export interface Meta {
  model: { name: string; n_layers: number; n_heads: number; d_model: number; d_head: number; d_vocab: number; n_ctx: number }
  /** default limit for prompt plus generated tokens */
  max_tokens: number
  /** the largest limit a request may ask for */
  max_tokens_cap: number
  /** the smallest limit a request may ask for */
  min_tokens: number
  /** limits of the smaller exhibits */
  exhibits: {
    tokenizer_max_chars: number
    kvcache_max_new_tokens: number
    steering: { max_strength: number }
    prompting: { max_question_chars: number }
    lora: { ranks: number[]; max_steps: number; max_lines: number; max_line_tokens: number }
    training: { limits: Record<'layers' | 'width' | 'context' | 'steps', [number, number]>; heads: number }
    sae: { limits: Record<'features' | 'steps', [number, number]>; penalty: [number, number] }
  }
  lenses: string[]
  classes: string[]
  thresholds: {
    order: string[]
    classes: Record<string, Record<string, number>>
    display: { small_direct_effect: number; min_arc_attention: number; temperature_step: number; temperature_max: number }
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

// ---- the library

export interface Wing {
  id: string
  title: string
  blurb: string
  /** concept ids in reading order: prerequisites first */
  concepts: string[]
}

export interface ExhibitInfo {
  /** also the address of the page: #/x/<id> */
  id: string
  title: string
  blurb: string
}

export interface ConceptInfo {
  title: string
  aka: string[]
  wing: string
  summary: string
  status: 'stub' | 'card'
  needs: string[]
  exhibit: string | null
  /** 0 = needs nothing from its own wing */
  depth: number
}

export interface LibraryIndex {
  wings: Wing[]
  exhibits: ExhibitInfo[]
  concepts: Record<string, ConceptInfo>
}

export interface PaperRef {
  paper: string
  authors: string
  year: number
  section: string
  covers: string
  url: string
}

export interface CodeRef {
  repo: string
  commit: string
  path: string
  lines: [number, number]
  symbol: string
  shows: string
  url: string
}

export interface Card {
  id: string
  wing: string
  title: string
  aka: string[]
  status: 'stub' | 'card'
  summary: string
  body: string
  why: string
  formula: string[]
  needs: string[]
  leads_to: string[]
  exhibit: string | null
  papers: PaperRef[]
  code: CodeRef[]
}

// ---- settings

export interface Provider {
  id: string
  name: string
  base_url: string
  model: string
  /** the key itself never leaves the server */
  key_set: boolean
}

export interface SettingsData {
  local: { device: string; gpu: string | null; model: string }
  providers: Provider[]
}

// ---- exhibits beyond the Lens pages

/** A symbol of the vocabulary. `text` is null when the bytes are not whole characters. */
export interface Piece {
  bytes: number[]
  text: string | null
  id?: number
}

export interface TokenizerWord {
  start: number
  end: number
  /** the bytes the word starts from */
  symbols: Piece[]
  steps: { rank: number; pair: Piece[]; symbols: Piece[] }[]
  pieces: Piece[]
}

export interface TokenizerResult {
  chars: number
  bytes: number
  tokens: number
  merges: number
  vocab: number
  words: TokenizerWord[]
  /** the merges replayed for this page give the tokenizer's own result */
  agrees: boolean
}

export interface AttentionRow {
  position: number
  visible: boolean
  dot: number
  score: number
  weight: number
  model_weight: number
  /** the summands of the dot product, one per dimension of the head */
  products: number[]
}

export interface AttentionResult {
  layer: number
  head: number
  position: number
  d_head: number
  divisor: number
  rows: AttentionRow[]
  max_diff: number
  tokens: string[]
}

export interface KvStep {
  token_id: number
  text: string
  /** tokens in the sequence when this step ran */
  length: number
  ms_cached: number
  ms_plain: number
  max_logit_diff: number
  same_choice: boolean
}

export interface KvCacheResult {
  n_prompt: number
  repeats: number
  device: string
  prefill_ms: number
  first_plain_ms: number
  steps: KvStep[]
  total_cached_ms: number
  total_plain_ms: number
  cache_bytes: number
  cache_bytes_per_token: number
  tokens: string[]
}

export interface TopToken {
  token_id: number
  text: string
  probability: number
}

export interface QuantRow {
  bits: number
  bytes: number
  /** root mean square error of the rounded weights, relative to the root mean square of the weights */
  weight_error: number
  /** KL divergence from the original distribution to the rounded model's, in nats */
  kl: number
  /** the probability the rounded model gives to the first choice of the original */
  p_top: number
  same_top: boolean
  top: TopToken[]
}

export interface QuantResult {
  per_row: boolean
  original: { bits: number; bytes: number; top: TopToken[] }
  rows: QuantRow[]
  matrix_share: number
  parameters: number
  tokens: string[]
}

export interface LoraAnswer {
  top: TopToken[]
  continuation: string
}

export interface LoraResult {
  rank: number
  steps: number
  alpha: number
  learning_rate: number
  layers: number
  lines: number
  tokens: number
  /** the loss before each step, and after the last one */
  losses: number[]
  trainable: number
  total: number
  adapter_bytes: number
  model_bytes: number
  seconds: number
  before: { probe: LoraAnswer; control: LoraAnswer }
  after: { probe: LoraAnswer; control: LoraAnswer }
}

export interface TrainingConfig {
  layers: number
  width: number
  context: number
  steps: number
}

export interface TrainingRun {
  status: 'running' | 'done' | 'stopped' | 'error'
  step: number
  points: { step: number; train: number; held_out: number }[]
  samples: { step: number; text: string }[]
  seconds: number
  error: string
  config: TrainingConfig
  heads: number
  batch: number
  peak_learning_rate: number
  eval_batches: number
  parameters: number
  vocab: number
  train_chars: number
  held_out_chars: number
  /** the loss of a model that gives every character the same probability */
  uniform_loss: number
  device: string
}

export interface TrainingState {
  corpus_chars: number
  cards: number
  run: TrainingRun | null
}

export interface SteeringResult {
  layer: number
  strength: number
  vector_norm: number
  /** the usual length of a residual vector of the prompt at this layer */
  stream_norm: number
  rows: { strength: number; top: TopToken[]; text: string }[]
  sweep: { strength: number; kl: number; top: TopToken }[]
  up: { token_id: number; text: string; push: number }[]
  down: { token_id: number; text: string; push: number }[]
  tokens: string[]
}

export interface ChatMessage {
  role: string
  content: string
}

export interface PromptForm {
  id: string
  title: string
  concept: string
  what: string
  messages: ChatMessage[]
  /** empty when the provider answered */
  error: string
  text?: string
  finish_reason?: string | null
  prompt_tokens?: number | null
  completion_tokens?: number | null
  model?: string
  ms?: number
  /** whether the expected answer stands in the final answer; null when none was given */
  matches?: boolean | null
}

export interface PromptingResult {
  provider: { id: string; name: string; base_url: string; model: string }
  max_tokens: number
  forms: PromptForm[]
}

export interface SaeConfig {
  layer: number
  features: number
  steps: number
  penalty: number
}

export interface SaePoint {
  step: number
  /** share of the variation of the vectors that the rebuilt vectors miss */
  train_unexplained: number
  held_unexplained: number
  /** mean number of features that are active for one token */
  train_active: number
  held_active: number
}

export interface SaeFeatureRow {
  index: number
  /** share of all tokens for which the feature is active */
  rate: number
  peak: number
  /** the tokens most frequent among its strongest ones */
  label: string[]
  /** share of the strongest tokens that are the most frequent one */
  same: number
}

export interface SaeResult {
  explained: number
  explained_train: number
  active: number
  dead: number
  loss_clean: number
  loss_rebuilt: number
  loss_zero: number
  loss_recovered: number
  features: SaeFeatureRow[]
}

export interface SaeRun {
  status: 'running' | 'done' | 'stopped' | 'error'
  phase: 'reading' | 'training' | 'measuring' | 'done'
  step: number
  points: SaePoint[]
  seconds: number
  error: string
  result: SaeResult | null
  config: SaeConfig
  width: number
  tokens: number
  /** the whole text; more than `tokens` when the text was cut or a last, shorter piece was left out */
  text_tokens: number
  cut: boolean
  held_out_tokens: number
  chunk: number
  batch: number
  learning_rate: number
}

export interface SaeState {
  cards: number
  run: SaeRun | null
}

export interface SaeFeature {
  index: number
  rate: number
  peak: number
  contexts: { before: string; token: string; after: string; activation: number; held_out: boolean }[]
  up: { token_id: number; text: string; push: number }[]
}
