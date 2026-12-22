import { getConcepts, getMeta, runPrompt, stepPrompt, Unreachable } from './api'
import { argmax, headPush, strength } from './format'
import { decodeSub, lastSub, slicePayload } from './gen'
import type { Concept, Decode, Fn, Meta, Payload, Pick, Sampling } from './types'

// The example sentence of the IOI paper. It is only the initial text of the
// prompt box; what is shown always comes from a real forward pass on it.
const FIRST_PROMPT = 'When Mary and John went to the store, John gave a drink to'

export const app = $state({
  meta: null as Meta | null,
  concepts: [] as Concept[],
  // what every page shows: the sequence of the selected generation step
  payload: null as Payload | null,
  // the newest pass: the prompt plus all generated tokens. `payload` is a prefix of it.
  full: null as Payload | null,
  // one entry per generated token
  picks: [] as Pick[],
  // generated tokens in view, 0 = the prompt alone
  step: 0,
  // position in the sub-steps of that step, see gen.ts
  sub: 0,
  playing: false,
  // a generation step is running on the backend
  stepping: false,
  // token limit for prompt plus generated tokens; starts at the server's default. Always a valid
  // limit: the last one the field held. `limitText` is what the field shows.
  limit: 0,
  limitText: '',
  prompt: FIRST_PROMPT,
  view: 'heads' as 'heads' | 'lens' | 'gen' | 'visual',
  layer: 0,
  head: 0,
  // true until the user selects a head: the app then selects one for every new prompt
  headAuto: true,
  dst: 0,
  src: 0,
  showPush: true,
  lens: 'logit',
  decode: 'resid' as Decode,
  // the function shown for the residual stream; layer outputs are always shown as centred logits
  fnResid: 'prob' as Fn,
  // softmax temperature of the lens view and of the next pick; 0 = greedy
  temperature: 1,
  // filters of the next pick, applied after the temperature: 0, 1 and 0 switch them off.
  // `topK` is always valid: the last value the field held. `topKText` is what the field shows.
  topK: 0,
  topKText: '0',
  topP: 1,
  minP: 0,
  cellLayer: 0,
  cellPos: 0,
  helpOpen: false,
  topic: 'attention_pattern',
  loading: false,
  error: '',
})

function pickSource() {
  const p = app.payload
  if (p) app.src = argmax(p.attention[app.layer][app.head][app.dst], app.dst + 1)
}

/** The user selects a head. From then on the selection stays across prompts. */
export function selectHead(layer: number, head: number) {
  app.headAuto = false
  app.layer = layer
  app.head = head
  pickSource()
}

export function selectDst(dst: number) {
  app.dst = dst
  pickSource()
}

export function openHelp(topic: string) {
  app.topic = topic
  app.helpOpen = true
}

/** How the next token will be chosen. */
export const sampling = (): Sampling => ({
  temperature: app.temperature,
  top_k: app.topK,
  top_p: app.topP,
  min_p: app.minP,
})

/** The settings the pages preview for the next pick. While the top-k field holds no valid value,
 *  no filter is shown: Generate is off then, and the Filters line gives the reason. */
export const previewSampling = (): Sampling =>
  topKProblem() ? { temperature: app.temperature, top_k: 0, top_p: 1, min_p: 0 } : sampling()

/** The token limit in force: the last valid value of the field. */
export const tokenLimit = () => app.limit

const whole = (text: string) => (/^\d+$/.test(text.trim()) ? Number(text.trim()) : NaN)

/** Why the text of the token-limit field is not a limit, or '' when it is one. */
export function limitProblem(text = app.limitText): string {
  const m = app.meta
  if (!m) return ''
  const n = whole(text)
  if (Number.isInteger(n) && n >= m.min_tokens && n <= m.max_tokens_cap) return ''
  return `The token limit must be a whole number from ${m.min_tokens} to ${m.max_tokens_cap}.`
}

/** Why the text of the top-k field is not a top-k value, or '' when it is one. */
export function topKProblem(text = app.topKText): string {
  const m = app.meta
  if (!m) return ''
  const n = whole(text)
  if (Number.isInteger(n) && n <= m.model.d_vocab) return ''
  return `Top-k must be a whole number from 0 (off) to ${m.model.d_vocab.toLocaleString('en-US')}.`
}

/** The user types in the token-limit field. A valid value takes effect; an invalid one is kept in
 *  the field only, and Run and Generate stay off until it is corrected. */
export function setLimitText(text: string) {
  app.limitText = text
  if (limitProblem(text)) return
  app.limit = whole(text)
  inputChanged('limit')
}

export function setTopKText(text: string) {
  app.topKText = text
  if (topKProblem(text)) return
  app.topK = whole(text)
  inputChanged('sampling')
}

/** A sentence for a sequence of `length` tokens at or past the token limit, or '' below it. */
export function limitReached(length: number): string {
  const limit = tokenLimit()
  if (length < limit) return ''
  if (length === limit) return `The sequence has reached the token limit of ${limit}.`
  return `The sequence has ${length} tokens, more than the token limit of ${limit}.`
}

/** Why "Generate next token" cannot be used now, or '' when no input stands in its way. The
 *  button's tooltip and the texts of the pages give this one reason. While the token-limit field
 *  is invalid no limit is known, so that reason comes first. Greedy uses no filter, so a bad
 *  top-k value does not stop it. */
export function generateBlocked(): string {
  return limitProblem() || limitReached(app.full?.token_ids.length ?? 0) || (app.temperature > 0 ? topKProblem() : '')
}

/** What the pages say about taking the next token at the newest step: the reason why Generate
 *  is off, or the invitation to press it. Nothing while a request is running. */
export function generateHint(): string {
  return generateBlocked() || (app.stepping || app.loading ? '' : 'Press “Generate next token” to take one.')
}

// ---- errors: the banner names the last failed request and goes when its cause is corrected ----

type Cause = 'prompt' | 'limit' | 'sampling'
let errorCauses: Cause[] = []

function fail(e: unknown, causes: Cause[]) {
  app.error = e instanceof Error ? e.message : String(e)
  // a server that does not answer is not caused by any input
  errorCauses = e instanceof Unreachable ? [] : causes
}

/** An input of the failed request now holds a valid value: the error no longer applies. */
export function inputChanged(cause: Cause) {
  if (app.error && errorCauses.includes(cause)) {
    app.error = ''
    errorCauses = []
  }
}

// ---- generation steps: a recording that is played back without any backend call ----

const STEP_MS = 650
// the model's output after the prompt for the whole vocabulary; "Discard generated tokens" needs it again
let promptTail: Float64Array | undefined
let timer: ReturnType<typeof setInterval> | undefined
let target = { step: 0, sub: 0 } // where playback stops

const layerCount = () => app.full?.attention.length ?? 0
const stepEnd = (step: number) => lastSub(layerCount(), step < app.picks.length)

/** Put the sequence of a step on every page. Selections that point past its end move to its last
 *  token; with `follow`, a change of step moves them there in any case. */
function show(step: number, follow = false) {
  const full = app.full
  if (!full) return
  const moved = follow && step !== app.step
  app.step = step
  app.payload = slicePayload(full, full.n_prompt + step)
  const last = app.payload.token_ids.length - 1
  if (moved || app.dst > last) selectDst(last)
  app.cellPos = moved ? last : Math.min(app.cellPos, last)
}

function stop() {
  clearInterval(timer)
  timer = undefined
  app.playing = false
}

function tick() {
  if (app.step === target.step && app.sub >= target.sub) return stop()
  if (app.sub < stepEnd(app.step)) app.sub += 1
  else if (app.step < app.picks.length) {
    show(app.step + 1, true)
    app.sub = 0
  } else stop()
}

function playTo(step: number, sub: number) {
  stop()
  target = { step, sub }
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
    show(step, true)
    app.sub = sub
    return
  }
  app.playing = true
  timer = setInterval(tick, STEP_MS)
}

/** Play the sub-steps of the step in view to its end; from the end, start it again. */
export function togglePlay() {
  if (app.playing) return stop()
  if (app.sub >= stepEnd(app.step)) app.sub = 0
  playTo(app.step, stepEnd(app.step))
}

export function setSub(sub: number) {
  stop()
  app.sub = Math.max(0, Math.min(stepEnd(app.step), sub))
}

/** One sub-step back. From the first sub-step of a token, to the last sub-step of the token before. */
export function prevSub() {
  stop()
  if (app.sub > 0) app.sub -= 1
  else if (app.step > 0) {
    show(app.step - 1, true)
    app.sub = stepEnd(app.step)
  }
}

/** One sub-step on. From the last sub-step of a token, to the first sub-step of the next one. */
export function nextSub() {
  stop()
  if (app.sub < stepEnd(app.step)) app.sub += 1
  else if (app.step < app.picks.length) {
    show(app.step + 1, true)
    app.sub = 0
  }
}

/** The very first and the very last sub-step of the recording. */
export const atStart = () => app.step === 0 && app.sub === 0
export const atEnd = () => app.step === app.picks.length && app.sub >= stepEnd(app.step)

/** Show another recorded step, at rest on its final decode. */
export function setStep(step: number) {
  stop()
  show(Math.max(0, Math.min(app.picks.length, step)))
  app.sub = decodeSub(layerCount())
}

/** Drop the generated tokens. The prompt's own columns are a prefix of the newest pass: no backend call. */
export function backToPrompt() {
  const full = app.full
  if (!full) return
  stop()
  app.full = { ...slicePayload(full, full.n_prompt), last_sorted: promptTail }
  app.picks = []
  show(0)
  app.sub = decodeSub(layerCount())
}

/** Generate one token after the newest step. Besides `run`, the only action that causes a forward pass. */
export async function generate() {
  const before = app.full
  if (!before || app.stepping || app.loading || limitProblem()) return
  if (app.temperature > 0 && topKProblem()) return
  stop()
  app.stepping = true
  app.error = ''
  try {
    const generated = before.token_ids.slice(before.n_prompt)
    const { pick, payload } = await stepPrompt(before.prompt, generated, sampling(), tokenLimit())
    if (app.full !== before) return // a new prompt ran in the meantime
    // the earlier columns of the new pass against the pass before
    let drift = 0
    for (const [name, block] of Object.entries(before.lenses))
      block.up.forEach((row, l) =>
        row.forEach((values, pos) =>
          values.forEach((v, k) => (drift = Math.max(drift, Math.abs(v - payload.lenses[name].up[l][pos][k])))),
        ),
      )
    const from = app.picks.length
    app.full = payload
    app.picks.push({ ...pick, drift })
    // after the new pass is in place: its vocabulary has the text of the picked token
    show(from)
    // play: pick and append of the step that was last, then the new column up to its decode
    const L = layerCount()
    app.sub = decodeSub(L) + 1
    playTo(from + 1, decodeSub(L))
  } catch (e) {
    fail(e, ['limit', 'sampling'])
  } finally {
    app.stepping = false
  }
}

/** Ask the backend for a prompt. With `generate`, the only action that can cause a forward pass. */
export async function run() {
  if (limitProblem()) return
  app.loading = true
  app.error = ''
  try {
    const p = await runPrompt(app.prompt, tokenLimit())
    stop()
    const last = p.token_ids.length - 1
    const samePrompt = app.payload?.prompt === p.prompt
    promptTail = p.last_sorted
    app.full = p
    app.picks = []
    app.step = 0
    app.sub = decodeSub(p.attention.length)
    app.payload = p
    if (samePrompt) {
      // the sequence may have been longer: generated tokens are gone
      app.dst = Math.min(app.dst, last)
      app.cellPos = Math.min(app.cellPos, last)
    }
    if (!samePrompt) {
      app.dst = last
      app.cellPos = last
      app.cellLayer = p.attention.length - 1
    }
    if (!samePrompt && app.headAuto) {
      // No head selected by the user yet: show the head with the largest direct effect
      // at the last position. HeadGrid states this rule next to the head name.
      let best = { layer: 0, head: 0, value: -1 }
      p.attention.forEach((heads, layer) =>
        heads.forEach((_, head) => {
          const value = strength(headPush(p, layer, head, last))
          if (value > best.value) best = { layer, head, value }
        }),
      )
      app.layer = best.layer
      app.head = best.head
    }
    pickSource()
  } catch (e) {
    fail(e, ['prompt', 'limit'])
  } finally {
    app.loading = false
  }
}

async function init() {
  try {
    ;[app.meta, app.concepts] = await Promise.all([getMeta(), getConcepts()])
    app.limit = app.meta.max_tokens
    app.limitText = String(app.limit)
  } catch (e) {
    fail(e instanceof Unreachable ? new Error('The server did not answer. Reload the page to try again.') : e, [])
    return
  }
  await run()
}

let started = false

/** Load the model data and run the first prompt, once. Called when an experiment page opens. */
export function start() {
  if (started) return
  started = true
  init().then(() => {
    if (!app.meta) started = false // the server did not answer: the next visit tries again
  })
}

/** Stop playing, for example when the page is left. */
export const pause = () => stop()
