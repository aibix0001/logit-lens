import { getConcepts, getMeta, runPrompt } from './api'
import { argmax, headPush, strength } from './format'
import type { Concept, Decode, Fn, Meta, Payload } from './types'

// The example sentence of the IOI paper. It is only the initial text of the
// prompt box; what is shown always comes from a real forward pass on it.
const FIRST_PROMPT = 'When Mary and John went to the store, John gave a drink to'

export const app = $state({
  meta: null as Meta | null,
  concepts: [] as Concept[],
  payload: null as Payload | null,
  prompt: FIRST_PROMPT,
  view: 'heads' as 'heads' | 'lens',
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
  temperature: 1,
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

/** Ask the backend for a prompt. This is the only action that can cause a forward pass. */
export async function run() {
  app.loading = true
  app.error = ''
  try {
    const p = await runPrompt(app.prompt)
    const last = p.token_ids.length - 1
    const samePrompt = app.payload?.prompt === p.prompt
    app.payload = p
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
    app.error = e instanceof Error ? e.message : String(e)
  } finally {
    app.loading = false
  }
}

export async function init() {
  try {
    ;[app.meta, app.concepts] = await Promise.all([getMeta(), getConcepts()])
  } catch (e) {
    app.error = `Backend not reachable: ${e instanceof Error ? e.message : e}`
    return
  }
  await run()
}
