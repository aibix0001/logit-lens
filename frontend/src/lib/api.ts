import type {
  AttentionResult,
  Card,
  Concept,
  KvCacheResult,
  LibraryIndex,
  LoraResult,
  Meta,
  Payload,
  PromptingResult,
  Provider,
  QuantResult,
  Sampling,
  SettingsData,
  SteeringResult,
  StepResult,
  TokenizerResult,
  SaeConfig,
  SaeFeature,
  SaeRun,
  SaeState,
  TrainingConfig,
  TrainingRun,
  TrainingState,
} from './types'

/** The server did not answer at all (not running, restarting, or no network). */
export class Unreachable extends Error {}

// All URLs are relative to the page, so the front end works on any host and path.
async function json<T>(url: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(url, init)
  } catch {
    // fetch fails only when no answer arrives; the browser's own text ("Failed to fetch",
    // "NetworkError ...") says nothing to the user
    throw new Unreachable('The server did not answer. Check that it is running, then try again.')
  }
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`
    try {
      const body = await response.json()
      if (typeof body.detail === 'string') detail = body.detail
    } catch {
      /* keep the status text */
    }
    throw new Error(detail)
  }
  return response.json()
}

export const getMeta = () => json<Meta>('api/meta')
export const getConcepts = async () => (await json<{ concepts: Concept[] }>('api/concepts')).concepts
const post = <T,>(url: string, body: unknown) =>
  json<T>(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })

/** The values for the whole vocabulary go into a typed array: compact, and not made reactive entry by entry. */
function prepared(p: Payload): Payload {
  if (p.last_sorted) p.last_sorted = Float64Array.from(p.last_sorted)
  return p
}

export const runPrompt = async (prompt: string, limit: number) => prepared(await post<Payload>('api/run', { prompt, limit }))
/** One generated token: the backend chooses it and runs the longer sequence. */
export async function stepPrompt(prompt: string, generated: number[], sampling: Sampling, limit: number) {
  const result = await post<StepResult>('api/step', { prompt, generated, ...sampling, limit })
  prepared(result.payload)
  return result
}

// ---- the library and the settings

export const getLibrary = () => json<LibraryIndex>('api/library')
export const getCard = (id: string) => json<Card>(`api/library/${encodeURIComponent(id)}`)
export const getSettings = () => json<SettingsData>('api/settings')

const providerUrl = (id: string) => `api/settings/providers/${encodeURIComponent(id)}`
/** `api_key` undefined keeps the stored key; an empty string removes it. */
export const saveProvider = (id: string, body: { name: string; base_url: string; model: string; api_key?: string }) =>
  json<Provider>(providerUrl(id), { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
export const deleteProvider = (id: string) => json<{ deleted: string }>(providerUrl(id), { method: 'DELETE' })
export const testProvider = (id: string) => json<{ ok: boolean; message: string }>(`${providerUrl(id)}/test`, { method: 'POST' })

// ---- exhibits beyond the Lens pages

export const xTokenizer = (text: string) => post<TokenizerResult>('api/x/tokenizer', { text })
export const xAttention = (prompt: string, layer: number, head: number, position: number | null) =>
  post<AttentionResult>('api/x/attention', { prompt, layer, head, position })
export const xKvCache = (prompt: string, new_tokens: number) => post<KvCacheResult>('api/x/kvcache', { prompt, new_tokens })
export const xQuant = (prompt: string, per_row: boolean) => post<QuantResult>('api/x/quant', { prompt, per_row })
export const xLora = (body: { lines: string[]; probe: string; control: string; rank: number; steps: number }) =>
  post<LoraResult>('api/x/lora', body)
export const xSteering = (body: { prompt: string; plus: string; minus: string; layer: number; strength: number }) =>
  post<SteeringResult>('api/x/steering', body)
export const xPrompting = (provider: string, question: string, expected: string) =>
  post<PromptingResult>('api/x/prompting', { provider, question, expected })
export const xTraining = () => json<TrainingState>('api/x/training')
export const xTrainingStart = (config: TrainingConfig) => post<TrainingRun>('api/x/training', config)
export const xTrainingStop = () => json<TrainingState>('api/x/training', { method: 'DELETE' })
export const xSae = () => json<SaeState>('api/x/sae')
export const xSaeStart = (config: SaeConfig) => post<SaeRun>('api/x/sae', config)
export const xSaeStop = () => json<SaeState>('api/x/sae', { method: 'DELETE' })
export const xSaeFeature = (index: number) => json<SaeFeature>(`api/x/sae/features/${index}`)
