import type { Card, Concept, LibraryIndex, Meta, Payload, Provider, Sampling, SettingsData, StepResult } from './types'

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
