import type { Concept, Meta, Payload } from './types'

// All URLs are relative to the page, so the front end works on any host and path.
async function json<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init)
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
export const runPrompt = (prompt: string) =>
  json<Payload>('api/run', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ prompt }),
  })
