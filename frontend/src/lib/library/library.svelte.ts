import { getLibrary } from '../api'
import type { LibraryIndex } from '../types'

// The index of the library: wings, exhibits and one line per concept. It is loaded once.
export const lib = $state({ index: null as LibraryIndex | null, error: '' })

let asked = false

export async function loadIndex() {
  if (asked) return
  asked = true
  lib.error = ''
  try {
    lib.index = await getLibrary()
  } catch (e) {
    asked = false
    lib.error = e instanceof Error ? e.message : String(e)
  }
}

/** Counts of a list of concepts, for the lines under a title. */
export function counts(index: LibraryIndex, ids: string[]) {
  let written = 0
  let live = 0
  for (const id of ids) {
    if (index.concepts[id].status === 'card') written += 1
    if (index.concepts[id].exhibit) live += 1
  }
  return { all: ids.length, written, live }
}

export const plural = (n: number, one: string, many = one + 's') => `${n.toLocaleString('en-US')} ${n === 1 ? one : many}`

/** "12 concepts · 3 written · 1 with a live exhibit" */
export function countLine(n: { all: number; written: number; live: number }) {
  return `${plural(n.all, 'concept')} · ${n.written} written` + (n.live ? ` · ${n.live} with a live exhibit` : '')
}

/** A title inside a sentence: "Byte-pair encoding" becomes "byte-pair encoding", "BERT" stays. */
export function inSentence(title: string) {
  return /^[A-Z][a-z]/.test(title) ? title[0].toLowerCase() + title.slice(1) : title
}
