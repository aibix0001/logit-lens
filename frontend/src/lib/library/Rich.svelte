<script lang="ts">
  import { conceptHref } from '../router.svelte'
  import { inSentence, lib } from './library.svelte'

  // Text of a card: paragraphs separated by an empty line. [[concept-id]] and
  // [[concept-id|words]] link to another card, `words` are set as code.
  let { text }: { text: string } = $props()

  type Part = { kind: 'text' | 'code'; text: string } | { kind: 'link'; text: string; id: string }

  function parts(paragraph: string): Part[] {
    const out: Part[] = []
    const rx = /\[\[([a-z0-9-]+)(?:\|([^\]]+))?\]\]|`([^`]+)`/g
    let last = 0
    for (const m of paragraph.matchAll(rx)) {
      if (m.index > last) out.push({ kind: 'text', text: paragraph.slice(last, m.index) })
      if (m[3] !== undefined) out.push({ kind: 'code', text: m[3] })
      else {
        const known = lib.index?.concepts[m[1]]
        const words = m[2] ?? (known ? inSentence(known.title) : m[1])
        out.push(known ? { kind: 'link', text: words, id: m[1] } : { kind: 'text', text: words })
      }
      last = m.index + m[0].length
    }
    if (last < paragraph.length) out.push({ kind: 'text', text: paragraph.slice(last) })
    return out
  }

  const paragraphs = $derived(
    text
      .split(/\n\s*\n/)
      .map((p) => p.replace(/\s*\n\s*/g, ' ').trim())
      .filter(Boolean)
      .map(parts),
  )
</script>

{#each paragraphs as paragraph, i (i)}
  <p>
    {#each paragraph as part, j (j)}{#if part.kind === 'link'}<a href={conceptHref(part.id)}>{part.text}</a>{:else if part.kind === 'code'}<code>{part.text}</code>{:else}{part.text}{/if}{/each}
  </p>
{/each}
