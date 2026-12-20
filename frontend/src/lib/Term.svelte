<script lang="ts">
  import type { Snippet } from 'svelte'
  import Help from './Help.svelte'
  import { app } from './state.svelte'

  // A key term: hovering shows its one-line definition, the button opens the sidebar.
  let { id, children }: { id: string; children: Snippet } = $props()
  const concept = $derived(app.concepts.find((c) => c.id === id))
</script>

<span class="wrap"
  ><span class="term">{@render children()}</span>{#if concept}<span class="tip" role="tooltip">{concept.summary}</span>{/if}
  <Help topic={id} /></span
>

<style>
  .wrap { position: relative; white-space: nowrap; }
  .term { border-bottom: 1px dotted var(--muted); cursor: help; }
  .tip {
    display: none;
    position: absolute;
    left: 0;
    top: calc(100% + 6px);
    z-index: 20;
    width: max-content;
    max-width: 280px;
    padding: 6px 10px;
    border: 1px solid var(--line);
    border-radius: 6px;
    background: var(--bg);
    color: var(--text);
    font-family: Inter, system-ui, sans-serif;
    font-size: 12px;
    font-weight: 400;
    white-space: normal;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.5);
  }
  .term:hover + .tip, .wrap:focus-within .tip { display: block; }
</style>
