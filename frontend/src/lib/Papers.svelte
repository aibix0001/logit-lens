<script lang="ts">
  import { app } from './state.svelte'

  const concept = $derived(app.concepts.find((c) => c.id === app.topic) ?? app.concepts[0])
</script>

<aside aria-label="Paper references">
  <div class="top">
    <h2>Where is this explained?</h2>
    <button type="button" class="close" onclick={() => (app.helpOpen = false)}>Close</button>
  </div>
  <div class="chips">
    {#each app.concepts as c (c.id)}
      <button type="button" class={['chip', { on: c.id === concept?.id }]} aria-pressed={c.id === concept?.id} onclick={() => (app.topic = c.id)}>
        {c.term}
      </button>
    {/each}
  </div>
  {#if concept}
    <div class="body">
      <h3>{concept.term}</h3>
      <p class="summary">{concept.summary}</p>
      <p>{concept.definition}</p>
    </div>
    <div class="refs">
      {#each concept.references as r (r.url)}
        <div class="ref">
          <span class="paper">{r.paper}</span>
          <span class="muted small">
            {r.organisation}, {r.year}{#if !r.anthropic}<span class="tag">not Anthropic</span>{/if}
          </span>
          <span class="small">Section: <span class="mono">{r.section}</span></span>
          <span class="small">{r.covers}</span>
          <a class="small" href={r.url} target="_blank" rel="noopener noreferrer">Open this section</a>
        </div>
      {/each}
    </div>
  {/if}
  <p class="muted small">
    Definitions are paraphrased. Every link and section heading was checked against the paper
    (python -m lens verify-concepts).
  </p>
</aside>

<style>
  aside {
    position: fixed;
    top: 0;
    right: 0;
    bottom: 0;
    z-index: 30;
    width: 400px;
    max-width: 100%;
    padding: 16px;
    background: var(--panel);
    border-left: 1px solid var(--line);
    box-shadow: -16px 0 40px rgba(0, 0, 0, 0.5);
    display: flex;
    flex-direction: column;
    gap: 14px;
    overflow-y: auto;
  }
  .top { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .close { height: 36px; padding: 0 14px; border: 1px solid var(--line); border-radius: 6px; background: transparent; }
  .chips { display: flex; flex-wrap: wrap; gap: 6px; }
  .chip { min-height: 30px; padding: 0 10px; border: 1px solid var(--line); border-radius: 999px; background: transparent; font-size: 12px; }
  .chip.on { background: var(--text); color: var(--bg); }
  .body { display: flex; flex-direction: column; gap: 6px; font-size: 13px; }
  .summary { font-weight: 600; }
  .refs { display: flex; flex-direction: column; gap: 8px; }
  .ref { padding: 10px 12px; border: 1px solid var(--line); border-radius: 8px; display: flex; flex-direction: column; gap: 4px; }
  .paper { font-size: 13px; font-weight: 600; }
  .tag { margin-left: 8px; padding: 1px 8px; border: 1px dashed var(--muted); border-radius: 999px; }
</style>
