<script lang="ts">
  import { CLASS_INFO, exact, show, tok } from './format'
  import { app, selectDst } from './state.svelte'
  import Term from './Term.svelte'
  import type { Meta, Payload } from './types'

  let { p, meta }: { p: Payload; meta: Meta } = $props()

  const n = $derived(p.token_ids.length)
  const pattern = $derived(p.attention[app.layer][app.head])
  const info = $derived(meta.heads[app.layer][app.head])
  const cols = $derived(`84px repeat(${n},minmax(14px,1fr))`)
</script>

<section class="panel">
  <div>
    <div class="heading">
      <h2>L{app.layer} · H{app.head} · QK pattern</h2>
      <span class="small"><Term id="qk_circuit">QK circuit</Term></span>
      <span class="pill" style={info.class ? `background:${CLASS_INFO[info.class].color};color:#0e1116` : ''}>
        {info.class ? CLASS_INFO[info.class].label : 'Unclassified'}
      </span>
    </div>
    <p class="muted small">
      Where it looks. Row = the token doing the looking, column = the token looked at. Click a row label.
    </p>
  </div>
  <div class="scroll">
    <div class="rows" style={`min-width:${84 + n * 16}px`}>
      <div class="row" style={`grid-template-columns:${cols}`}>
        <span></span>
        {#each p.token_ids as _, j (j)}
          <span class="col mono">{j}</span>
        {/each}
      </div>
      {#each p.token_ids as id, i (i)}
        <div class="row" style={`grid-template-columns:${cols}`}>
          <button
            type="button"
            class={['rowlabel mono', { on: i === app.dst }]}
            title={exact(tok(p, id))}
            aria-pressed={i === app.dst}
            onclick={() => selectDst(i)}>{i} {show(tok(p, id))}</button>
          {#each pattern[i] as w, j (j)}
            <div
              class={['cell', { marked: i === app.dst && j === app.src }]}
              style={j > i ? 'background:transparent' : `background:rgba(230,237,243,${(0.06 + 0.94 * w).toFixed(3)})`}
              title={j > i ? '' : `${i} → ${j}: ${(w * 100).toFixed(1)}%`}
            ></div>
          {/each}
        </div>
      {/each}
    </div>
  </div>
</section>

<style>
  .pill { padding: 2px 10px; border-radius: 999px; background: var(--raised); font-size: 12px; font-weight: 600; }
  .rows { display: flex; flex-direction: column; gap: 2px; }
  .row { display: grid; gap: 2px; align-items: center; }
  .col { text-align: center; color: var(--muted); font-size: 10px; }
  .rowlabel {
    padding: 0 4px;
    min-height: 22px;
    height: 100%;
    border: none;
    border-radius: 4px;
    background: transparent;
    color: var(--muted);
    text-align: right;
    font-size: 11px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .rowlabel.on { background: var(--text); color: var(--bg); font-weight: 600; }
  .cell { aspect-ratio: 1; border-radius: 2px; }
  .cell.marked { box-shadow: 0 0 0 2px var(--panel), 0 0 0 4px var(--up); position: relative; z-index: 1; }
</style>
