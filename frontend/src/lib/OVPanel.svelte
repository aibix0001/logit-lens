<script lang="ts">
  import { exact, headPush, pct, show, signed, sourcePush, strength, tok } from './format'
  import Help from './Help.svelte'
  import { app } from './state.svelte'
  import Term from './Term.svelte'
  import type { Meta, Payload } from './types'

  let { p, meta }: { p: Payload; meta: Meta } = $props()
  const MAX_SOURCES = 8

  const row = $derived(p.attention[app.layer][app.head][app.dst])
  const sources = $derived(
    row
      .map((w, j) => ({ w, j }))
      .filter((s) => s.j <= app.dst)
      .sort((a, b) => b.w - a.w)
      .slice(0, MAX_SOURCES),
  )
  const push = $derived(sourcePush(p, app.layer, app.head, app.dst, app.src))
  const total = $derived(headPush(p, app.layer, app.head, app.dst))
  const small = $derived(meta.thresholds.display.small_direct_effect)
  const scaleMax = $derived(Math.max(strength(push), 1e-9))
  const bar = (v: number) => `${Math.max(2, Math.round((Math.abs(v) / scaleMax) * 100))}%`
  const srcText = $derived(show(tok(p, p.token_ids[app.src])))
</script>

<section class="panel">
  <div>
    <div class="heading">
      <h2>From “{show(tok(p, p.token_ids[app.dst]))}” · position {app.dst}</h2>
      <Help topic="attention_pattern" />
    </div>
    <p class="muted small">
      Sources ranked by attention{app.dst + 1 > MAX_SOURCES ? `, top ${MAX_SOURCES} of ${app.dst + 1}` : ''}. Pick
      one to see what it writes.
    </p>
  </div>

  <div class="sources">
    {#each sources as s (s.j)}
      <button
        type="button"
        class={['source', { on: s.j === app.src }]}
        aria-pressed={s.j === app.src}
        title={exact(tok(p, p.token_ids[s.j]))}
        onclick={() => (app.src = s.j)}
      >
        <span class="name mono">{show(tok(p, p.token_ids[s.j]))} <span class="muted pos">pos {s.j}</span></span>
        <span class="track"><span class="fill" style={`width:${Math.max(2, Math.round(s.w * 100))}%`}></span></span>
        <span class="mono small w">{pct(s.w)}</span>
      </button>
    {/each}
  </div>

  <div class="ov">
    <div>
      <div class="heading">
        <h3>OV · what “{srcText}” writes here</h3>
        <span class="small"><Term id="ov_circuit">OV circuit</Term></span>
      </div>
      <p class="muted mono small">
        {row[app.src].toFixed(2)} attention × OV({srcText}) → final norm → unembed
      </p>
    </div>
    <div class="cols">
      <div class="col">
        <h4 class="up">Pushed up</h4>
        {#each push.up as u (u.id)}
          <div class="item">
            <div class="line mono small"><span title={`${exact(u.raw)} · token ${u.id}`}>{u.text}</span><span class="up">{signed(u.value)}</span></div>
            <div class="bar" style={`width:${bar(u.value)};background:var(--up)`}></div>
          </div>
        {/each}
      </div>
      <div class="col">
        <h4 class="down">Pushed down</h4>
        {#each push.down as d (d.id)}
          <div class="item">
            <div class="line mono small"><span title={`${exact(d.raw)} · token ${d.id}`}>{d.text}</span><span class="down">{signed(d.value)}</span></div>
            <div class="bar" style={`width:${bar(d.value)};background:var(--down)`}></div>
          </div>
        {/each}
      </div>
    </div>

    {#if strength(push) < small}
      <p class="notice small">
        Small direct effect from this source: no token moves by more than {small} logits (largest change
        {strength(push).toFixed(2)}).
      </p>
    {/if}
    {#if strength(total) < small}
      <p class="notice small">
        The whole head has a small direct effect at this position (largest change {strength(total).toFixed(2)}
        logits). If it matters here, it works through later heads:
        <Term id="composition">composition</Term>
      </p>
    {/if}

    <p class="muted small">
      Numbers are the <Term id="direct_logit_effect">direct logit effect</Term> per output token, relative to the
      average over all tokens. All sources added up = the head's total push at this position: ↑{total.up[0].text}
      {signed(total.up[0].value)}, ↓{total.down[0].text}
      {signed(total.down[0].value)}.
    </p>
  </div>
</section>

<style>
  .sources { display: flex; flex-direction: column; gap: 4px; }
  .source {
    min-height: 40px;
    padding: 0 10px;
    border: 1px solid var(--line);
    border-radius: 6px;
    background: transparent;
    display: flex;
    align-items: center;
    gap: 10px;
    text-align: left;
  }
  .source.on { background: var(--raised); border-color: var(--text); }
  .name { flex: 0 0 110px; font-size: 13px; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .pos { font-weight: 400; font-size: 10px; }
  .track { flex: 1; height: 8px; background: var(--bg); border-radius: 4px; overflow: hidden; }
  .fill { display: block; height: 8px; background: var(--text); border-radius: 4px; }
  .w { flex: 0 0 40px; text-align: right; }
  .ov { border-top: 1px solid var(--line); padding-top: 12px; display: flex; flex-direction: column; gap: 10px; }
  .cols { display: flex; flex-wrap: wrap; gap: 16px; }
  .col { flex: 1 1 130px; min-width: 0; display: flex; flex-direction: column; gap: 6px; }
  h4 { font-size: 12px; font-weight: 600; }
  .item { display: flex; flex-direction: column; gap: 3px; }
  .line { display: flex; justify-content: space-between; gap: 8px; }
  .bar { height: 6px; border-radius: 3px; }
  .notice { padding: 8px 10px; border: 1px solid var(--line); border-radius: 6px; }
</style>
