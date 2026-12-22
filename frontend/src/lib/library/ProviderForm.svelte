<script lang="ts">
  import { untrack } from 'svelte'
  import { deleteProvider, saveProvider, testProvider } from '../api'
  import type { Provider } from '../types'

  // One remote provider: an existing one, or the form for a new one (provider = null).
  let {
    provider,
    taken = [],
    preset,
    onchange,
  }: { provider: Provider | null; taken?: string[]; preset?: { name: string; base_url: string }; onchange: () => void } = $props()

  // the fields start from the stored entry; the parent builds this form again when the entry changes
  const start = untrack(() => ({ name: provider?.name ?? preset?.name ?? '', url: provider?.base_url ?? preset?.base_url ?? '', model: provider?.model ?? '' }))
  let name = $state(start.name)
  let baseUrl = $state(start.url)
  let model = $state(start.model)
  let key = $state('')
  let note = $state('')
  let bad = $state(false)
  let busy = $state(false)
  let sure = $state(false)

  const slug = (s: string) => s.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '')
  const id = $derived(provider?.id ?? slug(name))
  // the server drops a stored key when the address changes
  const moved = $derived(!!provider?.key_set && baseUrl.trim().replace(/\/+$/, '') !== provider.base_url)

  async function attempt(work: () => Promise<string>) {
    busy = true
    bad = false
    note = ''
    try {
      note = await work()
    } catch (e) {
      bad = true
      note = e instanceof Error ? e.message : String(e)
    } finally {
      busy = false
    }
  }

  function save(event: SubmitEvent) {
    event.preventDefault()
    sure = false
    if (!provider && !id) {
      bad = true
      note = 'The name must contain a letter or a digit.'
      return
    }
    if (!provider && taken.includes(id)) {
      bad = true
      note = 'A provider with this name exists already.'
      return
    }
    attempt(async () => {
      await saveProvider(id, { name, base_url: baseUrl, model, ...(key ? { api_key: key } : {}) })
      key = ''
      onchange()
      return 'Saved.'
    })
  }

  const removeKey = () =>
    attempt(async () => {
      await saveProvider(id, { name, base_url: baseUrl, model, api_key: '' })
      onchange()
      return 'The stored key was removed.'
    })

  const test = () =>
    attempt(async () => {
      const result = await testProvider(id)
      bad = !result.ok
      return result.message
    })

  function remove() {
    if (!sure) {
      sure = true
      return
    }
    attempt(async () => {
      await deleteProvider(id)
      onchange()
      return ''
    })
  }
</script>

<form class="provider" onsubmit={save}>
  <label>
    <span class="small muted">Name</span>
    <input bind:value={name} required maxlength="60" autocomplete="off" />
  </label>
  <label class="wide">
    <span class="small muted">Address of the API</span>
    <input class="mono" bind:value={baseUrl} required placeholder="https://…/v1" autocomplete="off" spellcheck="false" />
  </label>
  <label>
    <span class="small muted">Default model (optional)</span>
    <input class="mono" bind:value={model} autocomplete="off" spellcheck="false" />
  </label>
  <label>
    <span class="small muted">API key</span>
    <input
      class="mono"
      type="password"
      bind:value={key}
      autocomplete="off"
      placeholder={provider?.key_set ? 'A key is stored. Leave empty to keep it.' : 'No key stored'}
    />
  </label>
  {#if moved && !key}
    <p class="small wide warn">Changing the address removes the stored key. Enter the key again.</p>
  {/if}
  <div class="buttons wide">
    <button type="submit" class="primary" disabled={busy}>{provider ? 'Save' : 'Add provider'}</button>
    {#if provider}
      <button type="button" disabled={busy} onclick={test} title="Asks the saved entry for its list of models">Test</button>
      {#if provider.key_set}<button type="button" disabled={busy} onclick={removeKey}>Remove the stored key</button>{/if}
      <button type="button" disabled={busy} onclick={remove}>{sure ? 'Really remove this provider?' : 'Remove'}</button>
    {/if}
    <span class={['small', { warn: bad }]} role="status">{note}</span>
  </div>
</form>

<style>
  .provider { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px 12px; padding: 12px; border: 1px solid var(--line); border-radius: 8px; background: var(--panel); }
  label { display: flex; flex-direction: column; gap: 4px; min-width: 0; }
  .wide { grid-column: 1 / -1; }
  input { height: 38px; min-width: 0; padding: 0 10px; background: var(--bg); border: 1px solid var(--line); border-radius: 6px; font-size: 13px; }
  .buttons { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  button { height: 36px; padding: 0 14px; border: 1px solid var(--line); border-radius: 6px; background: transparent; }
  button.primary { background: var(--text); color: var(--bg); border: none; font-weight: 600; }
  button:disabled { opacity: 0.6; cursor: default; }
  .warn { color: var(--down); }
</style>
