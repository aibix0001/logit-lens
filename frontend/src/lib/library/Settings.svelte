<script lang="ts">
  import { getSettings } from '../api'
  import { href } from '../router.svelte'
  import type { SettingsData } from '../types'
  import ProviderForm from './ProviderForm.svelte'

  let data = $state<SettingsData | null>(null)
  let error = $state('')
  // the forms are built again after every change, so they show what is stored
  let version = $state(0)
  let preset = $state<{ name: string; base_url: string } | undefined>(undefined)

  // addresses taken from the public pages of the services
  const presets = [
    { name: 'OpenRouter', base_url: 'https://openrouter.ai/api/v1' },
    { name: 'EUrouter', base_url: 'https://api.eurouter.ai/v1' },
  ]

  async function load() {
    try {
      data = await getSettings()
      error = ''
    } catch (e) {
      error = e instanceof Error ? e.message : String(e)
    }
    version += 1
  }
  load()
</script>

<main class="page narrow">
  <section class="block">
    <h1>Settings</h1>
    {#if error}<p class="notice" role="alert">{error}</p>{/if}
  </section>

  {#if data}
    <section class="block">
      <h2>Where experiments run</h2>
      <p>
        On this host: <span class="mono">{data.local.model}</span> on {data.local.gpu ?? data.local.device}. Every exhibit
        runs here, except Prompting.
      </p>
    </section>

    <section class="block">
      <h2>Remote providers</h2>
      <p>
        A remote provider is a service with an OpenAI-compatible API. An exhibit that does not fit this host can run there
        instead; its page then names the provider and the model that produced its numbers. The exhibit
        <a href={href('x', 'prompting')}>Prompting</a> runs on a remote provider.
      </p>
      <p class="notice small">
        A key is stored on the server, in its data folder, and is never shown again. This app has no sign-in: everybody
        who can open it can use a stored key through an exhibit and can change these settings.
      </p>
      {#each data.providers as provider (provider.id)}
        {#key version}
          <ProviderForm {provider} onchange={load} />
        {/key}
      {:else}
        <p class="muted small">No provider is stored.</p>
      {/each}
      <p class="muted small">
        Test asks the provider for its list of models. It does not prove that the key is accepted: some providers give
        that list without a key.
      </p>
    </section>

    <section class="block">
      <h2>Add a provider</h2>
      <div class="presets">
        <span class="small muted">Fill in:</span>
        {#each presets as p (p.name)}
          <button type="button" onclick={() => ((preset = p), (version += 1))}>{p.name}</button>
        {/each}
        <button type="button" onclick={() => ((preset = undefined), (version += 1))}>Empty form</button>
      </div>
      {#key version}
        <ProviderForm provider={null} {preset} taken={data.providers.map((p) => p.id)} onchange={() => ((preset = undefined), load())} />
      {/key}
    </section>
  {/if}
</main>

<style>
  .presets { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .presets button { height: 32px; padding: 0 12px; border: 1px solid var(--line); border-radius: 999px; background: transparent; font-size: 12px; }
</style>
