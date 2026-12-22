<script lang="ts">
  import AttentionExhibit from './lib/exhibits/AttentionExhibit.svelte'
  import KvCacheExhibit from './lib/exhibits/KvCacheExhibit.svelte'
  import LoraExhibit from './lib/exhibits/LoraExhibit.svelte'
  import PromptingExhibit from './lib/exhibits/PromptingExhibit.svelte'
  import QuantExhibit from './lib/exhibits/QuantExhibit.svelte'
  import SaeExhibit from './lib/exhibits/SaeExhibit.svelte'
  import SteeringExhibit from './lib/exhibits/SteeringExhibit.svelte'
  import TrainingExhibit from './lib/exhibits/TrainingExhibit.svelte'
  import LensExhibit from './lib/exhibits/LensExhibit.svelte'
  import TokenizerExhibit from './lib/exhibits/TokenizerExhibit.svelte'
  import CardPage from './lib/library/CardPage.svelte'
  import Exhibits from './lib/library/Exhibits.svelte'
  import Home from './lib/library/Home.svelte'
  import { lib, loadIndex } from './lib/library/library.svelte'
  import Search from './lib/library/Search.svelte'
  import Settings from './lib/library/Settings.svelte'
  import WingPage from './lib/library/WingPage.svelte'
  import { route } from './lib/router.svelte'

  loadIndex()

  const page = $derived(route.parts[0] ?? '')
  const section = $derived(page === 'x' ? 'x' : page === 'settings' ? 'settings' : 'library')
</script>

<header class="top">
  <a class="brand" href="#/"><img src="./favicon.svg" alt="" width="22" height="22" />Lens</a>
  <nav aria-label="Main">
    <a class={{ on: section === 'library' }} href="#/" aria-current={section === 'library' ? 'true' : undefined}>Library</a>
    <a class={{ on: section === 'x' }} href="#/x" aria-current={section === 'x' ? 'true' : undefined}>Exhibits</a>
    <a class={{ on: section === 'settings' }} href="#/settings" aria-current={section === 'settings' ? 'true' : undefined}>Settings</a>
  </nav>
  <Search />
</header>

{#if lib.error}
  <p class="notice top-notice" role="alert">The library could not be loaded: {lib.error}</p>
{/if}

{#if page === ''}
  <Home />
{:else if page === 'wing' && route.parts.length === 2}
  <WingPage id={route.parts[1]} />
{:else if page === 'c' && route.parts.length === 2}
  <CardPage id={route.parts[1]} />
{:else if page === 'x' && route.parts.length === 1}
  <Exhibits />
{:else if page === 'x' && route.parts[1] === 'lens' && route.parts.length === 3}
  <LensExhibit view={route.parts[2]} />
{:else if page === 'x' && route.parts.length === 2 && route.parts[1] === 'tokenizer'}
  <TokenizerExhibit />
{:else if page === 'x' && route.parts.length === 2 && route.parts[1] === 'attention'}
  <AttentionExhibit />
{:else if page === 'x' && route.parts.length === 2 && route.parts[1] === 'kvcache'}
  <KvCacheExhibit />
{:else if page === 'x' && route.parts.length === 2 && route.parts[1] === 'quant'}
  <QuantExhibit />
{:else if page === 'x' && route.parts.length === 2 && route.parts[1] === 'lora'}
  <LoraExhibit />
{:else if page === 'x' && route.parts.length === 2 && route.parts[1] === 'training'}
  <TrainingExhibit />
{:else if page === 'x' && route.parts.length === 2 && route.parts[1] === 'steering'}
  <SteeringExhibit />
{:else if page === 'x' && route.parts.length === 2 && route.parts[1] === 'prompting'}
  <PromptingExhibit />
{:else if page === 'x' && route.parts.length === 2 && route.parts[1] === 'sae'}
  <SaeExhibit />
{:else if page === 'settings' && route.parts.length === 1}
  <Settings />
{:else}
  <main class="page"><p>There is no page with this address. <a href="#/">Back to the library</a></p></main>
{/if}

<style>
  .top { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 16px; padding: 10px 24px; border-bottom: 1px solid var(--line); background: var(--panel); }
  .brand { display: flex; align-items: center; gap: 8px; font-size: 18px; font-weight: 600; letter-spacing: 0.02em; text-decoration: none; }
  nav { display: flex; gap: 4px; flex: 1; }
  nav a { padding: 8px 12px; border-radius: 6px; color: var(--muted); text-decoration: none; }
  nav a.on { background: var(--raised); color: var(--text); font-weight: 600; }
  .top-notice { margin: 16px 24px 0; }
</style>
