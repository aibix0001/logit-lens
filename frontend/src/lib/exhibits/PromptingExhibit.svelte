<script lang="ts">
  import { getMeta, getSettings, xPrompting } from '../api'
  import { count } from '../format'
  import { href } from '../router.svelte'
  import type { PromptForm, PromptingResult, Provider } from '../types'
  import ExhibitFrame from './ExhibitFrame.svelte'

  let providers = $state<Provider[] | null>(null)
  let provider = $state('')
  let question = $state(
    'A bakery sells rolls in bags of 6. On Monday it sells 14 bags. On Tuesday it sells 9 bags and 5 single rolls. On Wednesday a café returns 2 full bags. How many rolls has the bakery sold in the end?',
  )
  let expected = $state('131')
  let maxChars = $state(0)
  let result = $state<PromptingResult | null>(null)
  let error = $state('')
  let loading = $state(false)

  getSettings()
    .then((s) => {
      providers = s.providers
      provider = s.providers.find((p) => p.model)?.id ?? s.providers[0]?.id ?? ''
    })
    .catch((e) => (error = (e as Error).message))
  getMeta()
    .then((m) => (maxChars = m.exhibits.prompting.max_question_chars))
    .catch(() => {})

  const chosen = $derived(providers?.find((p) => p.id === provider))
  const host = (url: string) => {
    try {
      return new URL(url).host
    } catch {
      return url
    }
  }

  async function ask(event: Event) {
    event.preventDefault()
    loading = true
    try {
      result = await xPrompting(provider, question, expected)
      error = ''
    } catch (e) {
      error = (e as Error).message
    } finally {
      loading = false
    }
  }

  const tokens = (v: number | null | undefined) => (v === null || v === undefined ? 'not reported' : count(v))
  const verdict = (f: PromptForm) => (f.error ? 'no answer' : f.matches === null || f.matches === undefined ? '' : f.matches ? 'matches' : 'does not match')
</script>

<ExhibitFrame id="prompting">
  {#if providers !== null && providers.length === 0}
    <section class="block">
      <p class="text">
        This exhibit needs a model that follows instructions, which GPT-2 small on this host does not. It runs on a remote provider,
        and none is stored yet. <a href={href('settings')}>Add a provider on the settings page</a>, with a model name, then come back.
      </p>
    </section>
  {:else if providers !== null}
    <section class="block">
      <form class="block" onsubmit={ask}>
        <label class="field">
          <span>Question{#if maxChars}&nbsp;(at most {count(maxChars)} characters){/if}</span>
          <textarea class="input" rows="3" bind:value={question}></textarea>
        </label>
        <div class="row">
          <label class="field">
            <span>Expected answer (optional)</span>
            <input class="input mono mid" bind:value={expected} autocomplete="off" spellcheck="false" />
          </label>
          <label class="field grow">
            <span>Provider and model</span>
            <select class="input" bind:value={provider}>
              {#each providers as p (p.id)}<option value={p.id}>{p.name} · {p.model || 'no model name'}</option>{/each}
            </select>
          </label>
          <button class="btn" type="submit" disabled={loading || !question.trim() || !chosen?.model}>{loading ? 'Waiting for the answers…' : 'Ask'}</button>
        </div>
      </form>
      <p class="notice small">
        Ask sends the question to {chosen ? host(chosen.base_url) : 'the provider'} three times, once in each prompt form. The provider
        may charge its account for these calls.{#if chosen && !chosen.model}
          This provider has no model name; <a href={href('settings')}>add one on the settings page</a>.{/if}
      </p>
      {#if error}<p class="error" role="alert">{error}</p>{/if}
    </section>
  {/if}

  {#if result}
    <section class="block">
      <h2>Three prompts, three answers</h2>
      <p class="muted small">
        Answered by <span class="mono">{result.provider.model}</span> at {host(result.provider.base_url)} (provider {result.provider.name}),
        without sampling, each answer limited to {result.max_tokens} tokens. Nothing on this page was computed on this host.
      </p>
      <div class="scroll">
        <table class="data">
          <thead>
            <tr><th>Prompt form</th>{#if expected.trim()}<th>Final answer</th>{/if}<th class="num">Tokens sent</th><th class="num">Tokens answered</th><th class="num">Time</th></tr>
          </thead>
          <tbody>
            {#each result.forms as f (f.id)}
              <tr>
                <td>{f.title}</td>
                {#if expected.trim()}<td>{verdict(f)}</td>{/if}
                <td class="num">{f.error ? '' : tokens(f.prompt_tokens)}</td>
                <td class="num">{f.error ? '' : tokens(f.completion_tokens)}</td>
                <td class="num">{f.ms === undefined ? '' : `${(f.ms / 1000).toFixed(1)} s`}</td>
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
      {#each result.forms as f (f.id)}
        <article class="form">
          <h3><a href={href('c', f.concept)}>{f.title}</a> <span class="muted small">{f.what}</span></h3>
          {#if f.error}
            <p class="error" role="alert">{f.error}</p>
          {:else}
            <p class="answer">{f.text}</p>
            {#if f.finish_reason === 'length'}<p class="muted small">The answer was cut off at the token limit.</p>{/if}
          {/if}
          <details>
            <summary class="small">The prompt as sent ({f.messages.length} {f.messages.length === 1 ? 'message' : 'messages'})</summary>
            <ol class="messages">
              {#each f.messages as m, i (i)}
                <li><span class="muted small role">{m.role}</span><span class="mono content">{m.content}</span></li>
              {/each}
            </ol>
          </details>
        </article>
      {/each}
      <p class="muted small">
        Token counts and the model name are what the provider reports. "Matches" means that the expected answer stands in the final
        answer as text (after "Answer:" where the model wrote that); such a comparison can be fooled. One question shows how the prompt
        forms differ. It does not measure which form is better: that takes many questions.
      </p>
    </section>
  {/if}
</ExhibitFrame>

<style>
  .grow { flex: 1 1 260px; }
  .mid { width: 180px; }
  .notice { max-width: 80ch; }
  h3 { margin: 0; font-size: 15px; font-weight: 600; display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 10px; }
  h3 span { font-weight: 400; }
  .form { display: flex; flex-direction: column; gap: 8px; padding: 14px 16px; border: 1px solid var(--line); border-radius: 10px; background: var(--panel); min-width: 0; }
  .answer { margin: 0; white-space: pre-wrap; overflow-wrap: anywhere; line-height: 1.55; max-width: 85ch; }
  .messages { margin: 8px 0 0; padding: 0; list-style: none; display: flex; flex-direction: column; gap: 6px; }
  .messages li { display: grid; grid-template-columns: 72px 1fr; gap: 8px; }
  .content { white-space: pre-wrap; overflow-wrap: anywhere; font-size: 12px; }
  summary { cursor: pointer; }
</style>
