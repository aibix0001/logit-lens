<script lang="ts">
  import { getMeta, xTokenizer } from '../api'
  import { showPiece, visible } from '../format'
  import type { Piece, TokenizerResult } from '../types'
  import ExhibitFrame from './ExhibitFrame.svelte'

  let text = $state('Tokenization turns text into numbers. Unbelievably, a naïve café costs more tokens than a plain one!')
  let result = $state<TokenizerResult | null>(null)
  let shownText = $state('') // the text the result belongs to
  let error = $state('')
  let maxChars = $state(0)
  let selected = $state(-1)
  let timer: ReturnType<typeof setTimeout> | undefined
  let serial = 0

  async function run() {
    const mine = ++serial
    const sent = text
    if (!sent) {
      result = null
      error = ''
      return
    }
    try {
      const answer = await xTokenizer(sent)
      if (mine !== serial) return
      // first result: open the word with the most merges; later: keep the place if it exists
      if (selected < 0 || selected >= answer.words.length) {
        selected = answer.words.reduce((best, w, i) => (w.steps.length > answer.words[best].steps.length ? i : best), 0)
      }
      result = answer
      shownText = sent
      error = ''
    } catch (e) {
      if (mine === serial) error = (e as Error).message
    }
  }

  // the tokenizer runs no model, so the page follows the typing
  function changed() {
    clearTimeout(timer)
    timer = setTimeout(run, 250)
  }

  getMeta()
    .then((m) => (maxChars = m.exhibits.tokenizer_max_chars))
    .catch(() => {})
  run()

  const word = $derived(result && selected >= 0 ? result.words[selected] : undefined)
  const wordText = $derived(word ? visible(shownText.slice(word.start, word.end)) : '')
  const same = (a: Piece, b: Piece[]) => a.bytes.join() === b.flatMap((p) => p.bytes).join()
  const n = (v: number) => v.toLocaleString('en-US')
</script>

<ExhibitFrame id="tokenizer">
  <section class="block">
    <label class="field">
      <span>Text{#if maxChars}&nbsp;· {text.length} of at most {maxChars} characters{/if}</span>
      <textarea class="input" rows="3" bind:value={text} oninput={changed} spellcheck="false"></textarea>
    </label>
    {#if error}<p class="error" role="alert">{error}</p>{/if}
  </section>

  {#if result}
    <section class="block" aria-live="polite">
      <h2>{n(result.tokens)} tokens</h2>
      <p class="muted small">
        {n(result.chars)} characters&nbsp;· {n(result.bytes)} bytes&nbsp;· {n(result.tokens)} tokens. Each box is one token with its
        number in the vocabulary. <span class="mono">␣</span> is a space. Boxes that touch belong to one word. Select a word to see
        how it is built.
      </p>
      <ul class="words">
        {#each result.words as w, i (i)}
          <li>
            <button type="button" class={['word', { on: i === selected }]} aria-pressed={i === selected} onclick={() => (selected = i)}>
              {#each w.pieces as p, j (j)}
                <span class={['piece', { raw: p.text === null }]}>
                  <span class="mono">{showPiece(p)}</span>
                  <span class="id mono">{p.id}</span>
                </span>
              {/each}
            </button>
          </li>
        {/each}
      </ul>
      {#if result.agrees}
        <p class="muted small">
          Check: the merges replayed for this page give exactly the tokens that the tokenizer of the model returns for this text.
        </p>
      {:else}
        <p class="error" role="alert">
          The merges replayed for this page do not give the tokens of the model's tokenizer for this text. The steps below are not
          reliable for it.
        </p>
      {/if}
    </section>

    {#if word}
      <section class="block">
        <h2>How <span class="mono">{wordText}</span> becomes {word.pieces.length === 1 ? 'one token' : `${word.pieces.length} tokens`}</h2>
        <p class="text">
          The word starts as its bytes. The tokenizer knows {n(result.merges)} merges, numbered in the order in which they were learned:
          merge 1 joined the most frequent pair of the training text. At every step, the pair with the lowest merge number among the
          neighbours is joined. When no neighbouring pair is in the list, the symbols that are left are the tokens.
        </p>
        <div class="scroll">
          <table class="data">
            <thead>
              <tr><th>Step</th><th>Merge</th><th>Symbols after the step</th></tr>
            </thead>
            <tbody>
              <tr>
                <td>Start</td>
                <td class="muted">{word.symbols.length} {word.symbols.length === 1 ? 'byte' : 'bytes'}</td>
                <td>
                  <span class="symbols">
                    {#each word.symbols as s, j (j)}<span class={['sym mono', { raw: s.text === null }]}>{showPiece(s)}</span>{/each}
                  </span>
                </td>
              </tr>
              {#each word.steps as step, k (k)}
                <tr>
                  <td>{k + 1}</td>
                  <td>
                    <span class="mono">{showPiece(step.pair[0])}</span> + <span class="mono">{showPiece(step.pair[1])}</span>
                    <span class="muted small">&nbsp;merge {n(step.rank + 1)}</span>
                  </td>
                  <td>
                    <span class="symbols">
                      {#each step.symbols as s, j (j)}
                        <span class={['sym mono', { raw: s.text === null, fresh: same(s, step.pair) }]}>{showPiece(s)}</span>
                      {/each}
                    </span>
                  </td>
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
        <p class="muted small">
          {#if word.steps.length === 0 && word.symbols.length === 1}
            A single byte: there is nothing to merge.
          {:else if word.steps.length === 0}
            No pair of these bytes is in the merge list, so every byte stays a token of its own.
          {:else}
            Result: {word.pieces.map((p) => `${showPiece(p)} (${p.id})`).join(', ')}. A symbol on a dotted line is shown as bytes in
            hexadecimal: it is part of a character that takes more than one byte.
          {/if}
        </p>
      </section>
    {/if}

    <section class="block">
      <h2>What to try</h2>
      <p class="text">
        Put a space in front of a word, or remove it: the token and its number change. Type a rare or invented word and watch it fall
        into pieces. Type a letter with an accent, an emoji or a word in another script: one character becomes several bytes. Type a
        long number and see where it is cut.
      </p>
      <p class="muted small">
        The vocabulary of this model has {n(result.vocab)} entries: 256 single bytes, {n(result.merges)} merged symbols and one
        special token for the end of a text.
      </p>
    </section>
  {/if}
</ExhibitFrame>

<style>
  .words { margin: 0; padding: 0; list-style: none; display: flex; flex-wrap: wrap; gap: 8px 6px; }
  .word { display: flex; gap: 2px; padding: 0; border: 2px solid transparent; border-radius: 8px; background: transparent; }
  .word.on { border-color: var(--up); }
  .piece { display: flex; flex-direction: column; align-items: center; gap: 2px; min-width: 28px; padding: 6px 8px; background: var(--raised); font-size: 13px; }
  .piece:first-child { border-radius: 6px 0 0 6px; }
  .piece:last-child { border-radius: 0 6px 6px 0; }
  .piece:only-child { border-radius: 6px; }
  .piece.raw, .sym.raw { border: 1px dotted var(--muted); }
  .id { font-size: 10px; color: var(--muted); }
  .symbols { display: flex; flex-wrap: wrap; gap: 4px; }
  .sym { padding: 3px 7px; border-radius: 5px; background: var(--raised); font-size: 13px; }
  .sym.fresh { outline: 2px solid var(--up); }
</style>
