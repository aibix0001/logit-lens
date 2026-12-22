// The page is chosen by the part of the address after "#/", so the built files can be
// served from any host and path and every page has a link.

function parse(): string[] {
  const path = location.hash.replace(/^#\/?/, '')
  return path ? path.split('/').filter(Boolean).map(decodeURIComponent) : []
}

export const route = $state({ parts: parse() })

window.addEventListener('hashchange', () => {
  const before = route.parts
  route.parts = parse()
  // a new page starts at its top; the pages of one exhibit keep the place
  const sameExhibit = before[0] === 'x' && route.parts[0] === 'x' && before[1] === route.parts[1]
  if (!sameExhibit) window.scrollTo(0, 0)
})

export const href = (...parts: string[]) => '#/' + parts.map(encodeURIComponent).join('/')
export const conceptHref = (id: string) => href('c', id)
export const wingHref = (id: string) => href('wing', id)
/** An exhibit id is its path: "lens/gen" is the page #/x/lens/gen. */
export const exhibitHref = (id: string) => href('x', ...id.split('/'))
export const go = (to: string) => {
  location.hash = to
}
