import { xnEngine, lowerBound } from './autocomplete_xn';
import { log } from './logger';
import { gradioApp, onAfterUiUpdate, onOptionsChanged, executeCallbacks, optionsChangedCallbacks } from './script';
import { timer } from './timers';
import { updateInput } from './ui';

/*
 * Tag autocomplete for SD.Next prompt textareas.
 *
 * Ported from Enso's CodeMirror-based autocomplete (autocomplete.ts).
 * Uses binary search on sorted tag arrays for O(log n) prefix lookup,
 * with substring fallback for 4+ char queries.
 */

// -- Category colors (unified 14-category scheme) --

const CATEGORY_COLORS = {
  0: '#0075f8', // general
  1: '#cc0000', // artist
  2: '#ff4500', // studio
  3: '#9900ff', // copyright
  4: '#00ab2c', // character
  5: '#ed5d1f', // species
  6: '#8a66ff', // genre
  7: '#00cccc', // medium
  8: '#6b7280', // meta
  9: '#228b22', // lore
  10: '#e67e22', // lens
  11: '#f1c40f', // lighting
  12: '#1abc9c', // composition
  13: '#e84393', // color
};

const CATEGORY_NAMES = {
  0: 'general',
  1: 'artist',
  2: 'studio',
  3: 'copyright',
  4: 'character',
  5: 'species',
  6: 'genre',
  7: 'medium',
  8: 'meta',
  9: 'lore',
  10: 'lens',
  11: 'lighting',
  12: 'composition',
  13: 'color',
};

// Glyph + color per result kind. Renders in place of the category dot for non-tag results.
const KIND_GLYPHS = {
  tag: { glyph: '●', color: null }, // color pulled from tag category
  lora: { glyph: '◆', color: '#8a66ff' },
  embed: { glyph: '▲', color: '#1abc9c' },
  wildcard: { glyph: '★', color: '#f1c40f' },
};

let active = false;

interface TagResult {
  name: string;
  display: string;
  category: number | string;
  count: number;
  aliases?: string[];
  matchedVia?: 'alias' | 'translation';
  matchedAlias?: string;
  matchedTerm?: string;
}

// -- Utilities (ported from Enso) --

/** Format post count as abbreviated string. */
function formatCount(count: number): string {
  if (count >= 1_000_000) return `${(count / 1_000_000).toFixed(1)}M`;
  if (count >= 1_000) return `${Math.round(count / 1_000)}k`;
  return String(count);
}

/**
 * Estimate viewport Y of the bottom of the caret line using a persistent
 * offscreen mirror div. Styles and width are re-read from the textarea on
 * every call so resized textareas are handled correctly.
 */
let caretMirror: HTMLDivElement | null = null;
let caretMarker: HTMLSpanElement | null = null;
const MIRROR_PROPS = ['fontFamily', 'fontSize', 'fontWeight', 'fontStyle',
  'lineHeight', 'letterSpacing', 'wordSpacing', 'textTransform',
  'padding', 'border', 'boxSizing'];

function caretViewportY(textarea: HTMLTextAreaElement): number {
  if (!caretMirror) {
    caretMirror = document.createElement('div');
    caretMirror.className = 'autocomplete-mirror';
    caretMirror.style.whiteSpace = 'pre-wrap';
    caretMirror.style.wordWrap = 'break-word';
    caretMirror.style.position = 'absolute';
    caretMirror.style.left = '-9999px';
    caretMirror.style.overflow = 'hidden';
    caretMarker = document.createElement('span');
    caretMarker.textContent = '\u200b';
    document.body.appendChild(caretMirror);
  }
  const cs = getComputedStyle(textarea);
  for (const p of MIRROR_PROPS) caretMirror.style[p] = cs[p];
  caretMirror.style.width = `${textarea.offsetWidth}px`;
  caretMirror.textContent = textarea.value.substring(0, textarea.selectionStart);
  caretMirror.appendChild(caretMarker);
  const offset = caretMarker.offsetTop + caretMarker.offsetHeight;
  return textarea.getBoundingClientRect().top + offset - textarea.scrollTop;
}

// -- TagIndex --

class TagIndex {
  categories: Record<string, { name?: string; color?: string }>;
  tags: TagResult[];
  aliasEntries: { name: string; display: string; tag: TagResult }[];
  translations: Map<string, { canonical: string; foreign: string }>;
  tagByName: Map<string, TagResult>;
  translationEntries: { name: string; foreign: string; canonical: string }[];

  constructor(data: any) {
    this.categories = data.categories || {};
    // Tuples are [name, catId, count] or [name, catId, count, aliases]. Default `aliases = []`
    // keeps legacy 3-tuple dictionaries working unchanged.
    this.tags = data.tags.map(([name, category, count, aliases = []]) => ({
      name: name.toLowerCase(),
      display: name,
      category,
      count,
      aliases,
    }));
    this.tags.sort((a, b) => a.name.localeCompare(b.name));
    // Alias index parallel to this.tags. Each entry has .name so lowerBound works on both.
    this.aliasEntries = [];
    for (const tag of this.tags) {
      if (!tag.aliases || tag.aliases.length === 0) continue;
      for (const alias of tag.aliases) {
        this.aliasEntries.push({ name: alias.toLowerCase(), display: alias, tag });
      }
    }
    this.aliasEntries.sort((a, b) => a.name.localeCompare(b.name));
    // Optional translations companion: foreign_term -> canonical_tag_name.
    // tagByName is keyed on canonical lowercased name for O(1) resolution from a translation hit.
    this.translations = new Map();
    this.tagByName = new Map(this.tags.map((t) => [t.name, t]));
    if (data.translations && typeof data.translations === 'object') {
      for (const [foreign, canonical] of Object.entries(data.translations)) {
        if (typeof foreign !== 'string' || typeof canonical !== 'string') continue;
        this.translations.set(foreign.toLowerCase(), { canonical: canonical.toLowerCase(), foreign });
      }
    }
    // Sorted translation keys for prefix+substring scan via lowerBound.
    this.translationEntries = [...this.translations.entries()]
      .map(([foreignLower, { canonical, foreign }]) => ({ name: foreignLower, foreign, canonical }))
      .sort((a, b) => a.name.localeCompare(b.name));
  }

  /** Prefix search with binary search across canonical names and aliases. Returns matches sorted by count descending. */
  search(prefix: string, limit = 20): TagResult[] {
    const query = prefix.toLowerCase().replace(/ /g, '_');
    if (!query) return [];
    // Canonical prefix matches
    const matches = [];
    const start = lowerBound(this.tags, query);
    for (let i = start; i < this.tags.length && matches.length < limit * 5; i++) {
      if (!this.tags[i].name.startsWith(query)) break;
      matches.push(this.tags[i]);
    }
    // Alias prefix matches. Annotate so render can show "canonical (alias)".
    const aliasStart = lowerBound(this.aliasEntries, query);
    for (let i = aliasStart; i < this.aliasEntries.length && matches.length < limit * 10; i++) {
      const entry = this.aliasEntries[i];
      if (!entry.name.startsWith(query)) break;
      matches.push({ ...entry.tag, matchedVia: 'alias', matchedAlias: entry.display });
    }
    // Substring fallback (canonical + aliases) for 4+ char queries when prefix matching returned nothing.
    if (matches.length === 0 && query.length >= 4) {
      for (let i = 0; i < this.tags.length && matches.length < limit * 5; i++) {
        if (this.tags[i].name.includes(query)) matches.push(this.tags[i]);
      }
      for (let i = 0; i < this.aliasEntries.length && matches.length < limit * 10; i++) {
        const entry = this.aliasEntries[i];
        if (entry.name.includes(query)) matches.push({ ...entry.tag, matchedVia: 'alias', matchedAlias: entry.display });
      }
    }
    // Translation lookup. Prefix scan over foreign terms, resolving to canonical tags when present.
    if (this.translationEntries.length > 0) {
      const tStart = lowerBound(this.translationEntries, query);
      for (let i = tStart; i < this.translationEntries.length && matches.length < limit * 10; i++) {
        const entry = this.translationEntries[i];
        if (!entry.name.startsWith(query)) break;
        const canonicalTag = this.tagByName.get(entry.canonical);
        if (canonicalTag) matches.push({ ...canonicalTag, matchedVia: 'translation', matchedTerm: entry.foreign });
      }
      // Substring fallback over translation keys (CJK/short foreign terms benefit from 2-char threshold)
      if (query.length >= 2) {
        for (let i = 0; i < this.translationEntries.length && matches.length < limit * 10; i++) {
          const entry = this.translationEntries[i];
          if (entry.name.includes(query) && !entry.name.startsWith(query)) {
            const canonicalTag = this.tagByName.get(entry.canonical);
            if (canonicalTag) matches.push({ ...canonicalTag, matchedVia: 'translation', matchedTerm: entry.foreign });
          }
        }
      }
    }
    // Dedupe by canonical name; prefer canonical (no matchedVia) over alias/translation matches.
    const seen = new Map();
    for (const tag of matches) {
      const existing = seen.get(tag.name);
      if (!existing || (existing.matchedVia && !tag.matchedVia)) seen.set(tag.name, tag);
    }
    const result = [...seen.values()];
    result.sort((a, b) => b.count - a.count);
    return result.slice(0, limit);
  }
}

// -- Engine --

const engine = {
  indices: new Map(), // name -> TagIndex
  categoryColors: { ...CATEGORY_COLORS },
  categoryNames: { ...CATEGORY_NAMES },

  async loadEnabled() {
    const enabled = window.opts?.autocomplete_enabled || [];
    active = window.opts?.autocomplete_active || false;
    if (!active) {
      this.indices.clear();
      return;
    }
    const t0 = performance.now();
    const toLoad = enabled.filter((n) => !this.indices.has(n));
    const toRemove = [...this.indices.keys()].filter((n) => !enabled.includes(n));
    toRemove.forEach((n) => this.indices.delete(n));
    await Promise.all(toLoad.map(async (name) => {
      try {
        const requestStart = performance.now();
        const resp = await authFetch(`${window.api}/autocomplete/${name}`);
        const headersAt = performance.now();
        if (!resp?.ok) throw new Error(`${resp?.status}`);
        const text = await resp.text();
        const bodyAt = performance.now();
        const data = JSON.parse(text);
        const jsonAt = performance.now();
        const index = new TagIndex(data);
        const indexAt = performance.now();
        this.indices.set(name, index);
        // Extract category colors from first loaded file
        if (data.categories) {
          Object.entries(data.categories).forEach(([id, cat]) => {
            const category: any = cat;
            if (category.color) this.categoryColors[id] = category.color;
            if (category.name) this.categoryNames[id] = category.name;
          });
        }
        const t1 = performance.now();
        log('autoComplete', {
          loaded: name,
          tags: data.tags?.length || 0,
          time: Math.round(t1 - t0),
          fetch: Math.round(headersAt - requestStart),
          body: Math.round(bodyAt - headersAt),
          json: Math.round(jsonAt - bodyAt),
          index: Math.round(indexAt - jsonAt),
        });
        timer(`autocompleteLoad:${name}`, t1 - t0);
      } catch (e) {
        log('autoComplete', { failed: name, error: e });
      }
    }));
  },

  searchAll(prefix, limit = 20) {
    if (this.indices.size === 0) return [];
    const all = [];
    this.indices.forEach((index) => {
      all.push(...index.search(prefix, limit));
    });
    // Deduplicate by name, keeping highest count
    const seen = new Map();
    all.forEach((tag) => {
      const existing = seen.get(tag.name);
      if (!existing || tag.count > existing.count) seen.set(tag.name, tag);
    });
    const results = [...seen.values()];
    results.sort((a, b) => b.count - a.count);
    return results.slice(0, limit);
  },
};

// -- Textarea integration --

/**
 * Extract the current completion context at the cursor position.
 *
 * Returns { word, start, end, mode } where:
 *   mode === 'tag':      ordinary tag completion
 *   mode === 'artist':   leading `@` trigger; results filtered to artist category and inserted with `@` preserved
 *   mode === 'lora':     inside an unclosed `<lora:...` span; `start` points at the `<`
 *   mode === 'wildcard': inside an unclosed `__...` span; `start` points at the first `_`
 *
 * `start..end` is the replacement range the appropriate insert function should overwrite.
 * Embeddings are served under `mode === 'tag'` and merged into tag-mode results by the engine.
 */
interface PromptInput {
  value: string;
  selectionStart: number;
  selectionEnd: number;
}

interface CurrentWord {
  word: string;
  start: number;
  end: number;
  mode: 'tag' | 'artist' | 'lora' | 'wildcard';
}

interface PromptEdit {
  from: number;
  to: number;
  insert: string;
  cursor: number;
}

interface ExtraNetworkResult {
  name: string;
  display: string;
  kind: 'lora' | 'embed' | 'wildcard';
}

type AutocompleteResult = TagResult | ExtraNetworkResult;

function getCurrentWord(input: PromptInput, splitOnSpaces = false): CurrentWord | null {
  const { value, selectionStart, selectionEnd } = input;
  if (selectionStart !== selectionEnd) return null;
  // Scan backward from cursor to the nearest hard separator
  let wordStart = selectionStart;
  while (wordStart > 0) {
    const ch = value[wordStart - 1];
    if (ch === ',' || ch === '\n' || (splitOnSpaces && /\s/.test(ch))) break;
    wordStart--;
  }
  // Skip leading whitespace between the separator and the typed word
  while (wordStart < selectionStart && /\s/.test(value[wordStart])) wordStart++;
  const segment = value.slice(wordStart, selectionStart);
  // LoRA / extra-network trigger: unclosed `<` with `kind:` prefix
  const before = value.slice(0, selectionStart);
  const lastOpen = before.lastIndexOf('<');
  const lastClose = before.lastIndexOf('>');
  if (lastOpen > lastClose) {
    const inside = before.slice(lastOpen + 1); // e.g. "lora:foo", "lora:", "lor", or ""
    const colon = inside.indexOf(':');
    if (colon >= 0 && inside.slice(0, colon).toLowerCase() === 'lora') {
      return { word: inside.slice(colon + 1), start: lastOpen, end: selectionStart, mode: 'lora' };
    }
    if (lastOpen >= wordStart && colon < 0) {
      // Bare `<` (or `<lo`, `<lora` partial). LoRA is the only `<...>` kind we ship,
      // so browse-all-loras; whatever the user typed gets overwritten on accept.
      return { word: '', start: lastOpen, end: selectionStart, mode: 'lora' };
    }
    // Recognized colon but unknown kind, suppress completion.
    if (lastOpen >= wordStart) return null;
  }
  // Wildcard trigger: unclosed `__` that doesn't close within the current word
  const hardSeparator = Math.max(value.lastIndexOf(',', selectionStart - 1), value.lastIndexOf('\n', selectionStart - 1)) + 1;
  const wildcardStart = splitOnSpaces ? before.lastIndexOf('__') : wordStart;
  const wildcardAtBoundary = wildcardStart === hardSeparator || /\s/.test(value[wildcardStart - 1] ?? '');
  const wildcardText = value.slice(wildcardStart, selectionStart);
  if ((splitOnSpaces && wildcardStart >= hardSeparator && wildcardAtBoundary && wildcardText.startsWith('__')
      && !wildcardText.slice(2).includes('__'))
    || (!splitOnSpaces && segment.startsWith('__') && !segment.slice(2).includes('__'))) {
    const start = splitOnSpaces ? wildcardStart : wordStart;
    return { word: value.slice(start + 2, selectionStart), start, end: selectionStart, mode: 'wildcard' };
  }
  // Artist trigger: leading `@` filters tag results to the artist category.
  if (segment.startsWith('@')) {
    return { word: segment.slice(1), start: wordStart, end: selectionStart, mode: 'artist' };
  }
  // Ordinary tag
  if (!segment) return null;
  return { word: segment, start: wordStart, end: selectionStart, mode: 'tag' };
}

// Booru schemas (danbooru/e621/sankaku) all assign category id 1 to artist tags.
const ARTIST_CATEGORY_ID = 1;

/** Escape bare parens so tag names like `fate_(series)` aren't parsed as attention syntax. */
function escapeParensForPrompt(name) {
  return name.replace(/([()])/g, '\\$1');
}

function createExtraNetworkEdit(info: CurrentWord, item: { name: string; display?: string }, kind: 'lora' | 'wildcard'): PromptEdit {
  const insert = kind === 'lora'
    ? `<lora:${item.display ?? item.name}:1.0>`
    : `__${item.display ?? item.name}__`;
  return { from: info.start, to: info.end, insert, cursor: info.start + insert.length };
}

function createTagEdit(value: string, info: CurrentWord, tagName: string, kind: 'tag' | 'embed'): PromptEdit {
  const before = value.slice(0, info.start);
  const after = value.slice(info.end);
  const trimmedBefore = before.trimEnd();
  const trimmedAfter = after.trimStart();
  const useComma = window.opts?.autocomplete_append_comma ?? true;
  const separator = useComma ? ',' : '';
  const needsSeparator = trimmedBefore.length > 0 && !trimmedBefore.endsWith(',');
  const prefix = needsSeparator ? `${separator} ` : '';
  const leadingSpace = trimmedBefore.length > 0 && (!needsSeparator || !separator) ? ' ' : '';
  let suffix = `${separator} `;
  if (trimmedAfter.startsWith(',')) suffix = '';
  const keepUnderscores = window.opts?.autocomplete_keep_underscores ?? false;
  let body = tagName;
  if (kind !== 'embed' && !keepUnderscores) body = body.replace(/_/g, ' ');
  if (info.mode === 'artist' && window.opts?.autocomplete_at_prefix_artist) body = `@${body}`;
  const insertion = `${prefix}${escapeParensForPrompt(body)}${suffix}`;
  const from = trimmedBefore.length;
  return {
    from,
    to: value.length,
    insert: `${leadingSpace}${insertion}${trimmedAfter}`,
    cursor: from + leadingSpace.length + insertion.length,
  };
}

function searchAutocomplete(info: CurrentWord): AutocompleteResult[] {
  if (info.mode === 'lora') return xnEngine.searchLoras(info.word);
  if (info.mode === 'wildcard') return xnEngine.searchWildcards(info.word);
  if (info.mode === 'artist') return engine.searchAll(info.word).filter((tag) => tag.category === ARTIST_CATEGORY_ID);
  return [...xnEngine.searchEmbeddings(info.word), ...engine.searchAll(info.word)];
}

function searchChatPrompt(value: string, selectionStart: number, selectionEnd: number): ChatPromptAutocompleteResult | null {
  if (!active) return null;
  const info = getCurrentWord({ value, selectionStart, selectionEnd }, true);
  if (!info) return null;
  const minChars = window.opts?.autocomplete_min_chars ?? 3;
  let threshold = minChars;
  if (info.mode === 'lora' || info.mode === 'wildcard') threshold = 0;
  else if (info.mode === 'artist') threshold = 1;
  if (info.word.length < threshold) return null;

  const options = searchAutocomplete(info).flatMap((item): ChatPromptAutocompleteOption[] => {
    let kind: ChatPromptAutocompleteOption['kind'] = 'tag';
    if ('kind' in item) kind = item.kind;
    let detail = kind;
    if ('category' in item) detail = engine.categoryNames[item.category] ?? '';
    const kindStyle = KIND_GLYPHS[kind];
    let color = kindStyle.color ?? '#888';
    if ('category' in item) color = engine.categoryColors[item.category] ?? color;
    const edit = kind === 'lora' || kind === 'wildcard'
      ? createExtraNetworkEdit(info, item, kind)
      : createTagEdit(value, info, item.display ?? item.name, kind === 'embed' ? 'embed' : 'tag');
    const display = item.display ?? item.name;
    const keepUnderscores = window.opts?.autocomplete_keep_underscores ?? false;
    const label = kind !== 'embed' && !keepUnderscores ? display.replace(/_/g, ' ') : display;
    const count = 'count' in item && item.count > 0 ? formatCount(item.count) : '';
    return [{ label, kind, detail, glyph: kindStyle.glyph, color, count, ...edit }];
  });
  return options.length > 0 ? { from: info.start, to: info.end, query: info.word, options } : null;
}

window.chatPromptAutocomplete = { search: searchChatPrompt };

function applyTextareaEdit(textarea: HTMLTextAreaElement, edit: PromptEdit): void {
  textarea.value = textarea.value.slice(0, edit.from) + edit.insert + textarea.value.slice(edit.to);
  textarea.selectionStart = edit.cursor;
  textarea.selectionEnd = edit.cursor;
  if (typeof updateInput === 'function') updateInput(textarea);
}

/**
 * Insert an extra-network reference at the current trigger position.
 *   kind === 'lora':     inserts `<lora:name:1.0>` over the range including the leading `<`
 *   kind === 'wildcard': inserts `__name__` over the range including the leading `__`
 * Embeddings use insertTag directly so they go through comma-separator and paren-escape logic.
 */
function insertExtraNetwork(textarea: HTMLTextAreaElement, item: { name: string; display?: string }, kind: 'lora' | 'wildcard'): void {
  const info = getCurrentWord(textarea);
  if (!info || info.mode !== kind) return;
  applyTextareaEdit(textarea, createExtraNetworkEdit(info, item, kind));
}

/** Insert a tag at the current word position, replacing the typed prefix. */
function insertTag(textarea: HTMLTextAreaElement, tagName: string, kind: 'tag' | 'embed' = 'tag'): void {
  const info = getCurrentWord(textarea);
  if (!info || (info.mode !== 'tag' && info.mode !== 'artist')) return;
  applyTextareaEdit(textarea, createTagEdit(textarea.value, info, tagName, kind));
}

// -- Dropdown --

const AUTOCOMPLETE_ROW_HEIGHT = 32;
const AUTOCOMPLETE_VISIBLE_ROWS = 8;
const AUTOCOMPLETE_LIST_HEIGHT = AUTOCOMPLETE_ROW_HEIGHT * AUTOCOMPLETE_VISIBLE_ROWS + 8;
const AUTOCOMPLETE_MAX_HEIGHT = AUTOCOMPLETE_LIST_HEIGHT + 2;

const dropdown = {
  el: null,
  listEl: null,
  selectedIndex: -1,
  results: [],
  textarea: null,
  query: '',
  visible: false,
  resizeObserver: null as ResizeObserver | null,

  init() {
    this.el = document.createElement('div');
    this.el.className = 'autocompleteResults';
    this.el.style.display = 'none';
    this.listEl = document.createElement('ul');
    this.listEl.className = 'autocompleteResultsList';
    this.el.appendChild(this.listEl);
    document.body.appendChild(this.el);
    this.el.addEventListener('mousedown', (e) => e.preventDefault()); // prevent blur on click
    this.el.addEventListener('click', (e) => {
      const li = e.target.closest('li');
      if (!li) return;
      const idx = [...this.listEl.children].indexOf(li);
      if (idx >= 0 && idx < this.results.length) {
        this.selectedIndex = idx;
        this.accept();
      }
    });
    this.resizeObserver = new ResizeObserver(() => {
      if (this.visible) this.position();
    });
  },

  show(results, textarea, query) {
    if (results.length === 0) { this.hide(); return; }
    // Switching textareas: clear prior state so a stale render can't leak across.
    if (this.textarea && this.textarea !== textarea) this.hide();
    if (this.textarea !== textarea) this.resizeObserver?.observe(textarea);
    this.results = results;
    this.textarea = textarea;
    this.query = query || '';
    this.selectedIndex = -1;
    this.render();
    this.position();
    this.el.style.display = '';
    this.visible = true;
  },

  hide() {
    if (this.textarea) this.resizeObserver?.unobserve(this.textarea);
    this.textarea = null;
    this.el.style.display = 'none';
    this.visible = false;
    this.results = [];
    this.selectedIndex = -1;
  },

  render() {
    const keepUnderscores = window.opts?.autocomplete_keep_underscores ?? false;
    const queryNorm = this.query.toLowerCase().replace(/ /g, '_');
    this.listEl.replaceChildren();
    this.results.forEach((tag, i) => {
      const li = document.createElement('li');
      if (i === this.selectedIndex) li.classList.add('selected');
      const dot = document.createElement('span');
      dot.className = 'autocomplete-category';
      const kind = tag.kind || 'tag';
      const kindStyle = KIND_GLYPHS[kind] || KIND_GLYPHS.tag;
      dot.style.color = kindStyle.color || engine.categoryColors[tag.category] || '#888';
      dot.textContent = kindStyle.glyph;
      dot.title = kind === 'tag' ? (engine.categoryNames[tag.category] || '') : kind;
      const name = document.createElement('span');
      name.className = 'autocomplete-tag';
      // Embeddings are file-name identifiers, so they always render as-is to match how they get inserted.
      const swapForKind = kind !== 'embed';
      const tagText = (swapForKind && !keepUnderscores) ? tag.display.replace(/_/g, ' ') : tag.display;
      const canonicalMatch = tag.name.indexOf(queryNorm);
      if (canonicalMatch >= 0 && queryNorm.length > 0) {
        const mark = document.createElement('mark');
        mark.textContent = tagText.slice(canonicalMatch, canonicalMatch + queryNorm.length);
        name.append(
          document.createTextNode(tagText.slice(0, canonicalMatch)),
          mark,
          document.createTextNode(tagText.slice(canonicalMatch + queryNorm.length)),
        );
      } else {
        name.textContent = tagText;
      }
      // Alias/translation-matched rows append " (foreign)" with the query fragment highlighted.
      let annotationTerm = null;
      if (tag.matchedVia === 'alias') annotationTerm = tag.matchedAlias;
      else if (tag.matchedVia === 'translation') annotationTerm = tag.matchedTerm;
      if (annotationTerm) {
        const annotationDisplay = (swapForKind && !keepUnderscores) ? annotationTerm.replace(/_/g, ' ') : annotationTerm;
        const annotationLower = annotationTerm.toLowerCase();
        const annotationMatch = annotationLower.indexOf(queryNorm);
        const prefix = tag.matchedVia === 'translation' ? ' \u{1F310} ' : ' (';
        const suffix = tag.matchedVia === 'translation' ? '' : ')';
        name.appendChild(document.createTextNode(prefix));
        if (annotationMatch >= 0 && queryNorm.length > 0) {
          const mark = document.createElement('mark');
          mark.textContent = annotationDisplay.slice(annotationMatch, annotationMatch + queryNorm.length);
          name.append(
            document.createTextNode(annotationDisplay.slice(0, annotationMatch)),
            mark,
            document.createTextNode(annotationDisplay.slice(annotationMatch + queryNorm.length)),
          );
        } else {
          name.appendChild(document.createTextNode(annotationDisplay));
        }
        if (suffix) name.appendChild(document.createTextNode(suffix));
      }
      const count = document.createElement('span');
      count.className = 'autocomplete-count';
      count.textContent = tag.count > 0 ? formatCount(tag.count) : '';
      li.append(dot, name, count);
      li.addEventListener('mouseenter', () => {
        this.selectedIndex = i;
        this.updateSelection();
      });
      this.listEl.appendChild(li);
    });
  },

  position() {
    if (!this.textarea) return;
    const rect = this.textarea.getBoundingClientRect();
    // Position near the caret line instead of the textarea bottom
    const cursorBottom = caretViewportY(this.textarea);
    const anchorY = Math.max(rect.top, Math.min(cursorBottom, rect.bottom));
    const spaceBelow = window.innerHeight - anchorY;
    const dropHeight = Math.min(this.el.scrollHeight, AUTOCOMPLETE_MAX_HEIGHT);
    if (spaceBelow >= dropHeight || spaceBelow >= anchorY - rect.top) {
      this.el.style.top = `${anchorY + 2}px`;
    } else {
      this.el.style.top = `${anchorY - dropHeight - 2}px`;
    }
    this.el.style.left = `${rect.left}px`;
    this.el.style.width = `${rect.width}px`;
  },

  updateSelection() {
    [...this.listEl.children].forEach((li, i) => {
      li.classList.toggle('selected', i === this.selectedIndex);
    });
    const selected = this.listEl.children[this.selectedIndex];
    if (selected) selected.scrollIntoView({ block: 'nearest' });
  },

  navigate(dir) {
    if (this.results.length === 0) return;
    if (this.selectedIndex === -1) {
      this.selectedIndex = dir > 0 ? 0 : this.results.length - 1;
    } else {
      this.selectedIndex = (this.selectedIndex + dir + this.results.length) % this.results.length;
    }
    this.updateSelection();
  },

  accept() {
    if (this.selectedIndex < 0 || this.selectedIndex >= this.results.length) {
      // Tab with no selection: select first
      if (this.results.length > 0) {
        this.selectedIndex = 0;
        this.updateSelection();
      }
      return;
    }
    const result = this.results[this.selectedIndex];
    if (this.textarea) {
      if (result.kind === 'lora' || result.kind === 'wildcard') {
        insertExtraNetwork(this.textarea, result, result.kind);
      } else {
        // 'embed' kind and untagged tag results both go through insertTag (comma-aware, paren-escaped).
        insertTag(this.textarea, result.display ?? result.name, result.kind);
      }
    }
    this.hide();
  },
};

// -- Event handlers --

let debounceInput: ReturnType<typeof setTimeout> | undefined;
let debounceFocus: ReturnType<typeof setTimeout> | undefined;

function onInput(textarea) {
  if (!active) return;
  // IME candidate window open: value isn't committed, and Enter would race with tag accept.
  if (textarea.dataset.imeActive === '1') return;
  const minChars = window.opts?.autocomplete_min_chars ?? 3;
  const info = getCurrentWord(textarea);
  if (!info) {
    dropdown.hide();
    return;
  }
  // Threshold by mode. Trigger characters carry their own signal so we can lower (or zero) the bar.
  let threshold = minChars;
  if (info.mode === 'lora' || info.mode === 'wildcard') threshold = 0;
  else if (info.mode === 'artist') threshold = 1;
  if (info.word.length < threshold) {
    dropdown.hide();
    return;
  }
  clearTimeout(debounceInput);
  debounceInput = setTimeout(() => {
    dropdown.show(searchAutocomplete(info), textarea, info.word);
  }, 150);
}

function onKeyDown(e) {
  if (!dropdown.visible) return;
  if (e.isComposing) return; // IME candidate selection, let the browser commit the candidate
  // Modifier + nav/accept keys belong to other handlers (editAttention.js on Ctrl+Arrow,
  // generate hotkey on Ctrl+Enter). Let them through even with the dropdown open.
  const hasModifier = e.ctrlKey || e.metaKey || e.altKey;
  switch (e.key) {
    case 'ArrowDown':
      if (hasModifier) return;
      e.preventDefault();
      e.stopPropagation();
      dropdown.navigate(1);
      break;
    case 'ArrowUp':
      if (hasModifier) return;
      e.preventDefault();
      e.stopPropagation();
      dropdown.navigate(-1);
      break;
    case 'Enter':
      if (hasModifier) return;
      if (dropdown.selectedIndex >= 0) {
        e.preventDefault();
        e.stopPropagation();
        dropdown.accept();
      }
      break;
    case 'Tab':
      if (hasModifier) return;
      e.preventDefault();
      e.stopPropagation();
      dropdown.accept();
      break;
    case 'Escape':
      e.preventDefault();
      e.stopPropagation();
      dropdown.hide();
      break;
    default:
      break;
  }
}

/** Attach autocomplete to a single textarea. */
function attachAutocomplete(textarea) {
  textarea.addEventListener('input', () => onInput(textarea));
  textarea.addEventListener('keydown', onKeyDown);
  textarea.addEventListener('compositionstart', () => { textarea.dataset.imeActive = '1'; });
  textarea.addEventListener('compositionend', () => { delete textarea.dataset.imeActive; });
  textarea.addEventListener('focusin', () => {
    if (dropdown.visible && dropdown.textarea && dropdown.textarea !== textarea) dropdown.hide();
    // Cancel any pending hide from a recent blur so refocusing within 200ms doesn't close the dropdown.
    clearTimeout(debounceFocus);
    debounceFocus = undefined;
    // Re-fire input handling so a partial tag at the cursor reopens the dropdown.
    onInput(textarea);
  });
  textarea.addEventListener('focusout', () => {
    // Cancel any in-flight debounced dropdown.show; otherwise it fires against a stale textarea.
    clearTimeout(debounceInput);
    debounceFocus = setTimeout(() => dropdown.hide(), 200);
  });
}

// -- Prompt textarea IDs --

const PROMPT_IDS = [
  'txt2img_prompt', 'txt2img_neg_prompt',
  'img2img_prompt', 'img2img_neg_prompt',
  'control_prompt', 'control_neg_prompt',
  'video_prompt', 'video_neg_prompt',
];

// -- Active button --

function patchActiveButton() {
  const buttons = [...gradioApp().querySelectorAll('.autocomplete-active, .autocomplete-inactive')];
  active = window.opts?.autocomplete_active || false;
  buttons.forEach((btn) => {
    btn.classList.toggle('autocomplete-active', active);
    btn.classList.toggle('autocomplete-inactive', !active);
    btn.parentElement.onclick = () => {
      active = !active;
      window.opts.autocomplete_active = active;
      btn.classList.toggle('autocomplete-active', active);
      btn.classList.toggle('autocomplete-inactive', !active);
      // dictionary indices are empty while disabled; load them when re-enabling via the button
      if (active && engine.indices.size === 0) engine.loadEnabled();
    };
  });
}

// -- Config bridge --

/** Monkey-patch script config bridge textboxes to push autocomplete config changes to window.opts immediately. */
let bridgeWarnedMissingDescriptor = false;
function patchConfigBridge() {
  const proto = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value');
  if (!proto?.get || !proto?.set) {
    if (!bridgeWarnedMissingDescriptor) {
      log('autoComplete', { bridge: 'skipped', reason: 'HTMLTextAreaElement.prototype.value descriptor missing' });
      bridgeWarnedMissingDescriptor = true;
    }
    return;
  }
  const elements = gradioApp().querySelectorAll('[id$="_tag_autocomplete_config_json"]');
  for (const el of elements) {
    const textarea = el.querySelector('textarea');
    if (!textarea || textarea.acBridgePatched) continue;
    textarea.acBridgePatched = true;
    Object.defineProperty(textarea, 'value', {
      set(newValue) {
        const oldValue = proto.get.call(textarea);
        proto.set.call(textarea, newValue);
        if (oldValue !== newValue && newValue) {
          try {
            const cfg = JSON.parse(newValue);
            for (const [key, val] of Object.entries(cfg)) window.opts[key] = val;
            executeCallbacks(optionsChangedCallbacks);
          } catch { /* ignore parse errors; the bridge is best-effort */ }
        }
      },
      get() { return proto.get.call(textarea); },
    });
  }
}

// -- Initialization --

export async function initAutocomplete() {
  const t0 = performance.now();
  const enabled = window.opts?.autocomplete_enabled || [];
  active = window.opts?.autocomplete_active || false;
  log('autoComplete', { active, enabled });
  // Inject styles (CSS files in javascript/ are not auto-loaded)
  const style = document.createElement('style');
  style.textContent = `
    .autocompleteResults { position: fixed; z-index: 9999; max-height: ${AUTOCOMPLETE_MAX_HEIGHT}px; overflow-y: auto;
      background: var(--sd-main-background-color, var(--background-fill-primary, #1f2937));
      border: 1px solid var(--sd-input-border-color, var(--border-color-primary, #374151));
      border-radius: var(--sd-border-radius, 6px); box-shadow: 0 4px 16px rgba(0,0,0,0.4);
      font-size: 13px; scrollbar-width: thin; color: var(--body-text-color-subdued); }
    .autocompleteResultsList { list-style: none; margin: 0; max-height: ${AUTOCOMPLETE_LIST_HEIGHT}px; padding: 4px 0; }
    .autocompleteResultsList > li { box-sizing: border-box; display: flex; align-items: center; height: ${AUTOCOMPLETE_ROW_HEIGHT}px;
      min-height: ${AUTOCOMPLETE_ROW_HEIGHT}px; max-height: ${AUTOCOMPLETE_ROW_HEIGHT}px; overflow: hidden; padding: 6px 12px; cursor: pointer;
      gap: 8px; line-height: 1.4; transition: background 0.1s ease; border-bottom: 1px solid rgba(255,255,255,0.03); }
    .autocompleteResultsList > li:last-child { border-bottom: none; }
    .autocompleteResultsList > li:hover { background: var(--sd-panel-background-color, var(--input-background-fill-focus, #374151)); }
    .autocompleteResultsList > li.selected { background: var(--sd-main-accent-color, var(--button-primary-background-fill, #4b5563)); }
    .autocomplete-category { font-size: 10px; flex-shrink: 0; width: 10px; text-align: center; cursor: help; }
    .autocomplete-tag { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .autocomplete-tag mark { background: transparent; color: inherit; font-weight: 700; }
    .autocomplete-count { font-size: 0.75em; opacity: 0.45; flex-shrink: 0; font-variant-numeric: tabular-nums;
      background: rgba(255,255,255,0.06); padding: 1px 6px; border-radius: 8px; min-width: 28px; text-align: right; }
  `;
  document.head.appendChild(style);
  dropdown.init();
  await engine.loadEnabled();
  xnEngine.loadAll();
  // Attach to all prompt textareas; even if no dictionaries loaded yet, they may be enabled later via script UI
  let attached = 0;
  PROMPT_IDS.forEach((id) => {
    const textarea = gradioApp().querySelector(`#${id} > label > textarea`);
    if (textarea) {
      attachAutocomplete(textarea);
      attached++;
    }
  });
  // Reload when settings change

  async function optionsChangedCallback() {
    const newActive = window.opts?.autocomplete_active || false;
    const newEnabled = window.opts?.autocomplete_enabled || [];
    const currentKeys = [...engine.indices.keys()].sort().join(',');
    const newKeys = [...newEnabled].sort().join(',');
    if ((currentKeys !== newKeys) || (active !== newActive)) {
      log('autoComplete', { reload: newEnabled });
      await engine.loadEnabled();
      active = newActive;
      patchActiveButton();
    }
    xnEngine.loadAll();
  }
  onOptionsChanged(optionsChangedCallback);
  // Watch for config updates from the script UI bridge
  patchConfigBridge();
  patchActiveButton();
  onAfterUiUpdate(patchConfigBridge);
  const t1 = performance.now();
  log('autoComplete', { attached, dicts: engine.indices.size, time: Math.round(t1 - t0) });
  timer('autocompleteInit', t1 - t0);
}
