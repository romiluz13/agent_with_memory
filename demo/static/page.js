// The page holds no memory of its own. After each action it reads the state again from the server.

const $ = (selector) => document.querySelector(selector);

let state = null;
let conversation = location.hash.slice(1) || null;
// id -> a message that the server may not have: on its way, or `lost`. Its words stay until it does.
const unsent = new Map();
const problems = new Map(); // message id -> what went wrong with it, as the server said it
const askedToFail = new Set();
const drafts = new Map(); // fact id -> the correction of it that is being typed
let forgetting = null; // { fact, text, preview }, and after the forget { done, emptied, asked } too
let heard = null; // turn id -> what was last said of it to a screen reader
let shownFacts = null; // The ids at the last drawing, to see which fact is new.
const arrived = new Map(); // id -> when. A card goes on arriving when the state is read again.
const usedIn = new Map(); // fact id -> where it was used, at the last drawing
const stamped = new Map(); // fact id -> when that changed
let forgot = false; // After a forget, the page stops telling how to begin.
let poll = 0;

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(props)) {
    if (name.startsWith('on')) node.addEventListener(name.slice(2), value);
    else if (value === true) node.setAttribute(name, '');
    else if (value !== false && value != null) node.setAttribute(name, value);
  }
  // Strings become text nodes, so markup in a message stays text.
  node.append(...children.flat().filter((child) => child || child === 0));
  return node;
}

const quote = (text) => `“${text}”`;
const button = (label, onclick, props = {}) => el('button', { type: 'button', onclick, ...props }, label);
const announce = (text) => { $('#said').textContent = text; };
const SILENT = 'The demo is not answering. Is it still running in your terminal?';
const said = (error) => (error instanceof TypeError ? SILENT : error.message);

async function ask(action, body) {
  const response = await fetch(`/api/${action}`, body === undefined ? {} : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });
  if (!response.ok) throw new Error((await response.json().catch(() => ({}))).error || 'The demo did not answer.');
  return response;
}

function trouble(message) {
  $('#trouble').hidden = !message;
  $('#trouble p').textContent = message || '';
}

async function refresh() {
  try {
    state = await (await ask('state')).json();
  } catch (error) {
    trouble(said(error));
    if (!state) {
      $('#notice').textContent = '';
      $('#turns').replaceChildren();
    }
    return false;
  }
  trouble('');
  if (!conversation) show(state.turns.at(-1)?.conversation ?? crypto.randomUUID());
  for (const turn of state.turns) {
    unsent.delete(turn.id);
    if (turn.reply && !turn.not_saved) problems.delete(turn.id); // Another tab may have retried it.
  }
  draw();
  clearTimeout(poll);
  // A turn that another tab or an earlier page began.
  if (state.turns.some((turn) => turn.working)) poll = setTimeout(refresh, 700);
  return true;
}

function show(name) {
  conversation = name;
  history.replaceState(null, '', `#${name}`);
}

// A conversation keeps its number while the page is open, also when a forget empties an earlier one.
const numbers = new Map();
function names() {
  const found = new Set([...[...state.turns, ...unsent.values()].map((turn) => turn.conversation), conversation]);
  for (const name of found) if (!numbers.has(name)) numbers.set(name, numbers.size + 1);
  return new Map([...found].sort((a, b) => numbers.get(a) - numbers.get(b))
    .map((name) => [name, `Conversation ${numbers.get(name)}`]));
}

async function act(action, body, failed = trouble) {
  try {
    const response = await ask(action, body);
    const answer = await response.json();
    await refresh();
    return answer;
  } catch (error) {
    await refresh();
    failed(said(error));
    return undefined;
  }
}

// The id is made here, before sending, so that a retry is the same message.
async function send(text, { id = crypto.randomUUID(), fail = '', to = conversation } = {}) {
  problems.delete(id);
  if (fail) askedToFail.add(id); else askedToFail.delete(id);
  if (!state?.turns.some((turn) => turn.id === id)) unsent.set(id, { id, text, conversation: to }); // Else it stands.
  draw();
  $('#turns').lastElementChild?.scrollIntoView({ block: 'nearest' });
  try {
    const response = await ask('turn', { conversation: to, id, text, fail });
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let rest = '';
    for (let part = await reader.read(); !part.done; part = await reader.read()) {
      const lines = (rest + part.value).split('\n');
      rest = lines.pop();
      for (const line of lines) {
        const { error } = JSON.parse(line);
        if (error) problems.set(id, error);
        await refresh();
      }
    }
  } catch (error) {
    problems.set(id, said(error));
  }
  await refresh();
  const message = unsent.get(id); // Still here: the server does not have it, as far as we know.
  if (message) {
    message.lost = true;
    announce(`Not stored: ${quote(text)}`);
  }
  if (state) draw();
  $('#turns').lastElementChild?.scrollIntoView({ block: 'nearest' });
}

// What happened to a turn, told to who cannot see it.
function tell(facts) {
  const now = new Map(state.turns.map((turn) => [turn.id,
    turn.reply ? `Reply: ${turn.reply}` : turn.failed ? 'No reply came.' : '']));
  const news = [...now].filter(([id, what]) => heard && what && heard.get(id) !== what).map(([, what]) => what);
  if (facts.length) news.push(`Saved to memory: ${facts.map((fact) => quote(fact.text)).join(' ')}`);
  heard = now;
  if (news.length) announce(news.join(' '));
}

function draw() {
  const had = document.activeElement;
  const focused = had?.dataset?.key;
  const inMemory = $('#memory').contains(had);
  const where = names();
  const facts = new Set(state.facts.map((fact) => fact.id));
  $('#notice').textContent = state.notice;
  $('#rule').textContent = state.rule;
  $('#how-many').textContent = state.facts.length;
  const step = nextStep();
  $('#conversations').replaceChildren(
    ...[...where].map(([name, label]) => button(label, () => { show(name); draw(); },
      { class: 'tab', 'aria-current': name === conversation ? 'true' : false, 'data-key': `c-${name}` })),
    el('span', { class: 'new' },
      step.at === 'new' && hint(step),
      button('New conversation', () => { show(crypto.randomUUID()); draw(); ($('#next .solid') ?? $('#text')).focus(); },
        { class: step.at === 'new' && 'solid', 'data-key': 'new', disabled: !state.turns.some((t) => t.conversation === conversation) })),
  );
  const fresh = shownFacts ? state.facts.filter((fact) => !shownFacts.has(fact.id)) : [];
  for (const fact of fresh) arrived.set(fact.id, performance.now());
  shownFacts = facts;
  tell(fresh);
  drawTurns(where);
  drawMemory(where, step);
  $('#how-full').textContent = !forgetting && $('#memory').scrollHeight > $('#memory').clientHeight ? `${state.facts.length} facts. Scroll to see them all.` : '';
  drawNext(step);
  if (focused) document.querySelector(`[data-key="${CSS.escape(focused)}"]`)?.focus({ preventScroll: true });
  // A keyboard is not sent back to the top when the control that it was on has gone. The text box
  // is not taken for that, because a phone would open its keyboard over the page.
  if (had !== document.body && document.activeElement === document.body) {
    (inMemory ? $('#memory-title') : $('#turns')).focus({ preventScroll: true });
  }
}

// The one next thing to try, and the control that does it, so that nobody has to guess the order.
function nextStep() {
  const here = state.turns.filter((turn) => turn.conversation === conversation);
  const sentHere = here.flatMap((turn) => turn.sent.map((one) => one.id));
  const [, first, question] = state.suggestions;
  const busy = [...unsent.values()].some((message) => !message.lost) || here.some((turn) => turn.working);
  if (forgetting || busy || state.facts.some((fact) => drafts.has(fact.id))) return {};
  if (!state.facts.length) return forgot ? {} : { at: 'say', sentence: first, text: 'Start here. Tell it about yourself:' };
  if (!here.length) return { at: 'say', sentence: question, text: 'Ask. It knows only what memory sends it:' };
  const wrong = state.facts.find((fact) => fact.wrong && sentHere.includes(fact.id));
  if (wrong) return { at: 'correct', fact: wrong.id, text: 'This is wrong. Say what is right.' };
  const corrected = state.facts.find((fact) => !fact.conversation);
  const known = corrected ?? state.facts.find((fact) => sentHere.includes(fact.id));
  if (known) return { at: 'forget', fact: known.id, text: 'See what forgetting it would delete.' };
  const savedHere = state.facts.some((fact) => here.some((turn) => turn.id === fact.source));
  return savedHere && !sentHere.length ? { at: 'new', text: 'Now ask about it elsewhere:' } : {};
}

const hint = (step) => el('span', { class: 'hint' }, step.text);

function drawNext(step) {
  const say = (text, props = {}) => button(text, () => send(text, { fail: takeFail() }), { 'data-key': `s-${text}`, ...props });
  const onCard = step.at === 'correct' || step.at === 'forget';
  $('#next').replaceChildren(...[
    (step.at === 'say' || onCard) && hint(step),
    step.at === 'say' && say(step.sentence, { class: 'solid' }),
    // On a phone the card is behind the other tab.
    onCard && button('Show the fact', () => { view('memory'); $('#facts .solid').scrollIntoView({ block: 'center' }); }, { class: 'solid jump' }),
  ].filter(Boolean));
  $('#next').classList.toggle('on-card', onCard);
  $('#suggestions').replaceChildren(...state.suggestions.filter((text) => text !== step.sentence)
    .map((text) => say(text, { class: 'suggestion' })));
}

function drawTurns(where) {
  const here = state.turns.filter((turn) => turn.conversation === conversation);
  const pending = [...unsent.values()].filter((message) => message.conversation === conversation);
  if (!here.length && !pending.length) {
    $('#turns').replaceChildren(el('p', { class: 'empty' }, `${where.get(conversation)} is empty.`));
    return;
  }
  $('#turns').replaceChildren(...here.map((turn) => drawTurn(turn, where)), ...pending.map(drawUnsent));
}

function drawUnsent({ id, text, conversation: to, lost }) {
  return el('article', {},
    el('p', { class: 'you' }, text), lost ? el('div', { class: 'wrong-turn' },
      el('p', {}, `Not stored. ${problems.get(id) ?? ''}`),
      button('Try again', () => send(text, { id, to }), { 'data-key': `retry-${id}` }))
      : el('p', { class: 'wait' }, 'Sending…'));
}

function drawTurn(turn, where) {
  const all = state.facts.flatMap((fact) => [fact, ...fact.before]);
  const saved = all.filter((fact) => fact.source === turn.id);
  const problem = problems.get(turn.id);
  const asked = askedToFail.has(turn.id) ? 'You asked for this failure. ' : '';
  const retry = () => send(turn.text, { id: turn.id, to: turn.conversation });
  return el('article', {},
    el('p', { class: 'you' }, turn.text),
    turn.working && !turn.reply && el('p', { class: 'wait' }, 'Waiting for the reply…'),
    turn.failed && el('div', { class: 'wrong-turn' },
      el('p', {}, asked ? `${asked}No reply came. Your message is kept.` : problem || 'No reply came. Your message is kept.'),
      button('Try again', retry, { 'data-key': `retry-${turn.id}` })),
    turn.reply && el('div', { class: 'reply' },
      el('p', {}, turn.reply),
      receipt(turn, where)),
    !turn.reply && !turn.failed && !turn.working && el('p', { class: 'receipt' }, 'The reply to this was deleted.'),
    problem && !turn.failed && el('p', { class: 'wrong-turn' }, problem),
    turn.not_saved && el('div', { class: 'wrong-turn' },
      el('p', {}, `${asked}Saving from this message failed.`),
      button('Save it again', async () => { askedToFail.delete(turn.id); await act('extract', { id: turn.id }); },
        { 'data-key': `save-${turn.id}` })),
    saved.length > 0 && el('p', { class: 'saved' },
      el('span', {}, `Saved as a fact: ${saved.map((fact) => quote(fact.text)).join(' ')}`),
      saved.some((fact) => fact.wrong) && el('em', {}, 'Wrong on purpose.'),
      button('See it', () => view('memory'), { class: 'see', 'data-key': `see-${turn.id}` })),
  );
}

// What memory sent with the message: the proof of where a fact was used.
function receipt({ id, sent }, where) {
  if (!sent.length) return el('p', { class: 'receipt' }, 'Memory sent no facts with your message.');
  const all = state.facts.flatMap((fact) => [fact, ...fact.before]);
  const line = (one) => {
    const known = all.find((fact) => fact.id === one.id);
    const saved = where.get(known?.conversation);
    return el('p', {},
      el('b', {}, one.text ? quote(one.text) : 'A fact that has since been deleted.'), ' ',
      known && el('span', {}, saved ? `Saved in ${saved}` : 'From your correction'));
  };
  return el('div', { class: 'used' },
    el('p', { class: 'label' }, 'Used from memory:'),
    sent.slice(0, 2).map(line),
    sent.length > 2 && el('details', {}, el('summary', { 'data-key': `used-${id}` }, `and ${sent.length - 2} more`), sent.slice(2).map(line)));
}

function drawMemory(where, step) {
  if (forgetting) {
    if (!$('#facts .sheet')) $('#facts').replaceChildren(forgetting.done ? drawDone() : drawPreview());
    return;
  }
  // A draft follows its fact: if that was replaced, to the one that is current now. One that nobody
  // changed holds only the fact's words, so it takes the new ones, or goes with a forgotten fact.
  const lost = ([id, one]) => !one.saving && !state.facts.some((fact) => fact.id === id);
  for (const [id, draft] of [...drafts].filter(lost)) {
    const heir = state.facts.find((fact) => fact.before.some((old) => old.id === id));
    const typed = draft.text !== draft.was;
    if (!typed || (heir && !drafts.has(heir.id))) drafts.delete(id);
    if (heir && !drafts.has(heir.id)) drafts.set(heir.id, { ...draft, ...(!typed && { text: heir.text, was: heir.text }), moved: true });
  }
  const gone = [...drafts].filter(lost);
  $('#facts').replaceChildren(
    ...gone.map(([id, draft]) => el('article', { class: 'card' }, correction(id, draft))),
    ...state.facts.map((fact) => drawFact(fact, where, step)),
    ...(state.facts.length || gone.length ? [] : [el('p', { class: 'empty' }, 'Nothing yet. A fact you state appears here.')]),
  );
}

// The form of a draft. Without a `fact` there is nothing left to correct, and the words stay.
function correction(id, draft, fact) {
  const input = el('input', { id: `correction-${draft.key}`, maxlength: 300, 'data-key': `correction-${draft.key}`,
    oninput: (e) => { draft.text = e.target.value; } });
  input.value = draft.text;
  const leave = () => {
    drafts.delete(id);
    draw();
    (document.querySelector(`[data-key="correct-${CSS.escape(id)}"]`) || $('#memory-title')).focus();
  };
  return el('form', {
    onsubmit: async (event) => {
      event.preventDefault();
      if (!fact || !draft.text.trim()) return;
      event.submitter?.setAttribute('disabled', '');
      draft.saving = true; // Or the correction it makes reads as someone else's, and the draft follows it.
      const saved = await act('correct', { fact: id, text: draft.text }) !== undefined;
      draft.saving = false;
      if (saved) drafts.delete(id);
      draw();
      if (saved) announce('Corrected.');
    },
  },
  !fact && el('p', { class: 'note' }, 'The fact you were correcting is not remembered any more. Your text is kept until you cancel.'),
  fact && draft.moved && el('p', { class: 'note' }, 'This fact was replaced while you typed. Your correction goes to the new one.'),
  el('label', { for: input.id }, fact ? `What is right, instead of ${quote(fact.text)}` : 'What you typed'), input,
  fact && el('button', { type: 'submit', class: drafts.size === 1 && 'solid' }, 'Save correction'),
  button('Cancel', leave, { class: 'quiet' }));
}

function drawFact(fact, where, step) {
  const used = [...new Set(state.turns.filter((turn) => turn.reply && turn.sent.some((one) => one.id === fact.id))
    .map((turn) => where.get(turn.conversation)))].join(' and ');
  if (usedIn.has(fact.id) && usedIn.get(fact.id) !== used) stamped.set(fact.id, performance.now());
  usedIn.set(fact.id, used);
  const next = (at) => step.at === at && step.fact === fact.id && 'solid';
  const fresh = performance.now() - arrived.get(fact.id) < 500;
  const card = (...children) => el('article', { class: fresh ? 'card fresh' : 'card' }, ...children);
  if (drafts.has(fact.id)) return card(correction(fact.id, drafts.get(fact.id), fact));
  const correct = () => {
    drafts.set(fact.id, { key: fact.id, text: fact.text, was: fact.text });
    draw();
    document.getElementById(`correction-${fact.id}`).select();
  };
  return card(
    el('p', { class: 'fact' }, fact.text),
    fact.wrong && el('p', { class: 'onpurpose' }, 'Wrong on purpose, so that you can correct it.'),
    el('p', { class: 'from' }, fact.conversation
      ? `From ${quote(fact.said)} in ${where.get(fact.conversation)}.`
      : 'From your correction.'),
    used
      ? el('p', { class: performance.now() - stamped.get(fact.id) < 1500 ? 'stamp fresh' : 'stamp' }, `Used in ${used}`)
      : el('p', { class: 'from' }, 'Not used yet.'),
    (next('correct') || next('forget')) && hint(step),
    el('div', { class: 'row' },
      button('Correct', correct, { class: next('correct'), 'data-key': `correct-${fact.id}` }),
      button('Forget…', () => openPreview(fact), { class: next('forget'), 'data-key': `forget-${fact.id}` })),
    ...fact.before.map((old) => el('p', { class: 'before' },
      el('span', {}, 'Before: ', el('s', {}, old.text)),
      button('Restore', () => act('restore', { fact: old.id }), { class: 'quiet', 'data-key': `restore-${old.id}`, 'aria-label': `Restore ${quote(old.text)}` }))),
  );
}

async function openPreview(fact) {
  const preview = await act('preview', { fact: fact.id });
  if (!preview) return;
  forgetting = { fact: fact.id, text: fact.text, preview };
  openSheet();
}

function openSheet() {
  $('#facts').replaceChildren();
  draw();
  view('memory');
  $('#facts h3').focus({ preventScroll: true });
  $('#memory').scrollTo(0, 0);
  if (window.matchMedia('(max-width: 800px)').matches) window.scrollTo(0, 0);
}

function close() {
  const id = forgetting.fact;
  forgetting = null;
  $('#facts').replaceChildren();
  draw();
  (document.querySelector(`[data-key="forget-${CSS.escape(id)}"]`) || $('#memory-title')).focus();
}

const total = (count) => Object.values(count).reduce((sum, n) => sum + n, 0);
const STORES = [['memory', 'white', 'in memory'], ['checkpoints', 'pink', 'in checkpoints'], ['checkpoint_writes', 'gold', 'in checkpoint writes']];
const many = (n, one, more = `${one}s`) => `${n} ${n === 1 ? one : more}`;
const unreached = () => el('p', { class: 'unreached' },
  'Forgetting does not reach the database’s log or its backups, the files of a search index until MongoDB cleans them, or your screen. With a real model it also could not reach your traces and the model provider.');

// One paper slip for each document. A place whose document no longer holds the words is an outline.
function counted(count, was = count) {
  const slips = (name, colour) => el('span', { class: 'slips', 'aria-hidden': 'true' },
    Array.from({ length: Math.max(count[name], was[name]) }, (_, place) => el('i', { class: place < count[name] ? colour : 'hole' })));
  return el('ul', { class: total(was) > 40 ? 'stores dense' : 'stores' },
    STORES.map(([name, colour, label]) => el('li', {}, slips(name, colour), `${count[name]} ${label}`)));
}

function drawPreview() {
  const { preview, text, changed } = forgetting;
  const choose = async (keep) => {
    const buttons = $('#facts').querySelectorAll('button');
    buttons.forEach((b) => { b.disabled = true; });
    const talks = () => new Set(state.turns.map((turn) => turn.conversation));
    const before = talks();
    // Only a question that was really asked, and answered with a fact that now goes, is asked again.
    const asked = state.turns.findLast((turn) => turn.reply && turn.text.endsWith('?')
      && turn.sent.some((one) => preview.facts.includes(one.text)))?.text;
    const answer = await act('forget', { fact: forgetting.fact, keep }, refused);
    if (!answer) return;
    if (answer.expired) return refused('That preview is not known any more.');
    if (answer.changed) {
      forgetting = { ...forgetting, preview: answer.changed, changed: true };
    } else {
      const left = talks();
      const emptied = [...before].filter((name) => !left.has(name)).map((name) => names().get(name) ?? `Conversation ${numbers.get(name)}`);
      if (!left.has(conversation)) show([...left].at(-1) ?? crypto.randomUUID());
      forgot = true;
      forgetting = { ...forgetting, done: answer, emptied, asked };
    }
    openSheet();
  };
  // The server has dropped the preview, so the way on is a new one, where the button was.
  const refused = (message) => {
    const again = () => { const { fact, text: was } = forgetting; forgetting = null; openPreview({ id: fact, text: was }); };
    $('#facts .choices').replaceWith(el('div', { class: 'refused', role: 'alert' },
      el('p', { class: 'wrong-turn' }, message),
      button('Open the preview again', again, { class: 'solid' })));
    $('#facts').querySelectorAll('.sheet > button').forEach((b) => { b.disabled = false; });
    $('#facts .refused button').focus();
  };
  const replies = preview.replies.length && many(preview.replies.length, 'reply', 'replies');
  const goes = [many(preview.facts.length, 'fact'), `${many(preview.messages.length, 'message')} of yours`,
    replies && `${replies} if you say so`].filter(Boolean).join(', ');
  const documents = total(preview.count);
  return el('div', { class: 'sheet', onkeydown: (event) => { if (event.key === 'Escape') close(); } },
    el('h3', { tabindex: -1 }, `Forget ${quote(text)}?`),
    changed && el('p', { class: 'wrong-turn' }, 'More would be deleted now than you saw, so nothing was. Look again.'),
    el('p', { class: 'count' }, el('strong', {}, documents),
      el('span', {}, `${documents === 1 ? 'document' : 'documents'} in the database ${documents === 1 ? 'holds' : 'hold'} these words`)),
    counted(preview.count),
    // A delete that cannot be undone does not hide what else it takes.
    preview.facts.length > 1 && el('p', { class: 'also' }, `Also forgotten: ${preview.facts.slice(1).map(quote).join(' ')}`),
    el('details', { class: 'goes' },
      el('summary', {}, `What goes: ${goes}`),
      el('ul', {},
        preview.facts.map((fact) => el('li', {}, 'Fact: ', quote(fact))),
        preview.messages.map((message) => el('li', {}, 'You said: ', quote(message))),
        preview.replies.map((reply) => el('li', {}, `Reply to ${quote(reply.asked)}: ${reply.text}`)),
        el('li', {}, 'All checkpoints, the copies that LangGraph saves of your conversations. They go on from the messages that stay.'))),
    unreached(),
    el('div', { class: 'choices' },
      button('Forget, replies too', () => choose(false), { 'data-key': 'replies-too' }),
      button('Forget, keep the replies', () => choose(true), { 'data-key': 'keep' })),
    button('Cancel', close, { class: 'quiet', 'data-key': 'cancel' }),
  );
}

function drawDone() {
  const { preview: { facts, messages, count }, done: { before, after, kept, replies }, emptied, asked } = forgetting;
  const took = [many(facts.length, 'fact'), `${many(messages.length, 'message')} of yours`,
    replies > 0 && many(replies, 'reply', 'replies')].filter(Boolean);
  const left = total(after);
  announce(`Forgotten. ${many(left, 'document holds', 'documents hold')} these words now.`);
  const again = left === 0 && asked;
  return el('div', { class: 'sheet done', onkeydown: (event) => { if (event.key === 'Escape') close(); } },
    el('h3', { tabindex: -1 }, 'Forgotten'),
    el('p', { class: 'count after' }, el('s', {}, total(before)), el('span', { class: 'to' }, 'to'), el('strong', {}, left),
      el('span', {}, `${left === 1 ? 'document holds' : 'documents hold'} these words now`)),
    counted(after, before),
    el('p', {}, `Deleted: ${took.join(', ')}, and the saved copies of your conversations.`),
    total(before) > total(count) && el('p', {}, 'More was stored after you opened the preview, and what of it held these words went too.'),
    emptied.length > 0 && el('p', {}, `Nothing is left in ${emptied.join(' and ')}, so it is not listed any more.`),
    el('p', {}, kept
      ? `You kept ${many(kept, 'reply', 'replies')}. ${left ? 'Those that quote the fact still hold its words.' : 'None of them holds these words.'}`
      : left ? 'Other things you said hold the same words. They were not part of this forget.'
        : `${state.turns.length ? 'Your other messages stay. ' : ''}Counted again in the raw database.`),
    unreached(),
    again && el('div', { class: 'row' },
      button(`Ask again: ${asked}`, () => { close(); view('talk'); send(asked); }, { class: 'solid', 'data-key': 'again' })),
    button('Done', close, { class: again && 'quiet', 'data-key': 'done' }),
  );
}

function view(name) {
  document.body.dataset.view = name;
  for (const b of document.querySelectorAll('nav button')) b.setAttribute('aria-pressed', String(b.dataset.view === name));
}

function takeFail() {
  const { value } = $('#fail');
  $('#fail').value = '';
  return value;
}

$('#say').addEventListener('submit', (event) => {
  event.preventDefault();
  const text = $('#text').value.trim();
  if (!text || !state) return;
  $('#text').value = '';
  send(text, { fail: takeFail() });
});
for (const b of document.querySelectorAll('nav button')) b.addEventListener('click', () => view(b.dataset.view));
$('#trouble button').addEventListener('click', refresh);
$('#start-over').addEventListener('click', () => {
  const start = $('#start-over');
  const no = () => { $('#over').replaceChildren(start); start.focus(); };
  $('#over').replaceChildren(el('span', {}, 'Delete all of this demo’s memory?'),
    button('Delete all', async () => {
      no();
      forgetting = null;
      drafts.clear();
      unsent.clear();
      forgot = false;
      $('#facts').replaceChildren();
      problems.clear();
      numbers.clear();
      show(crypto.randomUUID());
      await act('start-over', {});
    }),
    button('Keep it', no, { class: 'quiet' }));
  $('#over button').focus();
});
window.addEventListener('hashchange', () => { conversation = location.hash.slice(1) || conversation; if (state) draw(); });
window.addEventListener('focus', refresh);

refresh();
