const API = 'http://localhost:8000';
const $ = (id) => document.getElementById(id);
const state = { token: localStorage.getItem('token'), email: localStorage.getItem('email') || '', notes: [], loaded: false };

function showMessage(id, message, success = false) {
  const el = $(id);
  el.textContent = message;
  el.classList.toggle('success', success);
  el.hidden = !message;
}
function setBusy(button, busy, text) {
  if (busy) { button.dataset.label = button.textContent; button.textContent = text; }
  else button.textContent = button.dataset.label || button.textContent;
  button.disabled = busy;
}
function route() {
  const requested = location.hash.slice(1);
  const signedIn = Boolean(state.token);
  if (signedIn && requested !== 'notes') { location.hash = 'notes'; return; }
  if (!signedIn && !['login', 'signup'].includes(requested)) { location.hash = 'login'; return; }
  $('auth-view').hidden = signedIn;
  $('app-view').hidden = !signedIn;
  if (signedIn) {
    $('account-email').textContent = state.email || 'Signed in';
    $('avatar').textContent = (state.email || 'S').charAt(0).toUpperCase();
    if (!state.loaded) loadNotes();
  } else {
    const signup = requested === 'signup';
    $('auth-title').textContent = signup ? 'Make yourself at home.' : 'Welcome back.';
    $('auth-subtitle').textContent = signup ? 'A little space for your big ideas.' : 'Pick up right where you left off.';
    $('auth-submit').textContent = signup ? 'Create account' : 'Sign in';
    $('switch-copy').textContent = signup ? 'Already have an account?' : 'New around here?';
    $('switch-link').textContent = signup ? 'Sign in' : 'Create an account';
    $('switch-link').href = signup ? '#login' : '#signup';
    $('password').autocomplete = signup ? 'new-password' : 'current-password';
    $('password-hint').hidden = !signup;
    $('password').value = '';
    showMessage('auth-message', '');
  }
}
async function request(path, options = {}) {
  let response;
  try { response = await fetch(API + path, options); }
  catch { throw new Error('Could not reach the server. Make sure the backend is running.'); }
  let data;
  try { data = await response.json(); } catch { data = {}; }
  if (!response.ok) {
    if (response.status === 401 && state.token) { signOut(); throw new Error('Your session has expired. Please sign in again.'); }
    const detail = data.detail;
    throw new Error(typeof detail === 'string' ? detail : 'Something went wrong. Please try again.');
  }
  return data;
}
function signOut() {
  state.token = null; state.email = ''; state.notes = []; state.loaded = false;
  localStorage.removeItem('token'); localStorage.removeItem('email');
  $('search').value = ''; location.hash = 'login'; route();
}
$('auth-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  const signup = location.hash === '#signup';
  const email = $('email').value.trim(); const password = $('password').value;
  const button = $('auth-submit'); showMessage('auth-message', ''); setBusy(button, true, signup ? 'Creating account…' : 'Signing in…');
  try {
    const options = signup
      ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ email, password }) }
      : { method: 'POST', headers: { 'Content-Type': 'application/x-www-form-urlencoded' }, body: new URLSearchParams({ username: email, password }) };
    const data = await request(signup ? '/auth/register' : '/auth/login', options);
    state.token = data.access_token; state.email = email; state.loaded = false;
    localStorage.setItem('token', state.token); localStorage.setItem('email', email);
    $('password').value = ''; location.hash = 'notes'; route();
  } catch (error) { showMessage('auth-message', error.message); }
  finally { setBusy(button, false); }
});
$('toggle-password').addEventListener('click', () => {
  const input = $('password'); const visible = input.type === 'password';
  input.type = visible ? 'text' : 'password'; $('toggle-password').textContent = visible ? 'Hide' : 'Show';
  $('toggle-password').setAttribute('aria-label', visible ? 'Hide password' : 'Show password');
});
$('logout').addEventListener('click', signOut);
function renderNotes() {
  const list = $('notes-list'); list.replaceChildren();
  const query = $('search').value.trim().toLowerCase();
  const notes = state.notes.filter(note => `${note.title} ${note.content}`.toLowerCase().includes(query));
  $('note-count').textContent = state.notes.length; $('side-count').textContent = state.notes.length;
  $('empty-state').hidden = notes.length > 0;
  $('empty-title').textContent = query ? 'No notes found.' : 'A fresh page awaits.';
  $('empty-copy').textContent = query ? 'Try a different search to find what you’re looking for.' : 'Capture your first thought, idea, or little reminder.';
  $('empty-new').hidden = Boolean(query);
  for (const note of [...notes].reverse()) {
    const card = document.createElement('article'); card.className = 'note-card';
    const top = document.createElement('div'); top.className = 'note-card-top';
    const label = document.createElement('span'); label.textContent = 'PERSONAL NOTE';
    const star = document.createElement('span'); star.textContent = '✳'; star.setAttribute('aria-hidden', 'true');
    top.append(label, star);
    const title = document.createElement('h3'); title.textContent = note.title;
    const content = document.createElement('p'); content.textContent = note.content;
    card.append(top, title, content); list.append(card);
  }
}
async function loadNotes() {
  showMessage('notes-message', ''); $('empty-state').hidden = true;
  try {
    state.notes = await request('/notes', { headers: { Authorization: `Bearer ${state.token}` } });
    state.loaded = true; renderNotes();
  } catch (error) { if (state.token) showMessage('notes-message', error.message); }
}
function openDialog() { showMessage('note-message', ''); $('note-dialog').showModal(); $('note-title').focus(); }
$('new-note').addEventListener('click', openDialog);
$('empty-new').addEventListener('click', openDialog);
$('close-dialog').addEventListener('click', () => $('note-dialog').close());
$('cancel-note').addEventListener('click', () => $('note-dialog').close());
$('refresh').addEventListener('click', loadNotes);
$('search').addEventListener('input', renderNotes);
$('note-form').addEventListener('submit', async (event) => {
  event.preventDefault(); const button = $('save-note'); showMessage('note-message', ''); setBusy(button, true, 'Saving…');
  try {
    const note = await request('/notes', { method: 'POST', headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${state.token}` }, body: JSON.stringify({ title: $('note-title').value.trim(), content: $('note-content').value.trim() }) });
    state.notes.push(note); state.loaded = true; $('note-form').reset(); $('search').value = ''; $('note-dialog').close(); renderNotes();
  } catch (error) { showMessage('note-message', error.message); }
  finally { setBusy(button, false); }
});
window.addEventListener('hashchange', route);
route();
