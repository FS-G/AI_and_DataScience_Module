# AI Chat App — Lecture Notes

These notes follow the database, backend, run steps and frontend sequence used in the earlier project lectures. Code blocks reproduce the project files. The real `.env`, local database, environments, caches and installed packages are omitted.

## 1. Database design and tables with ERD

### 1.1 Entity relationship diagram

There is no database or ERD in this project. Conversation messages are held in browser memory.

### 1.2 Tables in simple words

There are no database tables, SQLAlchemy models or Alembic migrations.

### 1.3 How the data fits together

1. The browser holds messages in a JavaScript array.
2. On submission it sends recent messages to the backend.
3. The backend validates them and sends them to Gemini; the reply is displayed in the browser.
4. Refreshing the page or choosing New conversation clears the in-memory conversation.

### 1.4 Authentication and data isolation

This version has no accounts, authentication, saved conversations or backend ownership checks. The browser memory is local to the current page; it is not a saved account history. The separate authenticated project adds those features.

## 2. Backend code

FastAPI receives requests, Pydantic validates data, and the backend Gemini client makes the model call. The authenticated version additionally uses dependencies, a service and repository. The following blocks reproduce the project files.

### 2.1 Setup and application entry point

#### `backend/requirements.txt`

Lists the required Python packages.

```text
fastapi>=0.115,<1
uvicorn>=0.30,<1
pydantic-settings>=2,<3
google-genai>=1,<4
```

#### `backend/.env.example`

Shows configuration names and safe example values.

```text
GEMINI_API_KEY=replace-with-your-gemini-api-key
GEMINI_MODEL=gemini-3.1-flash-lite
```

#### `backend/app/__init__.py`

Marks the application package.

```python

```

#### `backend/app/main.py`

Creates the FastAPI app, middleware and routers.

```python
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routers.chat import router

app = FastAPI(title='AI Chat')
app.add_middleware(CORSMiddleware, allow_origins=['null', 'http://localhost:5500', 'http://127.0.0.1:5500', 'http://127.0.0.1:5501'], allow_methods=['POST'], allow_headers=['Content-Type'])
app.include_router(router, prefix='/api')
```

### 2.2 Core settings and error handlers

Settings load configuration from the backend environment. The authenticated app also provides shared error handlers.

#### `backend/app/core/__init__.py`

Package initialization.

```python

```

#### `backend/app/core/settings.py`

The `settings` module.

```python
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', extra='ignore')
    gemini_api_key: str = ''
    gemini_model: str = ''


settings = Settings()
```

### 2.3 Database engine and sessions

Not applicable: this app has no database.

### 2.4 Database models

Not applicable: this app has no database models.

### 2.5 Role enum

Not applicable: there are no user roles.

### 2.6 Application exception

This version uses FastAPI HTTP exceptions in its Gemini client.

### 2.7 Request and response schemas

Pydantic schemas define the data accepted and returned by the API.

#### `backend/app/schemas/__init__.py`

Package initialization.

```python

```

#### `backend/app/schemas/chat_message.py`

The `chat_message` module.

```python
from typing import Literal
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal['user', 'model']
    text: str = Field(min_length=1, max_length=4000)
```

#### `backend/app/schemas/chat_request.py`

The `chat_request` module.

```python
from pydantic import BaseModel, Field, model_validator
from app.schemas.chat_message import ChatMessage


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=20)

    @model_validator(mode='after')
    def validate_conversation(self):
        if self.messages[-1].role != 'user':
            raise ValueError('The last message must be from the user.')
        return self
```

#### `backend/app/schemas/chat_response.py`

The `chat_response` module.

```python
from pydantic import BaseModel


class ChatResponse(BaseModel):
    answer: str
```

### 2.8 Authentication and dependencies

Not applicable: this app does not authenticate users.

### 2.9 Database repository

Not applicable: this app does not persist data.

### 2.10 Application service

This small app calls the Gemini client from its router without a separate service layer.

### 2.11 API routers

Routers define the HTTP endpoints.

#### `backend/app/routers/__init__.py`

Package initialization.

```python

```

#### `backend/app/routers/chat.py`

The `chat` module.

```python
from fastapi import APIRouter
from app.ai.gemini_chat import GeminiChat
from app.schemas.chat_request import ChatRequest
from app.schemas.chat_response import ChatResponse

router = APIRouter(tags=['chat'])


@router.post('/chat', response_model=ChatResponse)
def chat(data: ChatRequest):
    return ChatResponse(answer=GeminiChat().reply(data.messages))
```

### 2.12 Database migration

Not applicable: there is no database to migrate.

### 2.13 Gemini client

The API key and model are loaded from backend settings. The client sends conversation messages to Gemini and handles provider errors.

#### `backend/app/ai/__init__.py`

Package initialization.

```python

```

#### `backend/app/ai/gemini_chat.py`

The `gemini_chat` module.

```python
from fastapi import HTTPException
from google import genai
from google.genai import types
from app.core.settings import settings
from app.schemas.chat_message import ChatMessage


class GeminiChat:
    def reply(self, messages: list[ChatMessage]) -> str:
        if not settings.gemini_api_key or not settings.gemini_model or settings.gemini_api_key.startswith('replace-'):
            raise HTTPException(503, 'Set GEMINI_API_KEY and GEMINI_MODEL in backend/.env.')
        try:
            client = genai.Client(api_key=settings.gemini_api_key)
            contents = [types.Content(role=m.role, parts=[types.Part.from_text(text=m.text)]) for m in messages]
            response = client.models.generate_content(model=settings.gemini_model, contents=contents)
            if not response.text:
                raise ValueError('Empty response')
            return response.text
        except Exception as exc:
            raise HTTPException(502, 'Gemini could not respond. Check your model, key, and quota, then try again.') from exc
```

### 2.14 Follow a request through the backend

1. The browser sends its recent message array to the chat endpoint.
2. Pydantic validates the request and the router invokes the Gemini client.
3. The client reads backend configuration, calls Gemini and returns the response.
4. The router returns the answer to the browser; no message is saved on the server.

## 3. How to run the app

# Brightchat: AI Chat App

A small teaching app showing a browser sending a conversation to FastAPI, which calls Gemini. The conversation is kept in browser memory and cleared when the page is refreshed or **New conversation** is selected; no database is required.

Requires Python 3.11 or newer and a Gemini API key from Google AI Studio. From this folder in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
cd backend
Copy-Item .env.example .env
```

Set `GEMINI_API_KEY` and `GEMINI_MODEL` in `backend/.env`, then run `uvicorn app.main:app --reload`. Open `frontend/index.html`. API docs are at `http://127.0.0.1:8000/docs`. Restart the server after changing `.env`. Gemini use may incur charges; do not send private information without appropriate permission.

Follow a request through `frontend/js/app.js`, `backend/app/routers/chat.py`, the schemas, and `backend/app/ai/gemini_chat.py`. The browser sends up to 19 recent messages as context; the API key stays on the server. This classroom prototype does not include authentication or rate limiting, so do not expose it publicly without adding them.

## 4. Frontend code

HTML defines the page, CSS styles it, and JavaScript handles interaction and API requests. User-supplied messages are inserted as text.

#### `frontend/index.html`

Defines the page and accessible form controls.

```html
<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Brightchat — AI learning companion</title><link rel="stylesheet" href="css/style.css"><script src="js/app.js" defer></script></head>
<body><main class="shell"><header><div><span class="brand-icon">✳</span> <strong>brightchat</strong><span class="dot">.</span></div><button id="clear" type="button" class="secondary">New conversation</button></header><section class="intro"><div class="eyebrow">YOUR AI LEARNING COMPANION</div><h1>Curiosity starts here.</h1><p>Ask a question, explore an idea, or learn something new with Gemini.</p></section><section class="chat" aria-label="Conversation"><div id="messages" class="messages" aria-live="polite"><div class="empty"><span>✦</span><h2>What would you like to learn?</h2><p>Start with a question below.</p></div></div><form id="chat-form"><label class="sr-only" for="message">Your message</label><textarea id="message" rows="2" maxlength="4000" required placeholder="Ask anything about what you're learning..."></textarea><button id="send" type="submit">Send message <span>↗</span></button></form><p class="disclaimer">AI can make mistakes. Check important answers.</p></section></main></body></html>
```

#### `frontend/css/style.css`

Defines the visual layout and responsive styles.

```css
:root{font-family:Inter,system-ui,sans-serif;color:#19332d;background:#f3f7f1}*{box-sizing:border-box}body{margin:0}.shell{max-width:1000px;margin:auto;padding:30px 24px}header{display:flex;justify-content:space-between;align-items:center;font-size:1.2rem}.brand-icon{display:inline-grid;place-items:center;background:#254e3a;color:white;border-radius:10px;width:38px;height:38px}.dot{color:#78ac80}.secondary{background:white;color:#254e3a;border:1px solid #d3e0d4}button{border:0;border-radius:10px;padding:12px 17px;font-weight:650;cursor:pointer}.intro{padding:55px 0 25px}.eyebrow{font-size:.72rem;letter-spacing:.15em;font-weight:800;color:#5e8c68}h1{font-size:clamp(2rem,5vw,3.4rem);letter-spacing:-.04em;margin:10px 0}p{color:#708578}.chat{background:white;border:1px solid #dce8de;border-radius:22px;box-shadow:0 14px 40px #284e3010;overflow:hidden}.messages{height:380px;overflow:auto;padding:26px}.empty{text-align:center;padding:70px 0;color:#3c624b}.empty span{font-size:2rem;color:#80af89}.empty h2{font-size:1.1rem}.bubble{max-width:80%;padding:14px 18px;border-radius:16px;margin:12px 0;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.55}.user{margin-left:auto;background:#254e3a;color:white}.model{background:#f0f5ef}.error{color:#9e382f}form{display:flex;gap:12px;border-top:1px solid #e5ece4;padding:18px}textarea{resize:vertical;min-height:54px;flex:1;border:1px solid #d6e3d7;border-radius:10px;padding:14px;font:inherit}#send{background:#254e3a;color:white}button:disabled{opacity:.55;cursor:wait}.disclaimer{text-align:center;font-size:.75rem;margin:0 0 18px}.sr-only{position:absolute;left:-9999px}@media(max-width:600px){.shell{padding:18px}.intro{padding:35px 0 20px}.messages{height:45vh}form{flex-direction:column}.bubble{max-width:95%}}
```

#### `frontend/js/app.js`

Handles the frontend flow and API calls.

```javascript
const API_BASE = 'http://127.0.0.1:8000/api';
const messages = [];
const form = document.querySelector('#chat-form');
const input = document.querySelector('#message');
const display = document.querySelector('#messages');
const send = document.querySelector('#send');
const clear = document.querySelector('#clear');

function render() {
  display.replaceChildren();
  if (!messages.length) {
    const empty=document.createElement('div'); empty.className='empty';
    empty.innerHTML='<span>✦</span><h2>What would you like to learn?</h2><p>Start with a question below.</p>'; display.append(empty);
  }
  for (const message of messages) {
    const bubble=document.createElement('div'); bubble.className=`bubble ${message.role}`; bubble.textContent=message.text; display.append(bubble);
  }
  display.scrollTop=display.scrollHeight;
}
form.addEventListener('submit', async event => {
  event.preventDefault(); const text=input.value.trim(); if (!text) return;
  messages.push({role:'user',text}); input.value=''; render(); send.disabled=true;clear.disabled=true;send.textContent='Thinking...';
  try {
    const response=await fetch(`${API_BASE}/chat`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({messages:messages.slice(-19)})});
    const data=await response.json(); if (!response.ok) throw new Error(data.detail || 'Could not reach the assistant.');
    messages.push({role:'model',text:data.answer}); render();
  } catch(error) { messages.pop(); input.value=text; render(); const note=document.createElement('p');note.className='error';note.textContent=error.message || 'Could not reach the backend.';display.append(note); }
  finally {send.disabled=false;clear.disabled=false;send.textContent='Send message ↗';input.focus()}
});
clear.addEventListener('click',()=>{messages.length=0;render();input.focus()});
```

### 4.1 Follow the frontend flow

1. The user enters a question and the browser adds it to the in-memory conversation.
2. The frontend sends recent messages to the backend and displays the Gemini answer.
3. New conversation or refreshing the page clears the in-memory messages.

