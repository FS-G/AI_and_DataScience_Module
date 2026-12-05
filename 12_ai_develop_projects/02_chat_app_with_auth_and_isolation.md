# AI Chat App with Authentication — Lecture Notes

These notes follow the database, backend, run steps and frontend sequence used in the earlier project lectures. Code blocks reproduce the project files. The real `.env`, local database, environments, caches and installed packages are omitted.

## 1. Database design and tables with ERD

The app uses SQLite by default. SQLAlchemy models describe the schema and Alembic creates it. PK identifies a row; FK links a row to another table.

### 1.1 Entity relationship diagram

`||--o{` means one record can have zero or more related records.

```mermaid
erDiagram
    USERS ||--o{ CONVERSATIONS : owns
    CONVERSATIONS ||--o{ MESSAGES : contains
    USERS {
        int id PK
        string email "unique"
        string password_hash
    }
    CONVERSATIONS {
        int id PK
        int user_id FK
        string title
        datetime created_at
    }
    MESSAGES {
        int id PK
        int conversation_id FK
        string role
        text text
        datetime created_at
    }
```

### 1.2 Tables in simple words

| Table | Purpose | Key detail |
| --- | --- | --- |
| `users` | Stores accounts. | Email is unique; the password is stored as a hash. |
| `conversations` | Stores each chat. | `user_id` identifies its owner. |
| `messages` | Stores user and assistant messages. | `conversation_id` connects each message to a conversation. |

### 1.3 How the data fits together

1. A user signs up or signs in and receives a token.
2. A conversation belongs to that user's account and is saved in SQLite.
3. Messages are saved under the conversation after Gemini successfully replies.
4. A returning user can reopen or delete their conversations.

### 1.4 Authentication and data isolation

Signup hashes passwords with bcrypt; login verifies the hash and returns a signed token that expires after eight hours. The frontend sends the token as a bearer token. The authentication dependency checks it, and the service verifies that the account exists.

Every conversation lookup in the repository includes the signed-in user's ID. Message queries join the conversation and filter by the same owner. Reading, sending and deleting first check ownership; a different user's conversation returns 404. Gemini receives the selected owner's last 18 messages plus the new message. There are no separate roles: this is per-user ownership rather than role-based access control. The token is stored in browser session storage and cleared by sign-out. This is a teaching prototype without rate limiting or password recovery.

## 2. Backend code

FastAPI receives requests, Pydantic validates data, and the backend Gemini client makes the model call. The authenticated version additionally uses dependencies, a service and repository. The following blocks reproduce the project files.

### 2.1 Setup and application entry point

#### `backend/requirements.txt`

Lists the required Python packages.

```text
fastapi>=0.115,<1
uvicorn>=0.30,<1
sqlalchemy>=2,<3
alembic>=1.13,<2
pydantic-settings>=2,<3
email-validator>=2,<3
PyJWT>=2.8,<3
passlib[bcrypt]>=1.7.4,<2
bcrypt>=4,<4.1
google-genai>=1,<4
```

#### `backend/.env.example`

Shows configuration names and safe example values.

```text
DATABASE_URL=sqlite:///./chat.db
SECRET_KEY=replace-with-a-long-random-secret
GEMINI_API_KEY=replace-with-your-gemini-api-key
GEMINI_MODEL=gemini-2.5-flash
```

#### `backend/alembic.ini`

Configures Alembic.

```ini
[alembic]
script_location = alembic
prepend_sys_path = .
sqlalchemy.url = sqlite:///./chat.db
```

#### `backend/app/main.py`

Creates the FastAPI app, middleware and routers.

```python
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.core.exception_handlers import register_exception_handlers
from app.routers import auth, chat

app = FastAPI(title='Brightchat with authentication')
app.add_middleware(CORSMiddleware, allow_origins=['null', 'http://localhost:5500', 'http://127.0.0.1:5500'], allow_methods=['GET', 'POST', 'DELETE'], allow_headers=['Authorization', 'Content-Type'])
register_exception_handlers(app)
app.include_router(auth.router, prefix='/api')
app.include_router(chat.router, prefix='/api')
```

### 2.2 Core settings and error handlers

Settings load configuration from the backend environment. The authenticated app also provides shared error handlers.

#### `backend/app/core/__init__.py`

Package initialization.

```python

```

#### `backend/app/core/exception_handlers.py`

The `exception_handlers` module.

```python
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from app.exceptions.app_error import AppError

def register_exception_handlers(app: FastAPI):
    @app.exception_handler(AppError)
    async def app_error(request: Request, exc: AppError):
        return JSONResponse(status_code=exc.status, content={'code': exc.code, 'message': exc.message})
    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        return JSONResponse(status_code=422, content={'code': 'validation_error', 'message': 'Please check the submitted information.'})
```

#### `backend/app/core/settings.py`

The `settings` module.

```python
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', extra='ignore')
    database_url: str = 'sqlite:///./chat.db'
    secret_key: str = 'replace-with-a-long-random-secret'
    gemini_api_key: str = ''
    gemini_model: str = ''

settings = Settings()
```

### 2.3 Database engine and sessions

The database package registers models, configures the engine and provides sessions. SQLite foreign keys are enabled.

#### `backend/app/db/__init__.py`

Package initialization.

```python
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from app.core.settings import settings
from app.db.base import Base
from app.models.user import User
from app.models.conversation import Conversation
from app.models.message import Message

sqlite = settings.database_url.startswith('sqlite')
engine = create_engine(settings.database_url, connect_args={'check_same_thread': False} if sqlite else {})
if sqlite:
    @event.listens_for(engine, 'connect')
    def enable_foreign_keys(connection, record):
        connection.execute('PRAGMA foreign_keys=ON')
sessions = sessionmaker(bind=engine, expire_on_commit=False)
def get_db():
    with sessions() as session:
        yield session
```

#### `backend/app/db/base.py`

The `base` module.

```python
from sqlalchemy.orm import DeclarativeBase

class Base(DeclarativeBase):
    pass
```

### 2.4 Database models

Models define accounts, conversations and messages.

#### `backend/app/models/__init__.py`

Package initialization.

```python

```

#### `backend/app/models/conversation.py`

The `conversation` module.

```python
from datetime import datetime, timezone
from sqlalchemy import DateTime, ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column
from app.db.base import Base

class Conversation(Base):
    __tablename__ = 'conversations'
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey('users.id', ondelete='CASCADE'), index=True)
    title: Mapped[str] = mapped_column(String(100), default='New conversation')
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None))
```

#### `backend/app/models/message.py`

The `message` module.

```python
from datetime import datetime, timezone
from sqlalchemy import DateTime, ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column
from app.db.base import Base

class Message(Base):
    __tablename__ = 'messages'
    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[int] = mapped_column(ForeignKey('conversations.id', ondelete='CASCADE'), index=True)
    role: Mapped[str] = mapped_column(String(10))
    text: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None))
```

#### `backend/app/models/user.py`

The `user` module.

```python
from sqlalchemy import String
from sqlalchemy.orm import Mapped, mapped_column
from app.db.base import Base

class User(Base):
    __tablename__ = 'users'
    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
```

### 2.5 Role enum

This application has no role enum. Access is based on authentication and conversation ownership.

### 2.6 Application exception

Application errors carry a status, code and message.

#### `backend/app/exceptions/__init__.py`

Package initialization.

```python

```

#### `backend/app/exceptions/app_error.py`

The `app_error` module.

```python
class AppError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message
        super().__init__(message)
```

### 2.7 Request and response schemas

Pydantic schemas define the data accepted and returned by the API.

#### `backend/app/schemas/__init__.py`

Package initialization.

```python

```

#### `backend/app/schemas/conversation_out.py`

The `conversation_out` module.

```python
from datetime import datetime
from pydantic import BaseModel, ConfigDict

class ConversationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    title: str
    created_at: datetime
```

#### `backend/app/schemas/credentials.py`

The `credentials` module.

```python
from pydantic import BaseModel, EmailStr, Field, field_validator

class Credentials(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=72)
    @field_validator('password')
    @classmethod
    def password_bytes(cls, value):
        if len(value.encode('utf-8')) > 72:
            raise ValueError('Password must be at most 72 UTF-8 bytes.')
        return value
```

#### `backend/app/schemas/message_input.py`

The `message_input` module.

```python
from pydantic import BaseModel, Field, field_validator

class MessageInput(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    @field_validator('text')
    @classmethod
    def nonempty(cls, value):
        value = value.strip()
        if not value: raise ValueError('Message cannot be empty.')
        return value
```

#### `backend/app/schemas/message_out.py`

The `message_out` module.

```python
from datetime import datetime
from pydantic import BaseModel, ConfigDict

class MessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    role: str
    text: str
    created_at: datetime
```

#### `backend/app/schemas/token_out.py`

The `token_out` module.

```python
from pydantic import BaseModel

class TokenOut(BaseModel):
    access_token: str
```

#### `backend/app/schemas/user_out.py`

The `user_out` module.

```python
from pydantic import BaseModel, ConfigDict

class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    email: str
```

### 2.8 Authentication and dependencies

These dependencies validate bearer tokens and assemble the service and database session.

#### `backend/app/dependencies/__init__.py`

Package initialization.

```python

```

#### `backend/app/dependencies/auth.py`

The `auth` module.

```python
import jwt
from fastapi import Header
from app.core.settings import settings
from app.exceptions.app_error import AppError

def current_user(authorization: str | None = Header(default=None)) -> int:
    try:
        scheme, token = (authorization or '').split(' ', 1)
        if scheme.lower() != 'bearer': raise ValueError()
        return int(jwt.decode(token, settings.secret_key, algorithms=['HS256'], options={'require': ['exp', 'sub']})['sub'])
    except (ValueError, KeyError, TypeError, jwt.PyJWTError):
        raise AppError(401, 'unauthorized', 'Please sign in.')
```

#### `backend/app/dependencies/services.py`

The `services` module.

```python
from fastapi import Depends
from sqlalchemy.orm import Session
from app.db import get_db
from app.ai.gemini_chat import GeminiChat
from app.repositories.chat_repository import ChatRepository
from app.services.chat_service import ChatService

def service_factory(db: Session = Depends(get_db)):
    return ChatService(ChatRepository(db), GeminiChat())
```

### 2.9 Database repository

The repository performs database operations and scopes conversation and message queries to the owner.

#### `backend/app/repositories/__init__.py`

Package initialization.

```python

```

#### `backend/app/repositories/chat_repository.py`

The `chat_repository` module.

```python
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.models.user import User
from app.models.conversation import Conversation
from app.models.message import Message

class ChatRepository:
    def __init__(self, db: Session): self.db = db
    def user_by_email(self, email): return self.db.scalar(select(User).where(User.email == email))
    def user(self, user_id): return self.db.get(User, user_id)
    def conversations(self, user_id): return self.db.scalars(select(Conversation).where(Conversation.user_id == user_id).order_by(Conversation.id.desc())).all()
    def conversation(self, user_id, conversation_id): return self.db.scalar(select(Conversation).where(Conversation.id == conversation_id, Conversation.user_id == user_id))
    def messages(self, user_id, conversation_id):
        return self.db.scalars(select(Message).join(Conversation).where(Conversation.user_id == user_id, Conversation.id == conversation_id).order_by(Message.id)).all()
    def add(self, obj): self.db.add(obj)
    def delete(self, obj): self.db.delete(obj)
    def save(self): self.db.commit()
```

### 2.10 Application service

The service handles account operations, ownership checks, conversation operations and interaction with the Gemini client.

#### `backend/app/services/__init__.py`

Package initialization.

```python

```

#### `backend/app/services/chat_service.py`

The `chat_service` module.

```python
from datetime import datetime, timedelta, timezone
import jwt
from passlib.context import CryptContext
from sqlalchemy.exc import IntegrityError
from app.ai.gemini_chat import GeminiChat
from app.core.settings import settings
from app.exceptions.app_error import AppError
from app.models.user import User
from app.models.conversation import Conversation
from app.models.message import Message
from app.repositories.chat_repository import ChatRepository

class ChatService:
    def __init__(self, repository: ChatRepository, ai: GeminiChat):
        self.repo, self.ai = repository, ai
        self.passwords = CryptContext(schemes=['bcrypt'], deprecated='auto')
    def token(self, user):
        if not settings.secret_key or settings.secret_key.startswith('replace-'):
            raise AppError(503, 'not_configured', 'Set a random SECRET_KEY in backend/.env.')
        return {'access_token': jwt.encode({'sub': str(user.id), 'exp': datetime.now(timezone.utc) + timedelta(hours=8)}, settings.secret_key, algorithm='HS256')}
    def signup(self, data):
        if not settings.secret_key or settings.secret_key.startswith('replace-'):
            raise AppError(503, 'not_configured', 'Set a random SECRET_KEY in backend/.env.')
        email = str(data.email).lower()
        if self.repo.user_by_email(email): raise AppError(409, 'email_exists', 'An account with this email already exists.')
        user = User(email=email, password_hash=self.passwords.hash(data.password))
        self.repo.add(user)
        try: self.repo.save()
        except IntegrityError: raise AppError(409, 'email_exists', 'An account with this email already exists.')
        return self.token(user)
    def login(self, data):
        user = self.repo.user_by_email(str(data.email).lower())
        if not user or not self.passwords.verify(data.password, user.password_hash): raise AppError(401, 'invalid_credentials', 'Invalid email or password.')
        return self.token(user)
    def user(self, user_id):
        user = self.repo.user(user_id)
        if not user: raise AppError(401, 'unauthorized', 'Please sign in.')
        return user
    def conversation(self, user_id, conversation_id):
        self.user(user_id)
        item = self.repo.conversation(user_id, conversation_id)
        if not item: raise AppError(404, 'not_found', 'Conversation not found.')
        return item
    def conversations(self, user_id):
        self.user(user_id)
        return self.repo.conversations(user_id)
    def create_conversation(self, user_id):
        self.user(user_id)
        item = Conversation(user_id=user_id, title='New conversation')
        self.repo.add(item); self.repo.save(); return item
    def messages(self, user_id, conversation_id):
        self.conversation(user_id, conversation_id)
        return self.repo.messages(user_id, conversation_id)
    def send(self, user_id, conversation_id, text):
        conversation = self.conversation(user_id, conversation_id)
        history = self.repo.messages(user_id, conversation_id)
        context = [{'role': m.role, 'text': m.text} for m in history[-18:]] + [{'role': 'user', 'text': text}]
        answer = self.ai.reply(context)
        self.repo.add(Message(conversation_id=conversation.id, role='user', text=text))
        self.repo.add(Message(conversation_id=conversation.id, role='model', text=answer))
        if not history: conversation.title = text[:100]
        self.repo.save()
        return self.repo.messages(user_id, conversation_id)
    def delete(self, user_id, conversation_id):
        item = self.conversation(user_id, conversation_id)
        self.repo.delete(item); self.repo.save()
```

### 2.11 API routers

Routers define the HTTP endpoints.

#### `backend/app/routers/__init__.py`

Package initialization.

```python

```

#### `backend/app/routers/auth.py`

The `auth` module.

```python
from fastapi import APIRouter, Depends
from app.dependencies.auth import current_user
from app.dependencies.services import service_factory
from app.schemas.credentials import Credentials
from app.schemas.token_out import TokenOut
from app.schemas.user_out import UserOut
from app.services.chat_service import ChatService

router = APIRouter(prefix='/auth', tags=['auth'])
@router.post('/signup', response_model=TokenOut, status_code=201)
def signup(data: Credentials, service: ChatService = Depends(service_factory)): return service.signup(data)
@router.post('/login', response_model=TokenOut)
def login(data: Credentials, service: ChatService = Depends(service_factory)): return service.login(data)
@router.get('/me', response_model=UserOut)
def me(user_id: int = Depends(current_user), service: ChatService = Depends(service_factory)): return service.user(user_id)
```

#### `backend/app/routers/chat.py`

The `chat` module.

```python
from fastapi import APIRouter, Depends, Response
from app.dependencies.auth import current_user
from app.dependencies.services import service_factory
from app.schemas.conversation_out import ConversationOut
from app.schemas.message_input import MessageInput
from app.schemas.message_out import MessageOut
from app.services.chat_service import ChatService

router = APIRouter(prefix='/conversations', tags=['conversations'])
@router.get('', response_model=list[ConversationOut])
def list_conversations(user_id: int = Depends(current_user), service: ChatService = Depends(service_factory)): return service.conversations(user_id)
@router.post('', response_model=ConversationOut, status_code=201)
def create_conversation(user_id: int = Depends(current_user), service: ChatService = Depends(service_factory)): return service.create_conversation(user_id)
@router.get('/{conversation_id}/messages', response_model=list[MessageOut])
def messages(conversation_id: int, user_id: int = Depends(current_user), service: ChatService = Depends(service_factory)): return service.messages(user_id, conversation_id)
@router.post('/{conversation_id}/messages', response_model=list[MessageOut])
def send(conversation_id: int, data: MessageInput, user_id: int = Depends(current_user), service: ChatService = Depends(service_factory)): return service.send(user_id, conversation_id, data.text)
@router.delete('/{conversation_id}', status_code=204)
def delete(conversation_id: int, user_id: int = Depends(current_user), service: ChatService = Depends(service_factory)):
    service.delete(user_id, conversation_id)
    return Response(status_code=204)
```

### 2.12 Database migration

Alembic creates the SQLite schema from the initial migration.

#### `backend/alembic/env.py`

Connects Alembic to the application database and model metadata.

```python
from alembic import context
from app.db import Base, engine

target_metadata = Base.metadata
if context.is_offline_mode():
    context.configure(url=str(engine.url), target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()
```

#### `backend/alembic/versions/0001_initial.py`

Creates the initial tables and indexes.

```python
from alembic import op
import sqlalchemy as sa

revision = '0001_initial'
down_revision = None
branch_labels = None
depends_on = None

def upgrade():
    op.create_table('users', sa.Column('id', sa.Integer(), primary_key=True), sa.Column('email', sa.String(320), nullable=False), sa.Column('password_hash', sa.String(255), nullable=False))
    op.create_index('ix_users_email', 'users', ['email'], unique=True)
    op.create_table('conversations', sa.Column('id', sa.Integer(), primary_key=True), sa.Column('user_id', sa.Integer(), sa.ForeignKey('users.id', ondelete='CASCADE'), nullable=False), sa.Column('title', sa.String(100), nullable=False), sa.Column('created_at', sa.DateTime(), nullable=False))
    op.create_index('ix_conversations_user_id', 'conversations', ['user_id'])
    op.create_table('messages', sa.Column('id', sa.Integer(), primary_key=True), sa.Column('conversation_id', sa.Integer(), sa.ForeignKey('conversations.id', ondelete='CASCADE'), nullable=False), sa.Column('role', sa.String(10), nullable=False), sa.Column('text', sa.Text(), nullable=False), sa.Column('created_at', sa.DateTime(), nullable=False))
    op.create_index('ix_messages_conversation_id', 'messages', ['conversation_id'])

def downgrade():
    op.drop_table('messages')
    op.drop_table('conversations')
    op.drop_table('users')
```

### 2.13 Gemini client

The API key and model are loaded from backend settings. The client sends conversation messages to Gemini and handles provider errors.

#### `backend/app/ai/__init__.py`

Package initialization.

```python

```

#### `backend/app/ai/gemini_chat.py`

The `gemini_chat` module.

```python
from google import genai
from google.genai import types
from app.core.settings import settings
from app.exceptions.app_error import AppError

class GeminiChat:
    def reply(self, messages):
        if not settings.gemini_api_key or settings.gemini_api_key.startswith('replace-') or not settings.gemini_model:
            raise AppError(503, 'ai_not_configured', 'Set GEMINI_API_KEY and GEMINI_MODEL in backend/.env.')
        try:
            client = genai.Client(api_key=settings.gemini_api_key)
            contents = [types.Content(role=m['role'], parts=[types.Part.from_text(text=m['text'])]) for m in messages]
            response = client.models.generate_content(model=settings.gemini_model, contents=contents)
            if not response.text: raise ValueError('Empty response')
            return response.text
        except Exception as exc:
            raise AppError(502, 'ai_error', 'Gemini could not respond. Check your model, key and quota.') from exc
```

### 2.14 Follow a request through the backend

1. The frontend sends the bearer token and message to the conversation endpoint.
2. The authentication dependency validates the token; the router validates the message.
3. The service checks the user and owns the conversation lookup through the repository.
4. The Gemini client receives that conversation's recent history and returns a reply.
5. The repository commits both messages and the router returns the saved history.

## 3. How to run the app

# Brightchat with authentication

A teaching app based on `4_ai_chat_app`. Users sign up and sign in, and their conversations and messages are saved in SQLite. Each conversation belongs to one user; all conversation and message operations are scoped to the authenticated owner on the backend. Gemini receives only the selected user's conversation history (up to 18 previous messages plus the new message). The API key stays on the backend.

Requires Python 3.11 or newer and a Gemini API key. In PowerShell, from this folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
cd backend
Copy-Item .env.example .env
```

Set `SECRET_KEY` to a long random value and configure `GEMINI_API_KEY` and `GEMINI_MODEL` in `backend/.env`. Never commit the real `.env`. Then create the database and start the server:

```powershell
alembic upgrade head
uvicorn app.main:app --reload
```

Open `frontend/index.html` and create an account. API docs are at `http://127.0.0.1:8000/docs`. Conversations persist across sign-in and page refresh. Use New conversation to start another and Delete to remove one. Sign-out clears the browser session token; the token expires after eight hours. The default database is `backend/chat.db`. Restart the server after changing `.env`.

This is a learning prototype. Gemini requests may incur charges; do not send sensitive information without appropriate permission. It has no password recovery or rate limiting and is not ready for public deployment.

## 4. Frontend code

HTML defines the page, CSS styles it, and JavaScript handles interaction and API requests. User-supplied messages are inserted as text.

#### `frontend/index.html`

Defines the page and accessible form controls.

```html
<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Brightchat — your AI companion</title><link rel="stylesheet" href="css/style.css"><script src="js/app.js" defer></script></head>
<body><main class="shell"><header><div><span class="brand-icon">✳</span> <strong>brightchat</strong><span class="dot">.</span></div><div><span id="account"></span> <button id="logout" class="secondary" hidden>Sign out</button></div></header>
<section id="auth" class="chat auth"><h1>Welcome to brightchat.</h1><p>Sign in or create your account to keep your conversations.</p><form id="auth-form"><label>Email<input id="email" type="email" autocomplete="email" required></label><label>Password<input id="password" type="password" autocomplete="current-password" minlength="8" maxlength="72" required></label><button id="auth-submit">Sign in</button><button type="button" id="auth-toggle" class="secondary">Create an account</button></form></section>
<section id="workspace" hidden><section class="intro"><div class="eyebrow">YOUR AI LEARNING COMPANION</div><h1>Curiosity starts here.</h1><p>Your conversations are saved to your account.</p></section><section class="chat"><div class="conversation-controls"><label for="conversations">Your conversations</label><select id="conversations"></select><button id="new" class="secondary" type="button">New conversation</button><button id="delete" class="secondary" type="button">Delete</button></div><div id="messages" class="messages" aria-live="polite"></div><form id="chat-form"><label class="sr-only" for="message">Your message</label><textarea id="message" rows="2" maxlength="4000" required placeholder="Ask anything about what you're learning..."></textarea><button id="send">Send message ↗</button></form><p class="disclaimer">AI can make mistakes. Check important answers.</p></section></section><p id="status" role="status" aria-live="polite"></p></main></body></html>
```

#### `frontend/css/style.css`

Defines the visual layout and responsive styles.

```css
:root{font-family:Inter,system-ui,sans-serif;color:#19332d;background:#f3f7f1}*{box-sizing:border-box}body{margin:0}.shell{max-width:1000px;margin:auto;padding:30px 24px}header{display:flex;justify-content:space-between;align-items:center;font-size:1.2rem}.brand-icon{display:inline-grid;place-items:center;background:#254e3a;color:white;border-radius:10px;width:38px;height:38px}.dot{color:#78ac80}.secondary{background:white;color:#254e3a;border:1px solid #d3e0d4}button{border:0;border-radius:10px;padding:12px 17px;font-weight:650;cursor:pointer}.intro{padding:55px 0 25px}.eyebrow{font-size:.72rem;letter-spacing:.15em;font-weight:800;color:#5e8c68}h1{font-size:clamp(2rem,5vw,3.4rem);letter-spacing:-.04em;margin:10px 0}p{color:#708578}.chat{background:white;border:1px solid #dce8de;border-radius:22px;box-shadow:0 14px 40px #284e3010;overflow:hidden}.messages{height:380px;overflow:auto;padding:26px}.empty{text-align:center;padding:70px 0;color:#3c624b}.empty span{font-size:2rem;color:#80af89}.empty h2{font-size:1.1rem}.bubble{max-width:80%;padding:14px 18px;border-radius:16px;margin:12px 0;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.55}.user{margin-left:auto;background:#254e3a;color:white}.model{background:#f0f5ef}.error{color:#9e382f}form{display:flex;gap:12px;border-top:1px solid #e5ece4;padding:18px}textarea{resize:vertical;min-height:54px;flex:1;border:1px solid #d6e3d7;border-radius:10px;padding:14px;font:inherit}#send{background:#254e3a;color:white}button:disabled{opacity:.55;cursor:wait}.disclaimer{text-align:center;font-size:.75rem;margin:0 0 18px}.sr-only{position:absolute;left:-9999px}@media(max-width:600px){.shell{padding:18px}.intro{padding:35px 0 20px}.messages{height:45vh}form{flex-direction:column}.bubble{max-width:95%}}

[hidden]{display:none!important}.auth{max-width:560px;margin:60px auto;padding:30px}.auth form{display:grid;gap:14px}.auth label{display:grid;gap:6px}.auth input,.conversation-controls select{padding:12px;border:1px solid #d9e4e4;border-radius:8px;font:inherit;min-width:0}.conversation-controls{display:flex;gap:10px;align-items:center;flex-wrap:wrap;padding:16px}.conversation-controls select{flex:1;min-width:160px}#status{color:#a43d3d;min-height:1.5em}#account{overflow-wrap:anywhere}
```

#### `frontend/js/app.js`

Handles the frontend flow and API calls.

```javascript
const API = 'http://127.0.0.1:8000/api';
const $ = selector => document.querySelector(selector);
let token = sessionStorage.getItem('brightchat_token') || '';
let selected = null, signup = false, busy = false;
const status = message => { $('#status').textContent = message; };
async function api(path, options = {}) {
  const response = await fetch(API + path, {method: options.method || 'GET', headers: {'Content-Type': 'application/json', ...(token ? {Authorization: `Bearer ${token}`} : {})}, ...(options.body ? {body: JSON.stringify(options.body)} : {})});
  if (response.status === 204) return null;
  const data = await response.json();
  if (!response.ok) { if (response.status === 401 && token) signout(); throw new Error(data.message || data.detail || 'Request failed.'); }
  return data;
}
function signout() { token = ''; selected = null; sessionStorage.removeItem('brightchat_token'); $('#auth').hidden = false; $('#workspace').hidden = true; $('#logout').hidden = true; $('#account').textContent = ''; $('#messages').replaceChildren(); }
function setBusy(value) { busy = value; for (const id of ['send','new','delete','conversations','logout']) $('#'+id).disabled = value; }
function render(messages) {
  const display = $('#messages'); display.replaceChildren();
  if (!messages.length) { const empty = document.createElement('div'); empty.className = 'empty'; empty.textContent = 'Start with a question below.'; display.append(empty); }
  for (const message of messages) { const bubble = document.createElement('div'); bubble.className = `bubble ${message.role}`; bubble.textContent = message.text; display.append(bubble); }
  display.scrollTop = display.scrollHeight;
}
async function loadConversations(preferred = selected) {
  const conversations = await api('/conversations'); const list = $('#conversations'); list.replaceChildren();
  for (const conversation of conversations) { const option = document.createElement('option'); option.value = conversation.id; option.textContent = conversation.title; list.append(option); }
  selected = conversations.some(c => c.id === preferred) ? preferred : (conversations[0]?.id ?? null);
  if (selected !== null) { list.value = selected; render(await api(`/conversations/${selected}/messages`)); } else render([]);
  $('#delete').disabled = selected === null;
}
async function start() { const user = await api('/auth/me'); $('#account').textContent = user.email; $('#auth').hidden = true; $('#workspace').hidden = false; $('#logout').hidden = false; await loadConversations(); }
$('#auth-toggle').onclick = () => { signup = !signup; $('#auth-submit').textContent = signup ? 'Create account' : 'Sign in'; $('#auth-toggle').textContent = signup ? 'Already have an account? Sign in' : 'Create an account'; $('#password').autocomplete = signup ? 'new-password' : 'current-password'; status(''); };
$('#auth-form').onsubmit = async event => { event.preventDefault(); $('#auth-submit').disabled = true; status(''); try { const data = await api(`/auth/${signup ? 'signup' : 'login'}`, {method:'POST', body:{email:$('#email').value, password:$('#password').value}}); token = data.access_token; sessionStorage.setItem('brightchat_token',token); $('#password').value = ''; await start(); } catch (error) { status(error.message); } finally { $('#auth-submit').disabled = false; } };
$('#logout').onclick = () => { signout(); status('Signed out.'); };
$('#new').onclick = async () => { if (busy) return; setBusy(true); try { const item = await api('/conversations',{method:'POST'}); await loadConversations(item.id); status('New conversation created.'); } catch (error) { status(error.message); } finally { setBusy(false); $('#delete').disabled = selected === null; } };
$('#conversations').onchange = async event => { selected = Number(event.target.value); setBusy(true); try { render(await api(`/conversations/${selected}/messages`)); status(''); } catch(error) { status(error.message); } finally { setBusy(false); } };
$('#delete').onclick = async () => { if (selected === null || !confirm('Delete this conversation and its messages?')) return; setBusy(true); try { await api(`/conversations/${selected}`, {method:'DELETE'}); selected = null; await loadConversations(); status('Conversation deleted.'); } catch(error) { status(error.message); } finally { setBusy(false); $('#delete').disabled = selected === null; } };
$('#chat-form').onsubmit = async event => { event.preventDefault(); const text = $('#message').value.trim(); if (!text || busy) return; setBusy(true); status('Thinking...'); try { if (selected === null) { const item = await api('/conversations',{method:'POST'}); selected = item.id; } const messages = await api(`/conversations/${selected}/messages`, {method:'POST',body:{text}}); $('#message').value = ''; await loadConversations(selected); render(messages); status(''); } catch(error) { status(error.message); } finally { setBusy(false); $('#delete').disabled = selected === null; } };
if (token) start().catch(error => { signout(); status(error.message); }); else signout();
```

### 4.1 Follow the frontend flow

1. A user creates an account or signs in. The frontend saves the access token for the browser session.
2. The frontend loads that user's conversation list and messages.
3. The user can start a conversation, send a question, revisit a chat or delete it.
4. Sign-out removes the session token; saved chats remain associated with the account.

