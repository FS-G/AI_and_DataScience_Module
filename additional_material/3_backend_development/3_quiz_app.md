# Live Quiz App — Lecture Notes

These notes explain the current project from the database up. The source code blocks are copied from the project files without changing the code. The real `.env`, the SQLite database, virtual environments, caches, and installed third-party packages are not included: they are local data or dependencies rather than the application source. Empty `__init__.py` files are included to show the full Python package structure.

## 1. Database design and tables with ERD

### 1.1 What the database does

The app stores teacher accounts, their quizzes and questions, the codes students use to join, and each student's progress and answers. SQLite is the default database. SQLAlchemy models describe the tables, while Alembic migrations create and update the database structure. Each table has an `id` primary key (PK). A foreign key (FK) points to a row in another table.

### 1.2 Entity relationship diagram (ERD)

Read `||--o{` as “one row can be connected to zero or many rows.” The final relationship to `ANSWER_OPTIONS` is optional because a timed-out answer has no selected option.

```mermaid
erDiagram
    TEACHERS ||--o{ QUIZZES : owns
    TEACHERS ||--o{ GAME_SESSIONS : hosts
    QUIZZES ||--o{ QUESTIONS : contains
    QUIZZES ||--o{ GAME_SESSIONS : has
    QUESTIONS ||--o{ ANSWER_OPTIONS : offers
    GAME_SESSIONS ||--o{ PLAYERS : includes
    PLAYERS ||--o{ PLAYER_ANSWERS : submits
    QUESTIONS ||--o{ PLAYER_ANSWERS : receives
    ANSWER_OPTIONS o|--o{ PLAYER_ANSWERS : selected_for

    TEACHERS {
        int id PK
        string email "unique"
        string password_hash
        string display_name
    }
    QUIZZES {
        int id PK
        int teacher_id FK
        string title
        string description
        datetime created_at
        datetime updated_at
    }
    QUESTIONS {
        int id PK
        int quiz_id FK
        string text
        int time_limit_seconds
        int points
        int position
    }
    ANSWER_OPTIONS {
        int id PK
        int question_id FK
        string text
        boolean is_correct
        int position
    }
    GAME_SESSIONS {
        int id PK
        int quiz_id FK
        int host_teacher_id FK
        string join_code "unique"
        string status
        int current_question_index
        datetime question_started_at "nullable"
        int state_version
        datetime host_last_seen_at
        datetime finished_at "nullable"
    }
    PLAYERS {
        int id PK
        int session_id FK
        string nickname
        int total_score
        datetime last_seen_at
        int current_question_index
        datetime question_started_at "nullable"
        datetime finished_at "nullable"
    }
    PLAYER_ANSWERS {
        int id PK
        int player_id FK
        int question_id FK
        int selected_option_id FK "nullable"
        boolean is_correct
        int points_awarded
        int response_time_ms
    }
```

### 1.3 Tables in plain language

| Table | What one row represents | Important details |
| --- | --- | --- |
| `teachers` | One teacher account. | Email is unique; the stored password is a hash, not the original password. |
| `quizzes` | One quiz created by a teacher. | `teacher_id` identifies the owner. |
| `questions` | One question in a quiz. | `position` sets its order; `points` and `time_limit_seconds` control scoring and timing. |
| `answer_options` | One possible answer to a question. | `is_correct` marks the correct option. The request schema requires two to four options and exactly one correct option. |
| `game_sessions` | A quiz participation session and its join code. | The join code is unique. The current app creates an open session with the quiz so that the code is visible immediately. Older session records can also exist. |
| `players` | One participant in one session. | A nickname must be unique within that session. The player's own question index, start time, finish time, and score allow independent progress. |
| `player_answers` | One player's answer to one question. | The `(player_id, question_id)` pair is unique. `selected_option_id` may be empty when time runs out. |

The session also contains question-related fields from the earlier shared-session flow. In the independent flow, the current question and its start time are tracked on the individual `players` row. The database records how many points were awarded; the participant-scores API calculates the maximum from the quiz's current questions and uses it to calculate a percentage. A quiz whose questions total zero points has no percentage.

### 1.4 How the tables work together

1. A teacher signs up; the account is stored in `teachers`.
2. The teacher creates a quiz. A `quizzes` row and an open `game_sessions` row with a six-digit code are created.
3. Each added question goes into `questions`; its choices go into `answer_options`.
4. A student enters the code and a nickname. The app creates a `players` row and returns a player token.
5. Each submitted or timed-out answer is recorded in `player_answers`. The player's question index advances independently and the score is updated.
6. The teacher's participant-scores view collects players belonging to the quiz's sessions.

## 2. Backend code

The backend is a FastAPI application. A browser sends an HTTP request to a router; the router passes the work to `QuizAppService`; the service applies the rules and uses `QuizRepository` for database queries and saves. Pydantic schemas validate input and shape output. Authentication dependencies read and validate bearer tokens. All file listings in this section are the existing project code, shown in full.

### 2.1 Application startup and configuration

#### `backend/requirements.txt`

The Python packages used by the backend.

```text
fastapi>=0.115,<1
uvicorn>=0.30,<1
sqlalchemy>=2.0,<3
psycopg2-binary>=2.9,<3
alembic>=1.13,<2
pydantic-settings>=2.0,<3
PyJWT>=2.8,<3
passlib[bcrypt]>=1.7.4,<2
bcrypt>=4,<4.1
email-validator>=2,<3
```

#### `backend/.env.example`

An example configuration file. The real `.env` is not reproduced.

```text
DATABASE_URL=sqlite:///./quiz.db
SECRET_KEY=replace-with-a-long-random-secret
```

#### `backend/alembic.ini`

Alembic configuration: where migrations live and the default database URL.

```ini
[alembic]
script_location = alembic
prepend_sys_path = .
sqlalchemy.url = sqlite:///./quiz.db
```

#### `backend/app/__init__.py`

This empty file marks `app` as a Python package.

```python
```

#### `backend/app/settings.py`

Pydantic settings load the database URL and secret key from the environment or `.env`.

```python
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "sqlite:///./quiz.db"
    secret_key: str = "development-only-change-this-secret"


settings = Settings()
```

#### `backend/app/main.py`

Creates the FastAPI app, configures CORS, registers error handlers, and adds API routes. The frontend is separate.

```python
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api import router
from app.core.exception_handlers import register_exception_handlers

app = FastAPI(title="Live Quiz")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["null", "http://localhost:5500", "http://127.0.0.1:5500"],
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
)
register_exception_handlers(app)
app.include_router(router, prefix="/api")
```

#### `backend/app/api.py`

Combines the resource routers under one router.

```python
from fastapi import APIRouter
from app.routers import auth, quiz, question, session, player, game, result

router = APIRouter()
for resource in (auth, quiz, question, session, player, game, result):
    router.include_router(resource.router)
```

#### `backend/app/schemas.py`

Defines request and response models. The question validator checks the number and correctness of options.

```python
from datetime import datetime

from app.enums.session_status import SessionStatus

from pydantic import BaseModel, ConfigDict, EmailStr, Field, model_validator


class Schema(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class Signup(Schema):
    email: EmailStr
    password: str = Field(min_length=8, max_length=72)
    display_name: str = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def password_bytes(self):
        if len(self.password.encode("utf-8")) > 72:
            raise ValueError("Password must be at most 72 UTF-8 bytes")
        return self


class Login(Schema):
    email: EmailStr
    password: str


class TeacherOut(Schema):
    id: int
    email: str
    display_name: str


class TokenOut(Schema):
    access_token: str
    token_type: str = "bearer"


class QuizInput(Schema):
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=1000)


class OptionInput(Schema):
    text: str = Field(min_length=1, max_length=500)
    is_correct: bool


class QuestionInput(Schema):
    text: str = Field(min_length=1, max_length=1000)
    time_limit_seconds: int = Field(default=20, ge=5, le=120)
    points: int = Field(default=1, ge=0)
    options: list[OptionInput] = Field(min_length=2, max_length=4)

    @model_validator(mode="after")
    def one_correct(self):
        if sum(option.is_correct for option in self.options) != 1:
            raise ValueError("Exactly one option must be correct")
        return self


class OrderInput(Schema):
    question_ids: list[int]


class SessionInput(Schema):
    quiz_id: int


class JoinInput(Schema):
    nickname: str = Field(min_length=2, max_length=20, pattern=r".*\S.*")


class AnswerInput(Schema):
    question_id: int
    selected_option_id: int


class OptionOut(Schema):
    id: int
    text: str


class TeacherOptionOut(OptionOut):
    is_correct: bool


class QuestionOut(Schema):
    id: int
    text: str
    time_limit_seconds: int
    points: int
    position: int
    options: list[OptionOut]


class TeacherQuestionOut(QuestionOut):
    options: list[TeacherOptionOut]


class QuizOut(Schema):
    id: int
    title: str
    description: str
    created_at: datetime
    updated_at: datetime
    questions: list[TeacherQuestionOut]
    join_code: str


class ParticipantScoresOut(Schema):
    quiz_id: int
    quiz_title: str
    max_score: int
    players: list["ParticipantScoreOut"]


class SessionOut(Schema):
    id: int
    quiz_id: int
    quiz_title: str
    join_code: str
    status: SessionStatus
    current_question_index: int
    state_version: int
    question_started_at: datetime | None
    finished_at: datetime | None


class SessionLookupOut(Schema):
    join_code: str
    status: SessionStatus
    quiz_title: str


class PlayerOut(Schema):
    id: int
    nickname: str
    total_score: int


class ParticipantScoreOut(PlayerOut):
    percentage: float | None


class JoinOut(Schema):
    player_token: str
    nickname: str


class AnswerResult(Schema):
    is_correct: bool
    points_awarded: int


class AnswerOut(AnswerResult):
    total_score: int


class HostStateOut(SessionOut):
    question: TeacherQuestionOut | None
    players: list[PlayerOut]
    answer_count: int


class PlayerStateOut(SessionOut):
    question: QuestionOut | None
    nickname: str
    total_score: int
    answered: bool
    answer_result: AnswerResult | None


class ResultsOut(Schema):
    session: SessionOut
    players: list[PlayerOut]


class QuestionAnalytics(Schema):
    question_id: int
    text: str
    answers: int
    correct: int


class AnalyticsOut(Schema):
    questions: list[QuestionAnalytics]
```

### 2.2 Database connection and models

#### `backend/app/db/__init__.py`

Imports the models and creates the engine and session provider used by the app.

```python
from app.db.base import Base
from app.db.clock import now
from app.models.teacher import Teacher
from app.models.quiz import Quiz
from app.models.question import Question
from app.models.answer_option import AnswerOption
from app.models.game_session import GameSession
from app.models.player import Player
from app.models.player_answer import PlayerAnswer
from app.db.database import Database
from app.db.session_provider import SessionProvider
from app.settings import settings

engine = Database(settings.database_url).create()
get_db = SessionProvider(engine).provide
```

#### `backend/app/db/base.py`

Defines the declarative base shared by all ORM models.

```python
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass
```

#### `backend/app/db/clock.py`

Provides a UTC timestamp for database fields.

```python
from datetime import datetime, timezone


def now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)
```

#### `backend/app/db/database.py`

Creates the SQLAlchemy engine and enables foreign keys for SQLite connections.

```python
from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine


class Database:
    def __init__(self, url: str) -> None:
        self.__url = url

    def create(self) -> Engine:
        sqlite = self.__url.startswith("sqlite")
        engine = create_engine(
            self.__url, connect_args={"check_same_thread": False} if sqlite else {}
        )
        if sqlite:
            event.listen(engine, "connect", self.__enable_foreign_keys)
        return engine

    @staticmethod
    def __enable_foreign_keys(connection, record) -> None:
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()
```

#### `backend/app/db/session_provider.py`

Provides a database session and closes it after use.

```python
from collections.abc import Iterator

from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker


class SessionProvider:
    def __init__(self, engine: Engine) -> None:
        self.__sessions = sessionmaker(bind=engine, expire_on_commit=False)

    def provide(self) -> Iterator[Session]:
        with self.__sessions() as session:
            yield session
```

### 2.3 Database models

#### `backend/app/models/__init__.py`

This empty `__init__.py` marks its folder as a Python package.

```python
```

#### `backend/app/models/answer_option.py`

Defines an option and whether it is correct.

```python
from __future__ import annotations
from datetime import datetime
from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.db.base import Base
from app.db.clock import now


class AnswerOption(Base):
    __tablename__ = "answer_options"
    id: Mapped[int] = mapped_column(primary_key=True)
    question_id: Mapped[int] = mapped_column(
        ForeignKey("questions.id", ondelete="CASCADE")
    )
    text: Mapped[str] = mapped_column(String(500))
    is_correct: Mapped[bool] = mapped_column(Boolean)
    position: Mapped[int] = mapped_column(Integer)
```

#### `backend/app/models/game_session.py`

Defines a session, its teacher and quiz, and its join code.

```python
from __future__ import annotations
from datetime import datetime
from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.db.base import Base
from app.db.clock import now
from app.enums.session_status import SessionStatus


class GameSession(Base):
    __tablename__ = "game_sessions"
    id: Mapped[int] = mapped_column(primary_key=True)
    quiz_id: Mapped[int] = mapped_column(ForeignKey("quizzes.id"))
    host_teacher_id: Mapped[int] = mapped_column(ForeignKey("teachers.id"))
    join_code: Mapped[str] = mapped_column(String(6), unique=True, index=True)
    status: Mapped[str] = mapped_column(String(20), default=SessionStatus.LOBBY)
    current_question_index: Mapped[int] = mapped_column(Integer, default=-1)
    question_started_at: Mapped[datetime | None] = mapped_column(
        DateTime, nullable=True
    )
    state_version: Mapped[int] = mapped_column(Integer, default=0)
    host_last_seen_at: Mapped[datetime] = mapped_column(DateTime, default=now)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    quiz: Mapped[Quiz] = relationship()
    players: Mapped[list["Player"]] = relationship()
```

#### `backend/app/models/player.py`

Defines a participant and that participant’s independent progress.

```python
from __future__ import annotations
from datetime import datetime
from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.db.base import Base
from app.db.clock import now


class Player(Base):
    __tablename__ = "players"
    __table_args__ = (UniqueConstraint("session_id", "nickname"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("game_sessions.id"))
    nickname: Mapped[str] = mapped_column(String(20))
    total_score: Mapped[int] = mapped_column(Integer, default=0)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime, default=now)
    current_question_index: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    question_started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
```

#### `backend/app/models/player_answer.py`

Defines submitted answers, scoring, response time, and the unique player-question pair.

```python
from __future__ import annotations
from datetime import datetime
from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.db.base import Base
from app.db.clock import now


class PlayerAnswer(Base):
    __tablename__ = "player_answers"
    __table_args__ = (UniqueConstraint("player_id", "question_id"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    player_id: Mapped[int] = mapped_column(ForeignKey("players.id"))
    question_id: Mapped[int] = mapped_column(ForeignKey("questions.id"))
    selected_option_id: Mapped[int | None] = mapped_column(ForeignKey("answer_options.id"), nullable=True)
    is_correct: Mapped[bool] = mapped_column(Boolean)
    points_awarded: Mapped[int] = mapped_column(Integer)
    response_time_ms: Mapped[int] = mapped_column(Integer)
```

#### `backend/app/models/question.py`

Defines questions and their answer options.

```python
from __future__ import annotations
from datetime import datetime
from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.db.base import Base
from app.db.clock import now


class Question(Base):
    __tablename__ = "questions"
    id: Mapped[int] = mapped_column(primary_key=True)
    quiz_id: Mapped[int] = mapped_column(
        ForeignKey("quizzes.id", ondelete="CASCADE"), index=True
    )
    text: Mapped[str] = mapped_column(String(1000))
    time_limit_seconds: Mapped[int] = mapped_column(Integer)
    points: Mapped[int] = mapped_column(Integer)
    position: Mapped[int] = mapped_column(Integer)
    options: Mapped[list["AnswerOption"]] = relationship(
        cascade="all, delete-orphan", order_by="AnswerOption.position"
    )
```

#### `backend/app/models/quiz.py`

Defines quiz ownership, title, description, timestamps, and the question relationship.

```python
from __future__ import annotations
from datetime import datetime
from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.db.base import Base
from app.db.clock import now


class Quiz(Base):
    __tablename__ = "quizzes"
    id: Mapped[int] = mapped_column(primary_key=True)
    teacher_id: Mapped[int] = mapped_column(ForeignKey("teachers.id"), index=True)
    title: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(String(1000), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=now, onupdate=now)
    questions: Mapped[list["Question"]] = relationship(
        cascade="all, delete-orphan", order_by="Question.position"
    )
```

#### `backend/app/models/teacher.py`

Defines the teachers table.

```python
from __future__ import annotations
from datetime import datetime
from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.db.base import Base
from app.db.clock import now


class Teacher(Base):
    __tablename__ = "teachers"
    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    display_name: Mapped[str] = mapped_column(String(100))
```

### 2.4 Statuses and errors

#### `backend/app/enums/__init__.py`

This empty `__init__.py` marks its folder as a Python package.

```python
```

#### `backend/app/enums/game_action.py`

Names the game-control actions used by the backend.

```python
from enum import Enum


class GameAction(str, Enum):
    START = "start"
    NEXT = "next"
    SKIP = "skip"
    END = "end"
```

#### `backend/app/enums/session_status.py`

Names the allowed session status values.

```python
from enum import Enum


class SessionStatus(str, Enum):
    LOBBY = "lobby"
    ACTIVE = "active"
    FINISHED = "finished"
```

### 2.5 Application exceptions

#### `backend/app/exceptions/__init__.py`

This empty `__init__.py` marks its folder as a Python package.

```python
```

#### `backend/app/exceptions/app_error.py`

Defines the app-specific error with an HTTP status, code, and message.

```python
class AppError(Exception):
    def __init__(self, status_code: int, code: str, message: str) -> None:
        self.status_code = status_code
        self.code = code
        self.message = message
        super().__init__(message)
```

### 2.6 Error handlers

#### `backend/app/core/__init__.py`

This empty `__init__.py` marks its folder as a Python package.

```python
```

#### `backend/app/core/exception_handlers.py`

Converts app, HTTP, validation, and unexpected exceptions into JSON responses.

```python
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from app.exceptions.app_error import AppError


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def app_error(request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"code": exc.code, "message": exc.message},
        )

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        detail = (
            exc.detail
            if isinstance(exc.detail, dict)
            else {"code": "http_error", "message": str(exc.detail)}
        )
        return JSONResponse(status_code=exc.status_code, content=detail)

    @app.exception_handler(RequestValidationError)
    async def validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422, content={"code": "validation_error", "message": str(exc)}
        )

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={
                "code": "internal_error",
                "message": "An unexpected error occurred.",
            },
        )
```

### 2.7 Authentication and dependency wiring

#### `backend/app/dependencies/__init__.py`

This empty `__init__.py` marks its folder as a Python package.

```python
```

#### `backend/app/dependencies/auth.py`

Extracts bearer tokens, validates JWTs, and distinguishes teacher tokens from player tokens.

```python
import jwt
from fastapi import Header

from app.exceptions.app_error import AppError
from app.settings import settings

secret = settings.secret_key


def fail(status: int, code: str, message: str):
    raise AppError(status, code, message)


def identity(authorization: str | None, kind: str):
    try:
        scheme, value = (authorization or "").split(" ", 1)
        payload = jwt.decode(value, secret, algorithms=["HS256"])
        if scheme.lower() != "bearer" or payload["kind"] != kind:
            raise ValueError()
        return int(payload["sub"])
    except (ValueError, KeyError, jwt.PyJWTError):
        fail(401, "unauthorized", "A valid token is required.")


def teacher_id(authorization: str | None = Header(default=None)):
    return identity(authorization, "teacher")


def player_id(authorization: str | None = Header(default=None)):
    return identity(authorization, "player")
```

#### `backend/app/dependencies/services.py`

Constructs the service with its repository and game helpers for a request.

```python
from fastapi import Depends
from sqlalchemy.orm import Session

from app.db import get_db
from app.repositories.quiz_repository import QuizRepository
from app.services.quiz_app_service import QuizAppService
from app.game.score_calculator import ScoreCalculator
from app.game.game_engine import GameEngine


def service_factory(db: Session = Depends(get_db)) -> QuizAppService:
    return QuizAppService(QuizRepository(db), ScoreCalculator(), GameEngine())
```

### 2.8 Database repository

#### `backend/app/repositories/__init__.py`

This empty `__init__.py` marks its folder as a Python package.

```python
```

#### `backend/app/repositories/quiz_repository.py`

Contains database operations, including teacher-filtered quiz and session queries and participant-score lookups.

```python
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from app.db import (
    GameSession,
    Player,
    PlayerAnswer,
    Question,
    Quiz,
    Teacher,
)
from app.exceptions.app_error import AppError


class QuizRepository:
    """Repository methods expose the distinct database operations required by the service."""

    def __init__(self, session: Session):
        self.__session = session

    def add(self, item):
        self.__session.add(item)

    def delete(self, item):
        self.__session.delete(item)

    def delete_quiz(self, quiz, owner):
        session_ids = select(GameSession.id).where(GameSession.quiz_id == quiz.id, GameSession.host_teacher_id == owner)
        player_ids = select(Player.id).where(Player.session_id.in_(session_ids))
        self.__session.execute(delete(PlayerAnswer).where(PlayerAnswer.player_id.in_(player_ids)))
        self.__session.execute(delete(Player).where(Player.session_id.in_(session_ids)))
        self.__session.execute(delete(GameSession).where(GameSession.id.in_(session_ids)))
        self.__session.delete(quiz)

    def open_session_for_quiz(self, quiz_id, owner):
        return self.__session.scalar(select(GameSession).where(GameSession.quiz_id == quiz_id, GameSession.host_teacher_id == owner, GameSession.status == "lobby").order_by(GameSession.id.desc()))

    def participants_for_quiz(self, quiz_id, owner):
        return list(self.__session.scalars(select(Player).join(GameSession).where(GameSession.quiz_id == quiz_id, GameSession.host_teacher_id == owner).order_by(Player.total_score.desc(), Player.id)))

    def save(self):
        try:
            self.__session.commit()
        except IntegrityError:
            self.__session.rollback()
            raise AppError(
                409, "conflict", "This record is already in use or cannot be changed."
            )

    def teacher_by_email(self, data):
        return self.__session.scalar(
            select(Teacher).where(Teacher.email == data.email.lower())
        )

    def teacher_by_id(self, owner):
        return self.__session.scalar(select(Teacher).where(Teacher.id == owner))

    def quizzes_for_teacher(self, owner):
        return self.__session.scalars(
            select(Quiz)
            .options(selectinload(Quiz.questions).selectinload(Question.options))
            .where(Quiz.teacher_id == owner)
            .order_by(Quiz.id.desc())
        )

    def join_code_exists(self, code):
        return self.__session.scalar(
            select(GameSession.id).where(GameSession.join_code == code)
        )

    def sessions_for_teacher(self, owner):
        return self.__session.scalars(
            select(GameSession)
            .options(selectinload(GameSession.quiz))
            .where(GameSession.host_teacher_id == owner)
            .order_by(GameSession.id.desc())
        )

    def answers_for_question(self, s, q):
        return self.__session.scalars(
            select(PlayerAnswer)
            .join(Player)
            .where(Player.session_id == s.id, PlayerAnswer.question_id == q.id)
        )

    def answer_for_player(self, p, q):
        return self.__session.scalar(
            select(PlayerAnswer).where(
                PlayerAnswer.player_id == p.id, PlayerAnswer.question_id == q.id
            )
        )

    def answers_for_session(self, s):
        return self.__session.scalars(
            select(PlayerAnswer).join(Player).where(Player.session_id == s.id)
        )

    def quiz_for_teacher(self, quiz_id, owner):
        return self.__session.scalar(
            select(Quiz)
            .options(selectinload(Quiz.questions).selectinload(Question.options))
            .where(Quiz.id == quiz_id, Quiz.teacher_id == owner)
        )

    def session_for_teacher(self, session_id, owner):
        return self.__session.scalar(
            select(GameSession)
            .options(
                selectinload(GameSession.players),
                selectinload(GameSession.quiz)
                .selectinload(Quiz.questions)
                .selectinload(Question.options),
            )
            .where(GameSession.id == session_id, GameSession.host_teacher_id == owner)
        )

    def session_by_code(self, code):
        return self.__session.scalar(
            select(GameSession)
            .options(
                selectinload(GameSession.players),
                selectinload(GameSession.quiz)
                .selectinload(Quiz.questions)
                .selectinload(Question.options),
            )
            .where(GameSession.join_code == code.upper())
        )

    def player_for_session(self, player, session):
        return self.__session.scalar(
            select(Player).where(Player.id == player, Player.session_id == session.id)
        )

    def question_for_teacher(self, question_id, owner):
        return self.__session.scalar(
            select(Question)
            .options(selectinload(Question.options))
            .join(Quiz)
            .where(Question.id == question_id, Quiz.teacher_id == owner)
        )
```

### 2.9 Game rules

#### `backend/app/game/__init__.py`

This empty `__init__.py` marks its folder as a Python package.

```python
```

#### `backend/app/game/game_engine.py`

Handles session status transitions for the existing game-control endpoints.

```python
from app.db.clock import now
from app.enums.game_action import GameAction
from app.enums.session_status import SessionStatus
from app.exceptions.app_error import AppError
from app.models.game_session import GameSession


class GameEngine:
    def advance(self, session: GameSession, action: GameAction) -> None:
        if action == GameAction.START and session.status == SessionStatus.LOBBY:
            session.status = SessionStatus.ACTIVE
            session.current_question_index = 0
            session.question_started_at = now()
        elif (
            action in (GameAction.NEXT, GameAction.SKIP)
            and session.status == SessionStatus.ACTIVE
        ):
            session.current_question_index += 1
            if session.current_question_index >= len(session.quiz.questions):
                session.status = SessionStatus.FINISHED
                session.finished_at = now()
                session.question_started_at = None
            else:
                session.question_started_at = now()
        elif action == GameAction.END and session.status != SessionStatus.FINISHED:
            session.status = SessionStatus.FINISHED
            session.finished_at = now()
            session.question_started_at = None
        else:
            raise AppError(
                409, "invalid_transition", "That action is not available now."
            )
        session.state_version += 1
```

#### `backend/app/game/score_calculator.py`

Awards the question’s configured points for a correct answer and zero for a wrong answer.

```python
class ScoreCalculator:
    def calculate(
        self, points: int, correct: bool, elapsed_ms: int, limit_seconds: int
    ) -> int:
        if not correct:
            return 0
        return points
```

### 2.10 Service: the application workflow

#### `backend/app/services/__init__.py`

This empty `__init__.py` marks its folder as a Python package.

```python
```

#### `backend/app/services/quiz_app_service.py`

The main business logic: accounts, quiz and code creation, joining, independent progress, answer checking, and participant scores.

```python
from __future__ import annotations
from app.exceptions.app_error import AppError
from app.enums.session_status import SessionStatus
from app.enums.game_action import GameAction
from app.game.score_calculator import ScoreCalculator
from app.game.game_engine import GameEngine

import secrets
from datetime import datetime, timedelta, timezone
import jwt
from passlib.context import CryptContext
from app.db import (
    AnswerOption,
    GameSession,
    Player,
    PlayerAnswer,
    Question,
    Quiz,
    Teacher,
    now,
)
from app.schemas import *
from app.settings import settings
from app.repositories.quiz_repository import QuizRepository

passwords = CryptContext(schemes=["bcrypt"], deprecated="auto")
secret = settings.secret_key


class QuizAppService:
    def __init__(
        self,
        repository: QuizRepository,
        score_calculator: ScoreCalculator,
        game_engine: GameEngine,
    ):
        self.__repository = repository
        self.__score_calculator = score_calculator
        self.__game_engine = game_engine

    def execute(self, operation: str, **kwargs):
        return getattr(self, "_QuizAppService__" + operation)(**kwargs)

    def __signup(self, data: Signup):
        teacher = Teacher(
            email=data.email.lower(),
            password_hash=passwords.hash(data.password),
            display_name=data.display_name,
        )
        self.__repository.add(teacher)
        self.__save()
        return {"access_token": self.__token(teacher.id, "teacher")}

    def __login(self, data: Login):
        teacher = self.__repository.teacher_by_email(data)
        if not teacher or not passwords.verify(data.password, teacher.password_hash):
            self.__fail(401, "invalid_credentials", "Invalid email or password.")
        return {"access_token": self.__token(teacher.id, "teacher")}

    def __me(self, owner: int):
        teacher = self.__repository.teacher_by_id(owner)
        if not teacher:
            self.__fail(401, "unauthorized", "Teacher not found.")
        return TeacherOut.model_validate(teacher)

    def __quizzes(self, owner: int):
        return [
            self.__quiz_data(q) for q in self.__repository.quizzes_for_teacher(owner)
        ]

    def __create_quiz(self, data: QuizInput, owner: int):
        q = Quiz(teacher_id=owner, questions=[], **data.model_dump())
        self.__repository.add(q)
        self.__repository.add(GameSession(quiz=q, host_teacher_id=owner, join_code=self.__new_code()))
        self.__save()
        return self.__quiz_data(q)

    def __get_quiz(self, quiz_id: int, owner: int):
        return self.__quiz_data(self.__owned_quiz(quiz_id, owner))

    def __update_quiz(self, quiz_id: int, data: QuizInput, owner: int):
        q = self.__owned_quiz(quiz_id, owner)
        q.title, q.description = (data.title, data.description)
        self.__save()
        return self.__quiz_data(q)

    def __delete_quiz(self, quiz_id: int, owner: int):
        q = self.__owned_quiz(quiz_id, owner)
        self.__repository.delete_quiz(q, owner)
        self.__save()

    def __participants(self, quiz_id: int, owner: int):
        quiz = self.__owned_quiz(quiz_id, owner)
        players = self.__repository.participants_for_quiz(quiz_id, owner)
        max_score = sum(question.points for question in quiz.questions)
        return {
            "quiz_id": quiz.id,
            "quiz_title": quiz.title,
            "max_score": max_score,
            "players": [
                {
                    "id": p.id,
                    "nickname": p.nickname,
                    "total_score": p.total_score,
                    "percentage": round(p.total_score * 100 / max_score, 1) if max_score else None,
                }
                for p in players
            ],
        }

    def __add_question(self, quiz_id: int, data: QuestionInput, owner: int):
        quiz = self.__owned_quiz(quiz_id, owner)
        position = max((item.position for item in quiz.questions), default=-1) + 1
        q = Question(
            quiz_id=quiz.id,
            text=data.text,
            time_limit_seconds=data.time_limit_seconds,
            points=data.points,
            position=position,
        )
        q.options = [
            AnswerOption(**o.model_dump(), position=i)
            for i, o in enumerate(data.options)
        ]
        self.__repository.add(q)
        self.__save()
        return self.__question_data(q, True)

    def __order_questions(self, quiz_id: int, data: OrderInput, owner: int):
        quiz = self.__owned_quiz(quiz_id, owner)
        if len(data.question_ids) != len(quiz.questions) or set(data.question_ids) != {
            q.id for q in quiz.questions
        }:
            self.__fail(422, "invalid_order", "Provide each question exactly once.")
        positions = {qid: i for i, qid in enumerate(data.question_ids)}
        for q in quiz.questions:
            q.position = positions[q.id]
        self.__save()
        return {"question_ids": data.question_ids}

    def __update_question(self, question_id: int, data: QuestionInput, owner: int):
        q = self.__owned_question(question_id, owner)
        q.text, q.time_limit_seconds, q.points = (
            data.text,
            data.time_limit_seconds,
            data.points,
        )
        q.options = [
            AnswerOption(**o.model_dump(), position=i)
            for i, o in enumerate(data.options)
        ]
        self.__save()
        return self.__question_data(q, True)

    def __delete_question(self, question_id: int, owner: int):
        q = self.__owned_question(question_id, owner)
        self.__repository.delete(q)
        self.__save()

    def __create_session(self, data: SessionInput, owner: int):
        quiz = self.__owned_quiz(data.quiz_id, owner)
        if not quiz.questions:
            self.__fail(422, "empty_quiz", "Add a question before hosting.")
        existing = self.__repository.open_session_for_quiz(quiz.id, owner)
        if existing:
            return self.__session_data(existing)
        code = self.__new_code()
        s = GameSession(quiz=quiz, host_teacher_id=owner, join_code=code)
        self.__repository.add(s)
        self.__save()
        return self.__session_data(s)

    def __sessions(self, owner: int):
        return [
            self.__session_data(s)
            for s in self.__repository.sessions_for_teacher(owner)
        ]

    def __lookup_session(self, code: str):
        s = self.__by_code(code)
        return {
            "join_code": s.join_code,
            "status": s.status,
            "quiz_title": s.quiz.title,
        }

    def __join(self, code: str, data: JoinInput):
        s = self.__by_code(code)
        if s.status != SessionStatus.LOBBY:
            self.__fail(
                409, "not_in_lobby", "This session is no longer accepting players."
            )
        if not s.quiz.questions:
            self.__fail(409, "quiz_not_ready", "This quiz does not have any questions yet.")
        p = Player(session_id=s.id, nickname=data.nickname.strip())
        if len(p.nickname) < 2:
            self.__fail(
                422, "invalid_nickname", "Nickname must be at least 2 characters."
            )
        self.__repository.add(p)
        s.state_version += 1
        self.__save()
        return {"player_token": self.__token(p.id, "player"), "nickname": p.nickname}

    def __control(self, session_id: int, request: Request, owner: int):
        action = GameAction(request.url.path.rsplit("/", 1)[-1])
        s = self.__owned_session(session_id, owner)
        current = self.__repository.open_session_for_quiz(s.quiz_id, owner)
        if current and current.id == s.id:
            self.__fail(409, "quiz_always_open", "This quiz code remains open for participants.")
        self.__game_engine.advance(s, action)
        self.__save()
        return self.__session_data(s)

    def __host_state(self, session_id: int, owner: int):
        s = self.__owned_session(session_id, owner)
        s.host_last_seen_at = now()
        self.__save()
        q = self.__current(s)
        return {
            **self.__session_data(s),
            "question": self.__question_data(q, True) if q else None,
            "players": [
                {"id": p.id, "nickname": p.nickname, "total_score": p.total_score}
                for p in s.players
            ],
            "answer_count": len(list(self.__repository.answers_for_question(s, q)))
            if q
            else 0,
        }

    def __player_state(self, code: str, player: int):
        s = self.__by_code(code)
        p = self.__player_for(s, player)
        p.last_seen_at = now()
        q = self.__player_question(s, p)
        while q and p.question_started_at is None and self.__repository.answer_for_player(p, q):
            self.__advance_player(s, p)
            q = self.__player_question(s, p)
        if s.status != SessionStatus.FINISHED and q and p.question_started_at:
            elapsed = (now() - p.question_started_at).total_seconds()
            if elapsed >= q.time_limit_seconds:
                self.__repository.add(PlayerAnswer(player_id=p.id, question_id=q.id, selected_option_id=None, is_correct=False, points_awarded=0, response_time_ms=int(elapsed * 1000)))
                self.__advance_player(s, p)
                q = self.__player_question(s, p)
        if s.status != SessionStatus.FINISHED and q and not p.question_started_at:
            p.question_started_at = now()
        self.__save()
        finished = p.finished_at is not None or s.status == SessionStatus.FINISHED
        return {
            **self.__session_data(s),
            "status": SessionStatus.FINISHED if finished else SessionStatus.ACTIVE,
            "current_question_index": p.current_question_index,
            "question_started_at": p.question_started_at,
            "finished_at": p.finished_at if p.finished_at else s.finished_at,
            "question": self.__question_data(q) if q and not finished else None,
            "nickname": p.nickname,
            "total_score": p.total_score,
            "answered": False,
            "answer_result": None,
        }

    def __answer(self, code: str, data: AnswerInput, player: int):
        s = self.__by_code(code)
        p = self.__player_for(s, player)
        q = self.__player_question(s, p)
        if s.status == SessionStatus.FINISHED or not q or q.id != data.question_id or not p.question_started_at:
            self.__fail(409, "invalid_question", "This question is not active.")
        elapsed = max(0, int((now() - p.question_started_at).total_seconds() * 1000))
        if elapsed > q.time_limit_seconds * 1000:
            self.__fail(409, "time_expired", "Time has expired.")
        option = next((o for o in q.options if o.id == data.selected_option_id), None)
        if not option:
            self.__fail(
                422, "invalid_option", "Option does not belong to this question."
            )
        points = self.__score_calculator.calculate(
            q.points, option.is_correct, elapsed, q.time_limit_seconds
        )
        self.__repository.add(
            PlayerAnswer(
                player_id=p.id,
                question_id=q.id,
                selected_option_id=option.id,
                is_correct=option.is_correct,
                points_awarded=points,
                response_time_ms=elapsed,
            )
        )
        p.total_score += points
        s.state_version += 1
        self.__advance_player(s, p)
        self.__save()
        return {
            "is_correct": option.is_correct,
            "points_awarded": points,
            "total_score": p.total_score,
        }

    def __results(self, session_id: int, owner: int):
        s = self.__owned_session(session_id, owner)
        return {
            "session": self.__session_data(s),
            "players": [
                {"id": p.id, "nickname": p.nickname, "total_score": p.total_score}
                for p in sorted(s.players, key=lambda p: -p.total_score)
            ],
        }

    def __analytics(self, session_id: int, owner: int):
        s = self.__owned_session(session_id, owner)
        answers = list(self.__repository.answers_for_session(s))
        return {
            "questions": [
                {
                    "question_id": q.id,
                    "text": q.text,
                    "answers": sum((a.question_id == q.id for a in answers)),
                    "correct": sum(
                        (a.question_id == q.id and a.is_correct for a in answers)
                    ),
                }
                for q in s.quiz.questions
            ]
        }

    def __fail(self, status: int, code: str, message: str):
        raise AppError(status, code, message)

    def __token(self, subject: int, kind: str):
        return jwt.encode(
            {
                "sub": str(subject),
                "kind": kind,
                "exp": datetime.now(timezone.utc) + timedelta(hours=24),
            },
            secret,
            algorithm="HS256",
        )

    def __owned_quiz(self, quiz_id: int, owner: int):
        quiz = self.__repository.quiz_for_teacher(quiz_id, owner)
        if not quiz:
            self.__fail(404, "not_found", "Quiz not found.")
        return quiz

    def __owned_session(self, session_id: int, owner: int):
        session = self.__repository.session_for_teacher(session_id, owner)
        if not session:
            self.__fail(404, "not_found", "Session not found.")
        return session

    def __by_code(self, code: str):
        session = self.__repository.session_by_code(code)
        if not session:
            self.__fail(404, "not_found", "Session not found.")
        return session

    def __player_for(self, session: GameSession, player: int):
        result = self.__repository.player_for_session(player, session)
        if not result:
            self.__fail(404, "not_found", "Player not found.")
        return result

    def __quiz_data(self, quiz: Quiz):
        session = self.__repository.open_session_for_quiz(quiz.id, quiz.teacher_id)
        if not session:
            self.__fail(409, "quiz_unavailable", "No active join code is available for this quiz.")
        return {
            "id": quiz.id,
            "title": quiz.title,
            "description": quiz.description,
            "created_at": quiz.created_at,
            "updated_at": quiz.updated_at,
            "questions": [self.__question_data(q, True) for q in quiz.questions],
            "join_code": session.join_code,
        }

    def __new_code(self):
        while True:
            code = f"{secrets.randbelow(1000000):06d}"
            if not self.__repository.join_code_exists(code):
                return code

    def __question_data(self, q: Question, reveal: bool = False):
        return {
            "id": q.id,
            "text": q.text,
            "time_limit_seconds": q.time_limit_seconds,
            "points": q.points,
            "position": q.position,
            "options": [
                {
                    "id": o.id,
                    "text": o.text,
                    **({"is_correct": o.is_correct} if reveal else {}),
                }
                for o in q.options
            ],
        }

    def __session_data(self, s: GameSession):
        return {
            "id": s.id,
            "quiz_id": s.quiz_id,
            "quiz_title": s.quiz.title,
            "join_code": s.join_code,
            "status": s.status,
            "current_question_index": s.current_question_index,
            "state_version": s.state_version,
            "question_started_at": s.question_started_at,
            "finished_at": s.finished_at,
        }

    def __save(self):
        self.__repository.save()

    def __owned_question(self, question_id: int, owner: int):
        q = self.__repository.question_for_teacher(question_id, owner)
        if not q:
            self.__fail(404, "not_found", "Question not found.")
        return q

    def __current(self, s: GameSession):
        return (
            s.quiz.questions[s.current_question_index]
            if 0 <= s.current_question_index < len(s.quiz.questions)
            else None
        )

    def __player_question(self, session: GameSession, player: Player):
        if player.current_question_index >= len(session.quiz.questions):
            return None
        return session.quiz.questions[player.current_question_index]

    def __advance_player(self, session: GameSession, player: Player):
        player.current_question_index += 1
        player.question_started_at = None
        if player.current_question_index >= len(session.quiz.questions):
            player.finished_at = now()
```

### 2.11 API routers

#### `backend/app/routers/__init__.py`

This empty `__init__.py` marks its folder as a Python package.

```python
```

#### `backend/app/routers/auth.py`

Routes for teacher signup, login, and the current teacher.

```python
from fastapi import APIRouter, Depends

from app.dependencies.auth import teacher_id
from app.dependencies.services import service_factory
from app.schemas import Login, Signup, TeacherOut, TokenOut
from app.services.quiz_app_service import QuizAppService

router = APIRouter()


@router.post("/auth/signup", response_model=TokenOut, status_code=201)
def signup(data: Signup, service: QuizAppService = Depends(service_factory)):
    return service.execute("signup", data=data)


@router.post("/auth/login", response_model=TokenOut)
def login(data: Login, service: QuizAppService = Depends(service_factory)):
    return service.execute("login", data=data)


@router.get("/auth/me", response_model=TeacherOut)
def me(
    owner: int = Depends(teacher_id), service: QuizAppService = Depends(service_factory)
):
    return service.execute("me", owner=owner)
```

#### `backend/app/routers/game.py`

Routes for game state, session controls, and student answer submission.

```python
from fastapi import APIRouter, Depends, Request

from app.dependencies.auth import player_id, teacher_id
from app.dependencies.services import service_factory
from app.schemas import (
    AnswerInput,
    AnswerOut,
    HostStateOut,
    PlayerStateOut,
    SessionOut,
)
from app.services.quiz_app_service import QuizAppService

router = APIRouter()


@router.post("/sessions/{session_id:int}/start", response_model=SessionOut)
@router.post("/sessions/{session_id:int}/next", response_model=SessionOut)
@router.post("/sessions/{session_id:int}/skip", response_model=SessionOut)
@router.post("/sessions/{session_id:int}/end", response_model=SessionOut)
def control(
    session_id: int,
    request: Request,
    owner: int = Depends(teacher_id),
    service: QuizAppService = Depends(service_factory),
):
    return service.execute(
        "control", session_id=session_id, request=request, owner=owner
    )


@router.get("/sessions/{session_id}/host-state", response_model=HostStateOut)
def host_state(
    session_id: int,
    owner: int = Depends(teacher_id),
    service: QuizAppService = Depends(service_factory),
):
    return service.execute("host_state", session_id=session_id, owner=owner)


@router.get("/sessions/{code}/player-state", response_model=PlayerStateOut)
def player_state(
    code: str,
    player: int = Depends(player_id),
    service: QuizAppService = Depends(service_factory),
):
    return service.execute("player_state", code=code, player=player)


@router.post("/sessions/{code}/answers", response_model=AnswerOut)
def answer(
    code: str,
    data: AnswerInput,
    player: int = Depends(player_id),
    service: QuizAppService = Depends(service_factory),
):
    return service.execute("answer", code=code, data=data, player=player)
```

#### `backend/app/routers/player.py`

Route for a student to join with a nickname.

```python
from fastapi import APIRouter, Depends

from app.dependencies.services import service_factory
from app.schemas import JoinInput, JoinOut
from app.services.quiz_app_service import QuizAppService

router = APIRouter()


@router.post("/sessions/{code}/players", status_code=201, response_model=JoinOut)
def join(
    code: str, data: JoinInput, service: QuizAppService = Depends(service_factory)
):
    return service.execute("join", code=code, data=data)
```

#### `backend/app/routers/question.py`

Routes for adding, updating, deleting, and ordering questions.

```python
from fastapi import APIRouter, Depends

from app.dependencies.auth import teacher_id
from app.dependencies.services import service_factory
from app.schemas import OrderInput, QuestionInput, TeacherQuestionOut
from app.services.quiz_app_service import QuizAppService

router = APIRouter()


@router.post(
    "/quizzes/{quiz_id}/questions", status_code=201, response_model=TeacherQuestionOut
)
def add_question(
    quiz_id: int,
    data: QuestionInput,
    owner: int = Depends(teacher_id),
    service: QuizAppService = Depends(service_factory),
):
    return service.execute("add_question", quiz_id=quiz_id, data=data, owner=owner)


@router.put("/quizzes/{quiz_id}/questions/order", response_model=OrderInput)
def order_questions(
    quiz_id: int,
    data: OrderInput,
    owner: int = Depends(teacher_id),
    service: QuizAppService = Depends(service_factory),
):
    return service.execute("order_questions", quiz_id=quiz_id, data=data, owner=owner)


@router.put("/questions/{question_id}", response_model=TeacherQuestionOut)
def update_question(
    question_id: int,
    data: QuestionInput,
    owner: int = Depends(teacher_id),
    service: QuizAppService = Depends(service_factory),
):
    return service.execute(
        "update_question", question_id=question_id, data=data, owner=owner
    )


@router.delete("/questions/{question_id}", status_code=204)
def delete_question(
    question_id: int,
    owner: int = Depends(teacher_id),
    service: QuizAppService = Depends(service_factory),
):
    return service.execute("delete_question", question_id=question_id, owner=owner)
```

#### `backend/app/routers/quiz.py`

Routes for creating, listing, editing, deleting, and reading quizzes and participant scores.

```python
from fastapi import APIRouter, Depends

from app.dependencies.auth import teacher_id
from app.dependencies.services import service_factory
from app.schemas import ParticipantScoresOut, QuizInput, QuizOut
from app.services.quiz_app_service import QuizAppService

router = APIRouter()


@router.get("/quizzes", response_model=list[QuizOut])
def quizzes(
    owner: int = Depends(teacher_id), service: QuizAppService = Depends(service_factory)
):
    return service.execute("quizzes", owner=owner)


@router.post("/quizzes", status_code=201, response_model=QuizOut)
def create_quiz(
    data: QuizInput,
    owner: int = Depends(teacher_id),
    service: QuizAppService = Depends(service_factory),
):
    return service.execute("create_quiz", data=data, owner=owner)


@router.get("/quizzes/{quiz_id}", response_model=QuizOut)
def get_quiz(
    quiz_id: int,
    owner: int = Depends(teacher_id),
    service: QuizAppService = Depends(service_factory),
):
    return service.execute("get_quiz", quiz_id=quiz_id, owner=owner)


@router.get("/quizzes/{quiz_id}/participants", response_model=ParticipantScoresOut)
def participants(
    quiz_id: int,
    owner: int = Depends(teacher_id),
    service: QuizAppService = Depends(service_factory),
):
    return service.execute("participants", quiz_id=quiz_id, owner=owner)


@router.put("/quizzes/{quiz_id}", response_model=QuizOut)
def update_quiz(
    quiz_id: int,
    data: QuizInput,
    owner: int = Depends(teacher_id),
    service: QuizAppService = Depends(service_factory),
):
    return service.execute("update_quiz", quiz_id=quiz_id, data=data, owner=owner)


@router.delete("/quizzes/{quiz_id}", status_code=204)
def delete_quiz(
    quiz_id: int,
    owner: int = Depends(teacher_id),
    service: QuizAppService = Depends(service_factory),
):
    return service.execute("delete_quiz", quiz_id=quiz_id, owner=owner)
```

#### `backend/app/routers/result.py`

Routes for teacher results and question analytics.

```python
from fastapi import APIRouter, Depends

from app.dependencies.auth import teacher_id
from app.dependencies.services import service_factory
from app.schemas import AnalyticsOut, ResultsOut
from app.services.quiz_app_service import QuizAppService

router = APIRouter()


@router.get("/sessions/{session_id}/results", response_model=ResultsOut)
def results(
    session_id: int,
    owner: int = Depends(teacher_id),
    service: QuizAppService = Depends(service_factory),
):
    return service.execute("results", session_id=session_id, owner=owner)


@router.get("/sessions/{session_id}/analytics", response_model=AnalyticsOut)
def analytics(
    session_id: int,
    owner: int = Depends(teacher_id),
    service: QuizAppService = Depends(service_factory),
):
    return service.execute("analytics", session_id=session_id, owner=owner)
```

#### `backend/app/routers/session.py`

Routes for creating or looking up sessions and their codes.

```python
from fastapi import APIRouter, Depends

from app.dependencies.auth import teacher_id
from app.dependencies.services import service_factory
from app.schemas import SessionInput, SessionLookupOut, SessionOut
from app.services.quiz_app_service import QuizAppService

router = APIRouter()


@router.post("/sessions", status_code=201, response_model=SessionOut)
def create_session(
    data: SessionInput,
    owner: int = Depends(teacher_id),
    service: QuizAppService = Depends(service_factory),
):
    return service.execute("create_session", data=data, owner=owner)


@router.get("/sessions", response_model=list[SessionOut])
def sessions(
    owner: int = Depends(teacher_id), service: QuizAppService = Depends(service_factory)
):
    return service.execute("sessions", owner=owner)


@router.get("/sessions/{code}", response_model=SessionLookupOut)
def lookup_session(code: str, service: QuizAppService = Depends(service_factory)):
    return service.execute("lookup_session", code=code)
```

### 2.12 Alembic migration setup

#### `backend/alembic/env.py`

Connects Alembic to the application engine and ORM metadata.

```python
from alembic import context
from app.db import Base, engine

config = context.config
target_metadata = Base.metadata

if context.is_offline_mode():
    context.configure(
        url=str(engine.url), target_metadata=target_metadata, literal_binds=True
    )
    with context.begin_transaction():
        context.run_migrations()
else:
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()
```

#### `backend/alembic/versions/0001_initial.py`

The initial migration creates the original tables, keys, and indexes.

```python
"""Initial schema."""

from alembic import op
import sqlalchemy as sa

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    # ### commands auto generated by Alembic - please adjust! ###
    op.create_table(
        "teachers",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("email", sa.String(length=320), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column("display_name", sa.String(length=100), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_teachers_email"), "teachers", ["email"], unique=True)
    op.create_table(
        "quizzes",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("teacher_id", sa.Integer(), nullable=False),
        sa.Column("title", sa.String(length=200), nullable=False),
        sa.Column("description", sa.String(length=1000), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(
            ["teacher_id"],
            ["teachers.id"],
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_quizzes_teacher_id"), "quizzes", ["teacher_id"], unique=False
    )
    op.create_table(
        "game_sessions",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("quiz_id", sa.Integer(), nullable=False),
        sa.Column("host_teacher_id", sa.Integer(), nullable=False),
        sa.Column("join_code", sa.String(length=6), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("current_question_index", sa.Integer(), nullable=False),
        sa.Column("question_started_at", sa.DateTime(), nullable=True),
        sa.Column("state_version", sa.Integer(), nullable=False),
        sa.Column("host_last_seen_at", sa.DateTime(), nullable=False),
        sa.Column("finished_at", sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(
            ["host_teacher_id"],
            ["teachers.id"],
        ),
        sa.ForeignKeyConstraint(
            ["quiz_id"],
            ["quizzes.id"],
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_game_sessions_join_code"), "game_sessions", ["join_code"], unique=True
    )
    op.create_table(
        "questions",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("quiz_id", sa.Integer(), nullable=False),
        sa.Column("text", sa.String(length=1000), nullable=False),
        sa.Column("time_limit_seconds", sa.Integer(), nullable=False),
        sa.Column("points", sa.Integer(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(["quiz_id"], ["quizzes.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_questions_quiz_id"), "questions", ["quiz_id"], unique=False
    )
    op.create_table(
        "answer_options",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("question_id", sa.Integer(), nullable=False),
        sa.Column("text", sa.String(length=500), nullable=False),
        sa.Column("is_correct", sa.Boolean(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(["question_id"], ["questions.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "players",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("session_id", sa.Integer(), nullable=False),
        sa.Column("nickname", sa.String(length=20), nullable=False),
        sa.Column("total_score", sa.Integer(), nullable=False),
        sa.Column("last_seen_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["game_sessions.id"],
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("session_id", "nickname"),
    )
    op.create_table(
        "player_answers",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("player_id", sa.Integer(), nullable=False),
        sa.Column("question_id", sa.Integer(), nullable=False),
        sa.Column("selected_option_id", sa.Integer(), nullable=False),
        sa.Column("is_correct", sa.Boolean(), nullable=False),
        sa.Column("points_awarded", sa.Integer(), nullable=False),
        sa.Column("response_time_ms", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(
            ["player_id"],
            ["players.id"],
        ),
        sa.ForeignKeyConstraint(
            ["question_id"],
            ["questions.id"],
        ),
        sa.ForeignKeyConstraint(
            ["selected_option_id"],
            ["answer_options.id"],
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("player_id", "question_id"),
    )
    # ### end Alembic commands ###


def downgrade():
    # ### commands auto generated by Alembic - please adjust! ###
    op.drop_table("player_answers")
    op.drop_table("players")
    op.drop_table("answer_options")
    op.drop_index(op.f("ix_questions_quiz_id"), table_name="questions")
    op.drop_table("questions")
    op.drop_index(op.f("ix_game_sessions_join_code"), table_name="game_sessions")
    op.drop_table("game_sessions")
    op.drop_index(op.f("ix_quizzes_teacher_id"), table_name="quizzes")
    op.drop_table("quizzes")
    op.drop_index(op.f("ix_teachers_email"), table_name="teachers")
    op.drop_table("teachers")
    # ### end Alembic commands ###
```

#### `backend/alembic/versions/0002_player_progress.py`

Adds independent progress fields and permits a timed-out answer to have no option.

```python
"""Track independent player progress and timed-out answers."""
from alembic import op
import sqlalchemy as sa

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("players", sa.Column("current_question_index", sa.Integer(), nullable=False, server_default="0"))
    op.add_column("players", sa.Column("question_started_at", sa.DateTime(), nullable=True))
    op.add_column("players", sa.Column("finished_at", sa.DateTime(), nullable=True))
    with op.batch_alter_table("player_answers") as batch:
        batch.alter_column("selected_option_id", existing_type=sa.Integer(), nullable=True)


def downgrade():
    with op.batch_alter_table("player_answers") as batch:
        batch.alter_column("selected_option_id", existing_type=sa.Integer(), nullable=False)
    op.drop_column("players", "finished_at")
    op.drop_column("players", "question_started_at")
    op.drop_column("players", "current_question_index")
```

#### `backend/alembic/versions/0003_quiz_join_codes.py`

Ensures existing quizzes have an open join code, while preserving existing session records.

```python
"""Create an open join code for each existing quiz."""
import secrets
from datetime import datetime, timezone

from alembic import op
import sqlalchemy as sa

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade():
    connection = op.get_bind()
    quizzes = sa.table("quizzes", sa.column("id", sa.Integer), sa.column("teacher_id", sa.Integer))
    sessions = sa.table(
        "game_sessions", sa.column("id", sa.Integer), sa.column("quiz_id", sa.Integer),
        sa.column("host_teacher_id", sa.Integer), sa.column("join_code", sa.String),
        sa.column("status", sa.String), sa.column("current_question_index", sa.Integer),
        sa.column("question_started_at", sa.DateTime), sa.column("state_version", sa.Integer),
        sa.column("host_last_seen_at", sa.DateTime), sa.column("finished_at", sa.DateTime),
    )
    codes = set(connection.execute(sa.select(sessions.c.join_code)).scalars())
    for quiz in connection.execute(sa.select(quizzes.c.id, quizzes.c.teacher_id)):
        existing = connection.execute(sa.select(sessions.c.id).where(sessions.c.quiz_id == quiz.id, sessions.c.host_teacher_id == quiz.teacher_id, sessions.c.status == "lobby")).first()
        if existing:
            continue
        while True:
            code = f"{secrets.randbelow(1000000):06d}"
            if code not in codes:
                codes.add(code)
                break
        connection.execute(sessions.insert().values(quiz_id=quiz.id, host_teacher_id=quiz.teacher_id, join_code=code, status="lobby", current_question_index=-1, question_started_at=None, state_version=0, host_last_seen_at=datetime.now(timezone.utc).replace(tzinfo=None), finished_at=None))


def downgrade():
    # Existing session and participant records must not be deleted on rollback.
    pass
```

### 2.13 Follow one request through the backend

For example, when a teacher opens participant scores, `routers/quiz.py` receives `GET /api/quizzes/{quiz_id}/participants`. The teacher dependency validates the token. `QuizAppService` checks that the quiz belongs to that teacher, gets the participants through `QuizRepository`, adds up the current question points, and calculates each participant’s percentage. The response schema defines what is returned. Another teacher receives a not-found response for that quiz.

For a student answer, the game router receives the selected question and option. The service checks the player's token, session, current question, and time limit; it does not include the correct option in the student question response. The score calculator returns the question's points for a correct answer or zero for a wrong one. The service saves the answer and advances that player. The frontend shows whether the student's answer was correct without showing the correct choice.

## 3. How to run the app

The following PowerShell steps start from the project root. Python 3.11 or newer is required. The first group is initial setup; if the virtual environment and `.env` already exist, activate the environment and continue from `cd backend` instead of overwriting your configuration.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
cd backend
Copy-Item .env.example .env
```

Open `backend/.env` and replace the example `SECRET_KEY` with a long random value. By default, `DATABASE_URL` points to `sqlite:///./quiz.db` relative to the backend working directory. Then run:

```powershell
alembic upgrade head
uvicorn app.main:app --reload --host 0.0.0.0
```

`alembic upgrade head` creates or updates the database. Keep Uvicorn running and open `frontend/index.html` directly in a browser. The JavaScript sends API calls to the backend at the address configured in `frontend/js/pages/app.js`. To use other devices, follow the local-IP instruction in the project's README. The FastAPI interactive API documentation is available at `http://127.0.0.1:8000/docs` on the backend computer.

## 4. Frontend code

The frontend is plain HTML, CSS, and JavaScript. The HTML provides the page shell; CSS styles the screens; JavaScript renders the views and sends requests to the backend. It saves teacher and player tokens in browser storage, shows the quiz code and participant scores, and periodically polls while a student is playing or the teacher is viewing scores.

#### `frontend/index.html`

The page shell loads the stylesheet and JavaScript. FastAPI does not serve this file.

```html
<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Quizroom — Live quizzes, together</title><link rel="stylesheet" href="css/base.css"></head>
<body><header><a class="brand" href="index.html"> <span class="mark">✳</span> quizroom<span class="brand-dot">.</span></a><div id="header-actions"></div></header><main id="app"></main><div id="toast" role="status"></div><script src="js/pages/app.js"></script></body></html>
```

#### `frontend/css/base.css`

Defines the visual design, form and quiz styles, and responsive layouts.

```css
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
  color-scheme: light;
  --ink: #191c35;
  --muted: #6d738b;
  --purple: #624ee9;
  --purple-dark: #4b38c7;
  --lavender: #efedff;
  --line: #e7e9f1;
  --surface: #ffffff;
  --shadow: 0 20px 70px rgba(41, 38, 95, .07);
  font-family: 'DM Sans', sans-serif;
  font-size: 16px;
  color: var(--ink);
  background: #f8f9fe;
  -webkit-font-smoothing: antialiased;
}
* { box-sizing: border-box; }
body { margin: 0; min-width: 320px; background: #f8f9fe; }
button, input, textarea { font: inherit; }
button { cursor: pointer; border: 0; }
button:disabled { opacity: .55; cursor: not-allowed; }
button:focus-visible, a:focus-visible, input:focus-visible, textarea:focus-visible { outline: 3px solid #a49afe; outline-offset: 3px; }
header { height: 84px; padding: 0 max(6%, calc((100vw - 1320px)/2)); display: flex; align-items: center; justify-content: space-between; gap: 20px; background: rgba(255,255,255,.88); border-bottom: 1px solid #eceef5; }
.brand { display: inline-flex; align-items: center; gap: 10px; color: var(--ink); text-decoration: none; font: 800 1.45rem Manrope,sans-serif; letter-spacing: -.065em; white-space: nowrap; }
.mark { display: inline-grid; place-items: center; width: 37px; height: 37px; background: var(--purple); color: #fff; border-radius: 12px; font-size: 1.45rem; line-height: 1; }
.brand-dot { color: var(--purple); margin-left: -10px; }
#header-actions { display: flex; align-items: center; gap: 9px; }
main { max-width: 1320px; margin: 0 auto; padding: 58px 30px 80px; }
.btn { display: inline-flex; align-items: center; justify-content: center; min-height: 48px; padding: 12px 20px; border: 1px solid transparent; border-radius: 12px; background: var(--purple); color: white; font-weight: 700; line-height: 1.2; transition: background .18s, transform .18s, box-shadow .18s; }
.btn:hover { background: var(--purple-dark); box-shadow: 0 8px 22px rgba(98,78,233,.2); transform: translateY(-1px); }
.btn.secondary { background: var(--lavender); color: #5140c2; }
.btn.light { background: #fff; border-color: #e2e4ee; color: #30344d; }
.btn.light:hover { border-color: #c7c2f4; background: #f9f8ff; box-shadow: none; }
.btn.danger { background: #fff0f1; color: #ab3947; }
.link { padding: 7px; background: transparent; color: #5c4acb; font-weight: 700; border-radius: 7px; }
.link:hover { background: #f0eeff; }
.eyebrow { color: #6555d8; font-size: .75rem; letter-spacing: .13em; font-weight: 800; text-transform: uppercase; }
.muted { color: var(--muted); line-height: 1.7; }
.center { text-align: center; }

/* Landing page */
.hero { display: grid; grid-template-columns: 1fr .94fr; min-height: 530px; align-items: center; gap: clamp(28px, 5vw, 76px); }
.hero-copy { padding: 30px 0; }
.hero-badge { display: inline-flex; align-items: center; gap: 9px; padding: 8px 12px; border: 1px solid #e6e2ff; border-radius: 100px; background: #f1efff; color: #5747c7; font-size: .8rem; font-weight: 700; }
.hero-badge span { font-size: 1rem; line-height: 1; }
.hero h1 { max-width: 680px; margin: 24px 0 20px; font: 800 clamp(3.05rem,5.3vw,5.25rem)/1.06 Manrope,sans-serif; letter-spacing: -.065em; }
.hero h1 span { color: var(--purple); }
.hero-copy > p { max-width: 480px; margin: 0; color: #6c7289; font-size: 1.08rem; line-height: 1.8; }
.hero-buttons { display: flex; gap: 12px; margin-top: 31px; flex-wrap: wrap; }
.hero-buttons .btn { min-height: 54px; padding-inline: 23px; }
.hero-note { display: flex; align-items: center; gap: 9px; margin-top: 28px; color: #7b8093; font-size: .85rem; font-weight: 500; }
.hero-note-icon { color: #42a488; font-weight: 800; }
.hero-art { position: relative; display: grid; place-items: center; min-height: 510px; overflow: hidden; border-radius: 30px; background: #1e1b45; isolation: isolate; }
.hero-art::before { position: absolute; z-index: -1; content: ''; width: 430px; height: 430px; border: 1px solid rgba(255,255,255,.1); border-radius: 50%; box-shadow: 0 0 0 55px rgba(255,255,255,.025), 0 0 0 110px rgba(255,255,255,.02); }
.hero-art::after { position: absolute; z-index: -1; content: ''; inset: 0; background: radial-gradient(circle at 83% 12%, rgba(153,125,255,.38), transparent 37%), radial-gradient(circle at 10% 94%, rgba(100,85,229,.42), transparent 37%); }
.art-spark { position: absolute; color: #c6bfff; font-size: 1.5rem; }
.art-spark.one { top: 12%; left: 13%; }.art-spark.two { right: 10%; bottom: 17%; font-size: 1rem; }
.art-card { width: min(71%, 340px); padding: 24px; border: 1px solid rgba(255,255,255,.9); border-radius: 20px; background: #fff; transform: rotate(-4deg); box-shadow: 0 24px 65px rgba(10,9,35,.27); }
.art-card-top { display: flex; align-items: center; justify-content: space-between; gap: 10px; }
.art-card-top .tag { font-size: .65rem; }
.art-dots { color: #c1c3d3; font-weight: 700; letter-spacing: .12em; }
.art-card h3 { margin: 20px 0 7px; font: 800 1.35rem/1.3 Manrope,sans-serif; letter-spacing: -.04em; }
.art-subtitle { margin: 0 0 18px; color: #9296a8; font-size: .78rem; }
.art-option { display: flex; align-items: center; gap: 11px; padding: 12px; margin-top: 8px; border-radius: 9px; background: #f7f7fb; color: #4f5369; font-size: .82rem; font-weight: 700; }
.art-option i { display: grid; place-items: center; flex: 0 0 23px; width: 23px; height: 23px; border-radius: 6px; background: #e8e4ff; color: #6654dd; font-style: normal; }
.art-option.selected { background: #efedff; color: #5949c8; }.art-option.selected i { background: #6956e7; color: white; }
.art-float { position: absolute; right: 6%; bottom: 11%; display: flex; align-items: center; gap: 11px; padding: 13px 16px; border: 1px solid rgba(255,255,255,.6); border-radius: 14px; background: #fff; box-shadow: 0 16px 36px rgba(10,9,35,.2); }
.art-float-icon { display: grid; place-items: center; width: 37px; height: 37px; border-radius: 11px; background: #e8f7f1; color: #249674; font-size: 1.1rem; font-weight: 800; }
.art-float strong, .art-float small { display: block; }.art-float strong { font: 800 .82rem Manrope,sans-serif; }.art-float small { margin-top: 3px; color: #8c91a3; font-size: .71rem; }
.features { display: grid; grid-template-columns: repeat(3,1fr); margin-top: 48px; padding: 28px 0 0; border-top: 1px solid #e7e9f1; }
.feature { display: flex; align-items: center; gap: 12px; color: #383c53; font-weight: 700; font-size: .9rem; }
.feature-icon { display: grid; place-items: center; flex: 0 0 40px; height: 40px; border-radius: 12px; background: #eeeaff; color: #6553d6; font-size: 1.1rem; }
.feature small { display: block; margin-top: 3px; color: #9297a9; font-size: .78rem; font-weight: 400; }

/* Workspace and game */
.page-head { display: flex; align-items: end; justify-content: space-between; gap: 24px; margin-bottom: 34px; }
.page-head h1, .panel h1 { margin: 8px 0 10px; font: 800 clamp(2rem,3.5vw,2.7rem)/1.15 Manrope,sans-serif; letter-spacing: -.055em; overflow-wrap: anywhere; }
.page-head p { margin: 0; }.page-head .quiz-code { margin-top: 18px; }
.grid { display: grid; grid-template-columns: repeat(auto-fill,minmax(min(100%,310px),1fr)); gap: 20px; }
.card, .panel { background: var(--surface); border: 1px solid #eceef5; border-radius: 20px; box-shadow: var(--shadow); }
.card { padding: 25px; }.panel { max-width: 650px; margin: 0 auto; padding: clamp(25px,4vw,40px); }.panel.wide { max-width: 920px; }
.card h3 { margin: 17px 0 7px; font: 800 1.3rem/1.3 Manrope,sans-serif; letter-spacing: -.04em; overflow-wrap: anywhere; }
.card p { min-height: 48px; margin: 0 0 18px; font-size: .91rem; }.panel h2 { margin-top: 0; font: 800 1.55rem Manrope,sans-serif; letter-spacing: -.04em; }
.card-actions, .row { display: flex; gap: 9px; align-items: center; flex-wrap: wrap; }.card-actions { margin-top: 22px; }.card-actions .btn { min-height: 40px; padding: 10px 13px; font-size: .84rem; }
.tag { display: inline-block; padding: 7px 10px; border-radius: 7px; background: #efedff; color: #5c4bc8; font-size: .72rem; letter-spacing: .06em; font-weight: 800; }
.quiz-code { display: inline-flex; align-items: center; gap: 12px; padding: 10px 14px; border: 1px solid #e8e5fa; border-radius: 10px; background: #f8f7ff; color: #77758b; font-size: .85rem; font-weight: 600; }.quiz-code strong { color: #5141c5; font-size: 1rem; letter-spacing: .12em; }
.form { display: grid; gap: 19px; margin-top: 28px; }.form label { display: grid; gap: 8px; color: #3c4058; font-size: .88rem; font-weight: 700; }.form input, .form textarea { width: 100%; min-width: 0; padding: 14px 15px; border: 1px solid #dfe2ec; border-radius: 10px; background: #fbfcff; color: var(--ink); transition: border-color .15s, box-shadow .15s; }.form input::placeholder, .form textarea::placeholder { color: #a1a5b5; }.form textarea { min-height: 96px; resize: vertical; }.form input:focus, .form textarea:focus { border-color: #8a7ef0; outline: 0; box-shadow: 0 0 0 4px #eeeaff; }.form .btn { margin-top: 3px; }
.empty { padding: 68px 20px; text-align: center; color: #858b9c; }.empty h2 { color: var(--ink); }.empty p { min-height: 0; }
.question { margin-top: 15px; padding: 22px; border: 1px solid #e9ebf2; border-radius: 14px; background: #fdfdff; }.question h3 { margin: 16px 0 8px; font: 800 1.08rem Manrope,sans-serif; }.question p { font-size: .9rem; }.option-editor { display: flex !important; align-items: center; gap: 11px !important; margin-bottom: 10px; }.option-editor input[type=radio] { flex: 0 0 19px; width: 19px; height: 19px; accent-color: var(--purple); box-shadow: none; }
.code { margin: 18px 0; color: var(--purple); font: 800 clamp(3rem,8vw,5rem) Manrope,sans-serif; letter-spacing: .12em; }.players { display: flex; justify-content: center; gap: 8px; flex-wrap: wrap; margin: 25px 0; }.player { padding: 10px 16px; border-radius: 100px; background: #f1efff; color: #594dc9; font-weight: 700; }
.answer-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin: 30px 0 4px; }.answer-grid button { min-height: 100px; padding: 20px; border-radius: 15px; background: #6553dd; color: #fff; font-size: 1.05rem; font-weight: 700; transition: transform .18s, filter .18s; }.answer-grid button:not(:disabled):hover { filter: brightness(.93); transform: translateY(-2px); }.answer-grid button:nth-child(2) { background: #bd6045; }.answer-grid button:nth-child(3) { background: #258c72; }.answer-grid button:nth-child(4) { background: #98720b; }
.leader { display: flex; align-items: center; justify-content: space-between; gap: 20px; padding: 18px 5px; border-bottom: 1px solid #eef0f5; }.leader:last-child { border-bottom: 0; }.leader strong { color: #5c4acb; white-space: nowrap; }.score-details { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; justify-content: flex-end; }.score-details span { min-width: 58px; padding: 6px 9px; border-radius: 8px; background: #f0eeff; color: #5141c5; text-align: center; font-size: .86rem; font-weight: 700; }.back { margin-bottom: 22px; }
#toast { position: fixed; z-index: 10; right: 24px; bottom: 24px; display: none; max-width: min(350px,calc(100vw - 48px)); padding: 15px 19px; border-radius: 12px; background: #24243e; color: white; box-shadow: 0 12px 35px #1e1b4540; }
@media(max-width:800px) { header { height: 72px; padding: 0 22px; } main { padding: 40px 22px 65px; }.hero { grid-template-columns: 1fr; gap: 20px; }.hero-copy { padding: 18px 0; }.hero-art { min-height: 410px; }.hero h1 { max-width: 620px; }.features { gap: 20px; }.page-head { align-items: start; flex-direction: column; } }
@media(max-width:520px) { header { padding: 0 16px; }.brand { font-size: 1.25rem; }.mark { width: 33px; height: 33px; border-radius: 10px; }#header-actions .btn { min-height: 42px; padding: 10px 12px; font-size: .84rem; }main { padding: 29px 17px 55px; }.hero h1 { font-size: clamp(2.75rem,12vw,3.75rem); }.hero-art { min-height: 340px; border-radius: 23px; }.art-card { width: 75%; padding: 19px; }.art-float { right: 4%; bottom: 7%; }.features { grid-template-columns: 1fr; gap: 18px; margin-top: 36px; }.answer-grid { grid-template-columns: 1fr; }.answer-grid button { min-height: 74px; }.form .row { align-items: stretch; }.form .row label { flex: 1 1 130px; }.card-actions .btn { flex-grow: 1; } }
@media(prefers-reduced-motion:reduce) { *, *::before, *::after { transition: none !important; scroll-behavior: auto !important; } }
```

#### `frontend/js/pages/app.js`

Renders the screens, handles clicks and forms, calls the API, and polls for updates.

```javascript
const API_BASE = 'http://127.0.0.1:8000/api';
const app = document.querySelector('#app');
const header = document.querySelector('#header-actions');
let teacherToken = localStorage.getItem('teacherToken') || '';
let playerToken = sessionStorage.getItem('playerToken') || '';
let timer;
let screenVersion = 0;
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const button = (text, action, style='btn') => `<button class="${style}" data-action="${action}">${text}</button>`;
function toast(message) { const node = document.querySelector('#toast'); node.textContent = message; node.style.display = 'block'; setTimeout(() => node.style.display = 'none', 3500); }
async function api(path, {method='GET', body, player=false}={}) { const response = await fetch(API_BASE+path, {method, headers:{'Content-Type':'application/json', ...((player ? playerToken : teacherToken) ? {Authorization:`Bearer ${player ? playerToken : teacherToken}`} : {})}, body:body === undefined ? undefined : JSON.stringify(body)}); if (!response.ok) { const error = await response.json().catch(() => ({})); throw new Error(error.message || 'Something went wrong.'); } return response.status === 204 ? null : response.json(); }
function show(html) { screenVersion++; clearInterval(timer); app.innerHTML = html; header.innerHTML = teacherToken ? button('My quizzes','dashboard','btn light') + ' ' + button('Sign out','signout','link') : button('Teacher log in','login','btn light'); window.scrollTo(0,0); }
function home() { show(`<section class="hero"><div class="hero-copy"><div class="hero-badge"><span>✳</span> MADE FOR CURIOUS MINDS</div><h1>Great questions.<br><span>Brighter moments.</span></h1><p>Bring a little more joy to learning. Create a quiz, share your code, and let curiosity take it from there.</p><div class="hero-buttons">${button('Join a quiz','join')} ${button('I’m a teacher','login','btn light')}</div><div class="hero-note"><span class="hero-note-icon">✓</span> No student account needed</div></div><div class="hero-art" aria-hidden="true"><span class="art-spark one">✳</span><span class="art-spark two">✦</span><div class="art-card"><div class="art-card-top"><span class="tag">A LITTLE CHALLENGE</span><span class="art-dots">•••</span></div><h3>What will you discover today?</h3><p class="art-subtitle">Choose your answer</p><div class="art-option"><i>A</i> Something surprising</div><div class="art-option selected"><i>B</i> Something wonderful</div><div class="art-option"><i>C</i> Something new</div></div><div class="art-float"><span class="art-float-icon">✦</span><span><strong>Nice work!</strong><small>Keep that curiosity going</small></span></div></div></section><div class="features"><div class="feature"><span class="feature-icon">✳</span><span>Simple to create<small>Your quiz, ready in minutes</small></span></div><div class="feature"><span class="feature-icon">◈</span><span>Easy to join<small>Just a code and a nickname</small></span></div><div class="feature"><span class="feature-icon">✦</span><span>Made to learn<small>Every answer is a moment</small></span></div></div>`); }
function auth(mode='login') { const signup = mode === 'signup'; show(`<div class="panel"><div class="eyebrow">FOR TEACHERS</div><h1>${signup?'Create your account':'Welcome back'}</h1><p class="muted">${signup?'Let’s get your classroom playing.':'Log in to manage your quizzes.'}</p><form id="auth" class="form">${signup?'<label>Display name<input name="display_name" required maxlength="100" placeholder="Your name"></label>':''}<label>Email address<input name="email" type="email" required placeholder="you@school.com"></label><label>Password<input name="password" type="password" required minlength="8" placeholder="At least 8 characters"></label><button class="btn">${signup?'Create account':'Log in'}</button></form><p class="center muted">${signup?'Already have an account?':'New to Quizroom?'} ${button(signup?'Log in':'Sign up',signup?'login':'signup','link')}</p></div>`); document.querySelector('#auth').onsubmit = async e => { e.preventDefault(); try { const data = Object.fromEntries(new FormData(e.target)); const result = await api('/auth/'+mode,{method:'POST',body:data}); teacherToken=result.access_token; localStorage.setItem('teacherToken',teacherToken); dashboard(); } catch(err) { toast(err.message); } }; }
async function dashboard() { try { const [quizzes, me] = await Promise.all([api('/quizzes'),api('/auth/me')]); show(`<div class="page-head"><div><div class="eyebrow">YOUR WORKSPACE</div><h1>Hi, ${esc(me.display_name)} 👋</h1><p class="muted">Your quizzes are ready when you are.</p></div><div class="row">${button('+ Create quiz','create')}</div></div>${quizzes.length?`<div class="grid">${quizzes.map(q=>`<article class="card"><span class="tag">${q.questions.length} QUESTION${q.questions.length===1?'':'S'}</span><h3>${esc(q.title)}</h3><p class="muted">${esc(q.description || 'No description yet.')}</p><div class="quiz-code">Quiz code <strong>${esc(q.join_code)}</strong></div><div class="card-actions">${button('Participants score',`participants:${q.id}`)} ${button('Edit',`edit:${q.id}`,'btn light')} ${button('Delete',`delete:${q.id}`,'link')}</div></article>`).join('')}</div>`:'<div class="card empty"><h2>Let’s make your first quiz</h2><p>Questions, answers, and a little friendly competition start here.</p>'+button('+ Create quiz','create')+'</div>'}`); } catch(e) { toast(e.message); auth(); } }
function quizForm(quiz) { show(`<div class="panel"><div class="back">${button('Back','dashboard','link')}</div><h1>${quiz?'Edit quiz':'Create a quiz'}</h1><p class="muted">Give your quiz a name to get started.</p><form id="quiz-form" class="form"><label>Quiz title<input name="title" required maxlength="200" value="${esc(quiz?.title || '')}" placeholder="e.g. The solar system"></label><label>Description<textarea name="description" maxlength="1000" placeholder="What is this quiz about?">${esc(quiz?.description || '')}</textarea></label><button class="btn">${quiz?'Save changes':'Create quiz'}</button></form></div>`); document.querySelector('#quiz-form').onsubmit=async e=>{e.preventDefault();try{const q=await api(quiz?`/quizzes/${quiz.id}`:'/quizzes',{method:quiz?'PUT':'POST',body:Object.fromEntries(new FormData(e.target))}); editor(q.id)}catch(err){toast(err.message)}}; }
async function editor(id) { try { const q=await api(`/quizzes/${id}`); show(`<div class="page-head"><div><div class="back">${button('Back to my quizzes','dashboard','link')}</div><div class="eyebrow">QUIZ EDITOR</div><h1>${esc(q.title)}</h1><p class="muted">${esc(q.description)}</p><div class="quiz-code">Quiz code <strong>${esc(q.join_code)}</strong></div></div><div class="row">${button('Participants score',`participants:${id}`,'btn light')} ${button('Edit details',`details:${id}`,'btn light')} ${button('+ Add question',`question:${id}`)}</div></div><div class="panel wide">${q.questions.length?q.questions.map((x,i)=>`<div class="question"><div class="row"><span class="tag">QUESTION ${i+1}</span><span class="muted">${x.time_limit_seconds} sec · ${x.points} points</span></div><h3>${esc(x.text)}</h3><p class="muted">${x.options.map(o=>`${o.is_correct?'✓ ':''}${esc(o.text)}`).join(' &nbsp; · &nbsp; ')}</p><div class="row">${button('Edit',`qedit:${id}:${x.id}`,'link')} ${button('Delete',`qdelete:${id}:${x.id}`,'link')} ${i?button('Move up',`move:${id}:${i}`,'link'):''}</div></div>`).join(''):'<div class="empty">No questions yet. Add one to get started.</div>'}</div>`); } catch(e){toast(e.message)} }
async function questionForm(quizId, questionId) { let q; if(questionId){const quiz=await api(`/quizzes/${quizId}`);q=quiz.questions.find(x=>x.id===Number(questionId));} show(`<div class="panel"><div class="back">${button('Back to quiz',`edit:${quizId}`,'link')}</div><h1>${q?'Edit question':'Add a question'}</h1><p class="muted">Choose one correct answer.</p><form id="question-form" class="form"><label>Question<input name="text" required maxlength="1000" value="${esc(q?.text||'')}" placeholder="Ask your question"></label><div class="row"><label>Time limit (5–120 seconds)<input name="time_limit_seconds" type="number" min="5" max="120" value="${q?.time_limit_seconds||20}" required></label><label>Points<input name="points" type="number" min="0" value="${q?.points??1}" required></label></div><div id="options">${Array.from({length:4},(_,i)=>`<label class="option-editor"><input type="radio" name="correct" value="${i}" ${q?.options[i]?.is_correct||(!q&&i===0)?'checked':''}><input name="option${i}" value="${esc(q?.options[i]?.text||'')}" placeholder="Option ${i+1}${i<2?' (required)':' (optional)'}" ${i<2?'required':''}></label>`).join('')}</div><button class="btn">Save question</button></form></div>`); document.querySelector('#question-form').onsubmit=async e=>{e.preventDefault();let f=new FormData(e.target);let options=Array.from({length:4},(_,i)=>({text:String(f.get(`option${i}`)).trim(),is_correct:Number(f.get('correct'))===i})).filter(o=>o.text);try{await api(q?`/questions/${q.id}`:`/quizzes/${quizId}/questions`,{method:q?'PUT':'POST',body:{text:f.get('text'),time_limit_seconds:Number(f.get('time_limit_seconds')),points:Number(f.get('points')),options}});editor(quizId)}catch(err){toast(err.message)}}; }
function join() { show(`<div class="panel"><div class="eyebrow">LET’S PLAY</div><h1>Join a game</h1><p class="muted">Enter the code on your teacher’s screen and pick a nickname.</p><form id="join-form" class="form"><label>Game code<input name="code" inputmode="numeric" required maxlength="6" placeholder="6-digit code"></label><label>Nickname<input name="nickname" minlength="2" maxlength="20" required placeholder="What should we call you?"></label><button class="btn">Join game</button></form></div>`); document.querySelector('#join-form').onsubmit=async e=>{e.preventDefault();const f=new FormData(e.target),code=String(f.get('code')).trim();try{const p=await api(`/sessions/${encodeURIComponent(code)}/players`,{method:'POST',body:{nickname:f.get('nickname')}});playerToken=p.player_token;sessionStorage.setItem('playerToken',playerToken);sessionStorage.setItem('playerCode',code);playerScreen(code)}catch(err){toast(err.message)}}; }
async function participants(id) { async function refresh(){try{const result=await api(`/quizzes/${id}/participants`); app.innerHTML=`<div class="page-head"><div><div class="back">${button('Back to my quizzes','dashboard','link')}</div><div class="eyebrow">PARTICIPANT SCORES</div><h1>${esc(result.quiz_title)}</h1><p class="muted">Scores update as participants complete questions.</p></div></div><div class="panel wide">${result.players.length?result.players.map((p,i)=>`<div class="leader"><span>${i+1}. ${esc(p.nickname)}</span><div class="score-details"><strong>${p.total_score} / ${result.max_score} pts</strong><span>${p.percentage === null ? "—" : `${p.percentage}%`}</span></div></div>`).join(''):'<div class="empty">No participants yet. Share the quiz code to get started.</div>'}</div>`}catch(e){clearInterval(timer);toast(e.message)}}show('');await refresh();timer=setInterval(refresh,2000); }
async function playerScreen(code) { async function refresh(){try{const version=screenVersion;const s=await api(`/sessions/${encodeURIComponent(code)}/player-state`,{player:true});if(version!==screenVersion)return;const q=s.question; app.innerHTML=`<div class="panel wide center"><div class="eyebrow">${esc(s.nickname)} · ${s.total_score} POINTS</div>${s.status==='finished'?`<h1>Nice work!</h1><p class="muted">You finished with</p><div class="code">${s.total_score}</div><p class="muted">points</p>${button('Done','home')}`:`<p class="muted">Question ${s.current_question_index+1} · ${q.time_limit_seconds} seconds</p><h1>${esc(q.text)}</h1><div class="answer-grid">${q.options.map(o=>button(esc(o.text),`answer:${code}:${q.id}:${o.id}`)).join('')}</div>`}</div>`;if(s.status==='finished')clearInterval(timer)}catch(e){clearInterval(timer);toast(e.message)}} show('');await refresh();timer=setInterval(refresh,2000); }
function answerFeedback(code, result) { screenVersion++; clearInterval(timer); app.innerHTML=`<div class="panel center"><div class="eyebrow">ANSWER SUBMITTED</div><h1>${result.is_correct?'Correct!':'Wrong'}</h1><p class="muted">+${result.points_awarded} points · ${result.total_score} points total</p>${button('Continue',`continue:${code}`)}</div>`; }
document.addEventListener('click',async e=>{const el=e.target.closest('[data-action]');if(!el)return;const [action,...args]=el.dataset.action.split(':');try{if(action==='home'){sessionStorage.removeItem('playerToken');sessionStorage.removeItem('playerCode');playerToken='';home()}else if(action==='login'||action==='signup')auth(action);else if(action==='join')join();else if(action==='dashboard')dashboard();else if(action==='signout'){teacherToken='';localStorage.removeItem('teacherToken');home()}else if(action==='create')quizForm();else if(action==='edit')editor(args[0]);else if(action==='details')quizForm(await api(`/quizzes/${args[0]}`));else if(action==='delete'){if(confirm('Delete this quiz?')){await api(`/quizzes/${args[0]}`,{method:'DELETE'});dashboard()}}else if(action==='question')questionForm(args[0]);else if(action==='qedit')questionForm(args[0],args[1]);else if(action==='qdelete'){if(confirm('Delete this question?')){await api(`/questions/${args[1]}`,{method:'DELETE'});editor(args[0])}}else if(action==='move'){let q=await api(`/quizzes/${args[0]}`),ids=q.questions.map(x=>x.id),i=Number(args[1]);[ids[i-1],ids[i]]=[ids[i],ids[i-1]];await api(`/quizzes/${args[0]}/questions/order`,{method:'PUT',body:{question_ids:ids}});editor(args[0])}else if(action==='participants')participants(args[0]);else if(action==='answer'){clearInterval(timer);el.disabled=true;try{let result=await api(`/sessions/${args[0]}/answers`,{method:'POST',player:true,body:{question_id:Number(args[1]),selected_option_id:Number(args[2])}});answerFeedback(args[0],result)}catch(error){toast(error.message);playerScreen(args[0])}}else if(action==='continue')playerScreen(args[0])}catch(err){toast(err.message)}});
const activePlayerCode = sessionStorage.getItem('playerCode');
if (playerToken && activePlayerCode) playerScreen(activePlayerCode); else home();
```

### 4.1 Follow the frontend flow

1. `index.html` loads the CSS and JavaScript, and provides the `#app` element where screens are rendered.
2. On the home screen, a teacher can log in or a student can join using a code and nickname.
3. The teacher dashboard fetches quizzes and shows each code. The participant-scores view fetches the scores and refreshes periodically.
4. A student receives one question at a time. After an answer, the feedback screen reports correct or wrong and the points earned; it does not reveal the correct answer for a wrong response.
5. When the quiz is complete, the student sees the final score.
