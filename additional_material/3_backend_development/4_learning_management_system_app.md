# Learning Management System — Lecture Notes

These notes cover the database and ERD, backend code, run steps, and frontend code. Code blocks are copied directly from the project files. Empty `__init__.py` files are included; the real `.env`, database, uploaded files, virtual environments, caches, and installed packages are not application source and are omitted.

## 1. Database design and tables with ERD

The app stores teachers and students, courses, lessons, enrollment, progress, quizzes, and results. SQLite is the default database. SQLAlchemy models describe the tables and Alembic creates them. A primary key (PK) identifies a row; a foreign key (FK) points to a related row.

### 1.1 Entity relationship diagram

In the diagram, `||--o{` means “one can have zero or many.” Teachers and students share the `users` table; `role` distinguishes them.

```mermaid
erDiagram
    USERS ||--o{ COURSES : teaches
    USERS ||--o{ ENROLLMENTS : enrolls
    COURSES ||--o{ ENROLLMENTS : has
    COURSES ||--o{ LESSONS : contains
    USERS ||--o{ LESSON_COMPLETIONS : completes
    LESSONS ||--o{ LESSON_COMPLETIONS : has
    COURSES ||--o{ QUIZZES : contains
    QUIZZES ||--o{ QUESTIONS : contains
    QUESTIONS ||--o{ ANSWER_OPTIONS : offers
    USERS ||--o{ QUIZ_ATTEMPTS : submits
    QUIZZES ||--o{ QUIZ_ATTEMPTS : receives
    USERS {
        int id PK
        string email "unique"
        string password_hash
        string display_name
        string role
    }
    COURSES {
        int id PK
        int teacher_id FK
        string title
        string description
        datetime created_at
    }
    LESSONS {
        int id PK
        int course_id FK
        string title
        text content
        string video_url
        string attachment_name "nullable"
        string attachment_path "nullable"
        int position
    }
    ENROLLMENTS {
        int id PK
        int student_id FK
        int course_id FK
        datetime enrolled_at
    }
    LESSON_COMPLETIONS {
        int id PK
        int student_id FK
        int lesson_id FK
        datetime completed_at
    }
    QUIZZES {
        int id PK
        int course_id FK
        string title
    }
    QUESTIONS {
        int id PK
        int quiz_id FK
        string text
        int position
    }
    ANSWER_OPTIONS {
        int id PK
        int question_id FK
        string text
        boolean is_correct
        int position
    }
    QUIZ_ATTEMPTS {
        int id PK
        int quiz_id FK
        int student_id FK
        int score
        int total
        datetime submitted_at
    }
```

### 1.2 Tables in simple words

| Table | Purpose | Key detail |
| --- | --- | --- |
| `users` | Stores teacher and student accounts. | Email is unique, and passwords are stored as hashes. |
| `courses` | Stores courses. | `teacher_id` identifies the teacher who owns the course. |
| `lessons` | Stores course lessons. | Lessons can have text, a video URL, and optional file information. Uploaded files are saved in the backend `uploads` folder. |
| `enrollments` | Connects students to courses. | The student and course pair is unique. |
| `lesson_completions` | Tracks completed lessons. | The student and lesson pair is unique. |
| `quizzes` | Stores quizzes for courses. | Each quiz belongs to a course. |
| `questions` | Stores questions for quizzes. | `position` determines their order. |
| `answer_options` | Stores the choices for questions. | Each choice has an `is_correct` value. The request validator requires two to four choices and exactly one correct one. |
| `quiz_attempts` | Stores submitted results. | It records the score and total, not each selected answer separately. |

### 1.3 How the data fits together

1. A person signs up as a teacher or student; their account is stored in `users`.
2. A teacher creates a course, then adds lessons and quizzes to it.
3. A student joins a course, creating an enrollment record.
4. When the student marks a lesson complete, a completion record is saved.
5. When the student submits a quiz, the backend checks the answers and stores a score and total as an attempt. Each question is worth one point.

### 1.4 Role-based access control (RBAC)

RBAC means that a user's role determines what they can do. A teacher can create and manage their own courses and view enrolled students and quiz results. A student can discover courses, enroll, access lessons and quizzes in enrolled courses, mark lessons complete, and submit quizzes. The backend checks these permissions; they do not depend only on which buttons the frontend shows.

## 2. Backend code

The backend is a FastAPI application. A router receives a request; Pydantic models validate the data; `LearningService` applies the rules; and `LearningRepository` accesses the database. Dependencies check the user token and construct the service. The following code blocks reproduce the project files in full.

### 2.1 Setup and application entry point

#### `backend/requirements.txt`

Lists the required backend packages.

```text
fastapi>=0.115,<1
uvicorn>=0.30,<1
sqlalchemy>=2.0,<3
alembic>=1.13,<2
pydantic-settings>=2,<3
PyJWT>=2.8,<3
passlib[bcrypt]>=1.7.4,<2
bcrypt>=4,<4.1
email-validator>=2,<3
python-multipart>=0.0.9,<1
psycopg2-binary>=2.9,<3
```

#### `backend/.env.example`

Shows the example database URL and secret-key settings. The real `.env` is not copied.

```text
DATABASE_URL=sqlite:///./learning.db
SECRET_KEY=replace-with-a-long-random-secret
```

#### `backend/alembic.ini`

Alembic configuration. The `[alembic]` section header at the start of the file is required.

```ini
[alembic]
script_location = alembic
prepend_sys_path = .
sqlalchemy.url = sqlite:///./learning.db
```

#### `backend/app/__init__.py`

Marks `app` as a Python package.

```python
```

#### `backend/app/main.py`

Creates the FastAPI app, configures CORS, registers errors, and includes the routers.

```python
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.core.exception_handlers import register_exception_handlers
from app.routers import auth, course, lesson, quiz

app = FastAPI(title='Learning Management System')
app.add_middleware(CORSMiddleware, allow_origins=['null','http://localhost:5500','http://127.0.0.1:5500'], allow_methods=['GET','POST','PUT'], allow_headers=['Authorization','Content-Type'], expose_headers=['Content-Disposition'])
register_exception_handlers(app)
for router in (auth.router, course.router, lesson.router, quiz.router):
    app.include_router(router, prefix='/api')
```

### 2.2 Core settings and error handlers

#### `backend/app/core/__init__.py`

This `__init__.py` marks the folder as a Python package and may collect imports used elsewhere.

```python
```

#### `backend/app/core/exception_handlers.py`

Returns application, validation, and HTTP errors as JSON.

```python
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException
from app.exceptions.app_error import AppError

def register_exception_handlers(app: FastAPI):
    @app.exception_handler(AppError)
    async def app_error(request: Request, exc: AppError):
        return JSONResponse(status_code=exc.status, content={'code': exc.code, 'message': exc.message})
    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        return JSONResponse(status_code=422, content={'code': 'validation_error', 'message': str(exc)})
    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        return JSONResponse(status_code=exc.status_code, content={'code': 'http_error', 'message': str(exc.detail)})
```

#### `backend/app/core/settings.py`

Loads the database URL and secret key.

```python
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', extra='ignore')
    database_url: str = 'sqlite:///./learning.db'
    secret_key: str = 'development-only-change-this-secret'

settings = Settings()
```

### 2.3 Database engine and sessions

#### `backend/app/db/__init__.py`

Imports the models and creates the engine and session provider.

```python
from app.db.base import Base
from app.models.user import User
from app.models.course import Course
from app.models.lesson import Lesson
from app.models.enrollment import Enrollment
from app.models.lesson_completion import LessonCompletion
from app.models.quiz import Quiz
from app.models.question import Question
from app.models.answer_option import AnswerOption
from app.models.quiz_attempt import QuizAttempt
from app.core.settings import settings
from app.db.database import Database
from app.db.session_provider import SessionProvider

engine = Database(settings.database_url).create()
get_db = SessionProvider(engine).provide
```

#### `backend/app/db/base.py`

Defines the base class used by database models.

```python
from sqlalchemy.orm import DeclarativeBase

class Base(DeclarativeBase):
    pass
```

#### `backend/app/db/database.py`

Creates the engine and enables foreign keys for SQLite.

```python
from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine

class Database:
    def __init__(self, url: str):
        self.__url = url

    def create(self) -> Engine:
        sqlite = self.__url.startswith('sqlite')
        engine = create_engine(self.__url, connect_args={'check_same_thread': False} if sqlite else {})
        if sqlite:
            event.listen(engine, 'connect', self.__foreign_keys)
        return engine

    @staticmethod
    def __foreign_keys(connection, record):
        cursor = connection.cursor()
        cursor.execute('PRAGMA foreign_keys=ON')
        cursor.close()
```

#### `backend/app/db/session_provider.py`

Provides a database session for a request.

```python
from collections.abc import Iterator
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

class SessionProvider:
    def __init__(self, engine: Engine):
        self.__sessions = sessionmaker(bind=engine, expire_on_commit=False)

    def provide(self) -> Iterator[Session]:
        with self.__sessions() as session:
            yield session
```

### 2.4 Database models

#### `backend/app/models/__init__.py`

This `__init__.py` marks the folder as a Python package and may collect imports used elsewhere.

```python
```

#### `backend/app/models/answer_option.py`

Defines an answer option and whether it is correct.

```python
from __future__ import annotations
from datetime import datetime, timezone
from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column
from app.db.base import Base

def now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)

class AnswerOption(Base):
    __tablename__ = 'answer_options'
    id: Mapped[int] = mapped_column(primary_key=True)
    question_id: Mapped[int] = mapped_column(ForeignKey('questions.id', ondelete='CASCADE'), index=True)
    text: Mapped[str] = mapped_column(String(500))
    is_correct: Mapped[bool] = mapped_column(Boolean)
    position: Mapped[int] = mapped_column(Integer)
```

#### `backend/app/models/course.py`

Defines courses and their teacher owner.

```python
from __future__ import annotations
from datetime import datetime, timezone
from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column
from app.db.base import Base

def now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)

class Course(Base):
    __tablename__ = 'courses'
    id: Mapped[int] = mapped_column(primary_key=True)
    teacher_id: Mapped[int] = mapped_column(ForeignKey('users.id'), index=True)
    title: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(String(2000), default='')
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)
```

#### `backend/app/models/enrollment.py`

Connects students with courses and prevents duplicate enrollment.

```python
from __future__ import annotations
from datetime import datetime, timezone
from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column
from app.db.base import Base

def now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)

class Enrollment(Base):
    __tablename__ = 'enrollments'
    __table_args__ = (UniqueConstraint('student_id', 'course_id'),)
    id: Mapped[int] = mapped_column(primary_key=True)
    student_id: Mapped[int] = mapped_column(ForeignKey('users.id'), index=True)
    course_id: Mapped[int] = mapped_column(ForeignKey('courses.id', ondelete='CASCADE'), index=True)
    enrolled_at: Mapped[datetime] = mapped_column(DateTime, default=now)
```

#### `backend/app/models/lesson.py`

Defines lesson content, video URL, optional attachment, and order.

```python
from __future__ import annotations
from datetime import datetime, timezone
from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column
from app.db.base import Base

def now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)

class Lesson(Base):
    __tablename__ = 'lessons'
    id: Mapped[int] = mapped_column(primary_key=True)
    course_id: Mapped[int] = mapped_column(ForeignKey('courses.id', ondelete='CASCADE'), index=True)
    title: Mapped[str] = mapped_column(String(200))
    content: Mapped[str] = mapped_column(Text, default='')
    video_url: Mapped[str] = mapped_column(String(2000), default='')
    attachment_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    attachment_path: Mapped[str | None] = mapped_column(String(255), nullable=True)
    position: Mapped[int] = mapped_column(Integer)
```

#### `backend/app/models/lesson_completion.py`

Records when a student completes a lesson.

```python
from __future__ import annotations
from datetime import datetime, timezone
from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column
from app.db.base import Base

def now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)

class LessonCompletion(Base):
    __tablename__ = 'lesson_completions'
    __table_args__ = (UniqueConstraint('student_id', 'lesson_id'),)
    id: Mapped[int] = mapped_column(primary_key=True)
    student_id: Mapped[int] = mapped_column(ForeignKey('users.id'), index=True)
    lesson_id: Mapped[int] = mapped_column(ForeignKey('lessons.id', ondelete='CASCADE'), index=True)
    completed_at: Mapped[datetime] = mapped_column(DateTime, default=now)
```

#### `backend/app/models/question.py`

Defines a quiz question and its order.

```python
from __future__ import annotations
from datetime import datetime, timezone
from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column
from app.db.base import Base

def now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)

class Question(Base):
    __tablename__ = 'questions'
    id: Mapped[int] = mapped_column(primary_key=True)
    quiz_id: Mapped[int] = mapped_column(ForeignKey('quizzes.id', ondelete='CASCADE'), index=True)
    text: Mapped[str] = mapped_column(String(1000))
    position: Mapped[int] = mapped_column(Integer)
```

#### `backend/app/models/quiz.py`

Defines a quiz within a course.

```python
from __future__ import annotations
from datetime import datetime, timezone
from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column
from app.db.base import Base

def now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)

class Quiz(Base):
    __tablename__ = 'quizzes'
    id: Mapped[int] = mapped_column(primary_key=True)
    course_id: Mapped[int] = mapped_column(ForeignKey('courses.id', ondelete='CASCADE'), index=True)
    title: Mapped[str] = mapped_column(String(200))
```

#### `backend/app/models/quiz_attempt.py`

Stores a quiz attempt score and total.

```python
from __future__ import annotations
from datetime import datetime, timezone
from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column
from app.db.base import Base

def now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)

class QuizAttempt(Base):
    __tablename__ = 'quiz_attempts'
    id: Mapped[int] = mapped_column(primary_key=True)
    quiz_id: Mapped[int] = mapped_column(ForeignKey('quizzes.id', ondelete='CASCADE'), index=True)
    student_id: Mapped[int] = mapped_column(ForeignKey('users.id'), index=True)
    score: Mapped[int] = mapped_column(Integer)
    total: Mapped[int] = mapped_column(Integer)
    submitted_at: Mapped[datetime] = mapped_column(DateTime, default=now)
```

#### `backend/app/models/user.py`

Defines teacher and student accounts.

```python
from __future__ import annotations
from datetime import datetime, timezone
from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column
from app.db.base import Base

def now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)

class User(Base):
    __tablename__ = 'users'
    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    display_name: Mapped[str] = mapped_column(String(100))
    role: Mapped[str] = mapped_column(String(20))
```

### 2.5 Role enum

#### `backend/app/enums/__init__.py`

This `__init__.py` marks the folder as a Python package and may collect imports used elsewhere.

```python
```

#### `backend/app/enums/role.py`

Defines the teacher and student roles.

```python
from enum import Enum

class Role(str, Enum):
    TEACHER = 'teacher'
    STUDENT = 'student'
```

### 2.6 Application exception

#### `backend/app/exceptions/__init__.py`

This `__init__.py` marks the folder as a Python package and may collect imports used elsewhere.

```python
```

#### `backend/app/exceptions/app_error.py`

Defines the application error type.

```python
class AppError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status = status
        self.code = code
        self.message = message
        super().__init__(message)
```

### 2.7 Request and response schemas

#### `backend/app/schemas/__init__.py`

This `__init__.py` marks the folder as a Python package and may collect imports used elsewhere.

```python
from app.schemas.signup import Signup
from app.schemas.login import Login
from app.schemas.user_out import UserOut
from app.schemas.token_out import TokenOut
from app.schemas.course_input import CourseInput
from app.schemas.course_out import CourseOut
from app.schemas.lesson_input import LessonInput
from app.schemas.lesson_out import LessonOut
from app.schemas.quiz_input import QuizInput
from app.schemas.option_input import OptionInput
from app.schemas.question_input import QuestionInput
from app.schemas.option_out import OptionOut
from app.schemas.question_out import QuestionOut
from app.schemas.quiz_out import QuizOut
from app.schemas.answer_input import AnswerInput
from app.schemas.attempt_input import AttemptInput
from app.schemas.attempt_out import AttemptOut
from app.schemas.enrollment_out import EnrollmentOut
from app.schemas.message_out import MessageOut
```

#### `backend/app/schemas/answer_input.py`

Defines a selected answer.

```python
from datetime import datetime
from pydantic import BaseModel, EmailStr, Field, field_validator, model_validator
from app.enums.role import Role

class AnswerInput(BaseModel):
    question_id: int
    selected_option_id: int
```

#### `backend/app/schemas/attempt_input.py`

Defines submitted quiz answers.

```python
from datetime import datetime
from pydantic import BaseModel, EmailStr, Field, field_validator, model_validator
from app.enums.role import Role
from app.schemas.answer_input import AnswerInput

class AttemptInput(BaseModel):
    answers: list[AnswerInput]
```

#### `backend/app/schemas/attempt_out.py`

Defines a quiz result, including score and percentage.

```python
from datetime import datetime
from pydantic import BaseModel, EmailStr, Field, field_validator, model_validator
from app.enums.role import Role

class AttemptOut(BaseModel):
    id: int
    quiz_id: int
    quiz_title: str
    course_title: str
    student_id: int
    student_name: str
    score: int
    total: int
    percentage: float | None
    submitted_at: datetime
```

#### `backend/app/schemas/course_input.py`

Validates course details.

```python
from datetime import datetime
from pydantic import BaseModel, EmailStr, Field, field_validator, model_validator
from app.enums.role import Role

class CourseInput(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(default='', max_length=2000)
```

#### `backend/app/schemas/course_out.py`

Defines course and progress details returned by the API.

```python
from datetime import datetime
from pydantic import BaseModel, EmailStr, Field, field_validator, model_validator
from app.enums.role import Role

class CourseOut(BaseModel):
    id: int
    title: str
    description: str
    teacher_id: int
    teacher_name: str
    enrolled: bool
    lessons_count: int
    completed_lessons: int
```

#### `backend/app/schemas/enrollment_out.py`

Defines enrolled-student details and lesson progress.

```python
from datetime import datetime
from pydantic import BaseModel, EmailStr, Field, field_validator, model_validator
from app.enums.role import Role

class EnrollmentOut(BaseModel):
    student_id: int
    display_name: str
    email: str
    completed_lessons: int
    total_lessons: int
```

#### `backend/app/schemas/lesson_input.py`

Validates lesson details and the optional video URL.

```python
from datetime import datetime
from pydantic import BaseModel, EmailStr, Field, field_validator, model_validator
from app.enums.role import Role

class LessonInput(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(default='', max_length=50000)
    video_url: str = Field(default='', max_length=2000)
    @field_validator('video_url')
    @classmethod
    def valid_url(cls, value: str):
        if value and not value.startswith(('https://', 'http://')):
            raise ValueError('Video URL must begin with http:// or https://')
        return value
```

#### `backend/app/schemas/lesson_out.py`

Defines returned lesson details.

```python
from datetime import datetime
from pydantic import BaseModel, EmailStr, Field, field_validator, model_validator
from app.enums.role import Role

class LessonOut(BaseModel):
    id: int
    course_id: int
    title: str
    content: str
    video_url: str
    attachment_name: str | None
    position: int
    completed: bool
```

#### `backend/app/schemas/login.py`

Defines the login request.

```python
from datetime import datetime
from pydantic import BaseModel, EmailStr, Field, field_validator, model_validator
from app.enums.role import Role

class Login(BaseModel):
    email: EmailStr
    password: str
```

#### `backend/app/schemas/message_out.py`

Defines a simple message response.

```python
from datetime import datetime
from pydantic import BaseModel, EmailStr, Field, field_validator, model_validator
from app.enums.role import Role

class MessageOut(BaseModel):
    message: str
```

#### `backend/app/schemas/option_input.py`

Validates an answer choice.

```python
from datetime import datetime
from pydantic import BaseModel, EmailStr, Field, field_validator, model_validator
from app.enums.role import Role

class OptionInput(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    is_correct: bool
```

#### `backend/app/schemas/option_out.py`

Defines a returned answer choice.

```python
from datetime import datetime
from pydantic import BaseModel, EmailStr, Field, field_validator, model_validator
from app.enums.role import Role

class OptionOut(BaseModel):
    id: int
    text: str
    is_correct: bool | None = None
```

#### `backend/app/schemas/question_input.py`

Validates question choices and requires exactly one correct choice.

```python
from datetime import datetime
from pydantic import BaseModel, EmailStr, Field, field_validator, model_validator
from app.enums.role import Role
from app.schemas.option_input import OptionInput

class QuestionInput(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    options: list[OptionInput] = Field(min_length=2, max_length=4)
    @model_validator(mode='after')
    def one_correct(self):
        if sum(option.is_correct for option in self.options) != 1:
            raise ValueError('Exactly one answer must be correct')
        return self
```

#### `backend/app/schemas/question_out.py`

Defines a returned question.

```python
from datetime import datetime
from pydantic import BaseModel, EmailStr, Field, field_validator, model_validator
from app.enums.role import Role
from app.schemas.option_out import OptionOut

class QuestionOut(BaseModel):
    id: int
    text: str
    position: int
    options: list[OptionOut]
```

#### `backend/app/schemas/quiz_input.py`

Validates a quiz title.

```python
from datetime import datetime
from pydantic import BaseModel, EmailStr, Field, field_validator, model_validator
from app.enums.role import Role

class QuizInput(BaseModel):
    title: str = Field(min_length=1, max_length=200)
```

#### `backend/app/schemas/quiz_out.py`

Defines a quiz and its questions.

```python
from datetime import datetime
from pydantic import BaseModel, EmailStr, Field, field_validator, model_validator
from app.enums.role import Role
from app.schemas.question_out import QuestionOut

class QuizOut(BaseModel):
    id: int
    course_id: int
    title: str
    questions: list[QuestionOut]
```

#### `backend/app/schemas/signup.py`

Validates signup details and role.

```python
from datetime import datetime
from pydantic import BaseModel, EmailStr, Field, field_validator, model_validator
from app.enums.role import Role

class Signup(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=72)
    display_name: str = Field(min_length=1, max_length=100)
    role: Role
    @model_validator(mode='after')
    def password_bytes(self):
        if len(self.password.encode('utf-8')) > 72:
            raise ValueError('Password must be at most 72 UTF-8 bytes')
        return self
```

#### `backend/app/schemas/token_out.py`

Defines the token response.

```python
from datetime import datetime
from pydantic import BaseModel, EmailStr, Field, field_validator, model_validator
from app.enums.role import Role

class TokenOut(BaseModel):
    access_token: str
    token_type: str = 'bearer'
```

#### `backend/app/schemas/user_out.py`

Defines user details returned by the API.

```python
from datetime import datetime
from pydantic import BaseModel, EmailStr, Field, field_validator, model_validator
from app.enums.role import Role

class UserOut(BaseModel):
    id: int
    email: str
    display_name: str
    role: Role
```

### 2.8 Authentication and dependencies

#### `backend/app/dependencies/__init__.py`

This `__init__.py` marks the folder as a Python package and may collect imports used elsewhere.

```python
```

#### `backend/app/dependencies/auth.py`

Validates a JWT bearer token and gets the user ID.

```python
import jwt
from fastapi import Header
from app.core.settings import settings
from app.exceptions.app_error import AppError

def current_user(authorization: str | None = Header(default=None)) -> int:
    try:
        scheme, token = (authorization or '').split(' ', 1)
        if scheme.lower() != 'bearer': raise ValueError()
        return int(jwt.decode(token, settings.secret_key, algorithms=['HS256'])['sub'])
    except (ValueError, KeyError, jwt.PyJWTError):
        raise AppError(401, 'unauthorized', 'A valid login is required.')
```

#### `backend/app/dependencies/services.py`

Constructs the service and repository.

```python
from fastapi import Depends
from sqlalchemy.orm import Session
from app.db import get_db
from app.repositories.learning_repository import LearningRepository
from app.services.learning_service import LearningService

def service_factory(db: Session = Depends(get_db)) -> LearningService:
    return LearningService(LearningRepository(db))
```

### 2.9 Database repository

#### `backend/app/repositories/__init__.py`

This `__init__.py` marks the folder as a Python package and may collect imports used elsewhere.

```python
```

#### `backend/app/repositories/learning_repository.py`

Contains the database queries and save operations.

```python
from sqlalchemy import select, func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from app.db import User, Course, Lesson, Enrollment, LessonCompletion, Quiz, Question, AnswerOption, QuizAttempt
from app.exceptions.app_error import AppError

class LearningRepository:
    """Multiple public methods expose distinct database operations required by the service."""
    def __init__(self, session: Session): self.__session = session
    def add(self, obj): self.__session.add(obj)
    def delete(self, obj): self.__session.delete(obj)
    def flush(self): self.__session.flush()
    def save(self):
        try: self.__session.commit()
        except IntegrityError:
            self.__session.rollback()
            raise AppError(409, 'conflict', 'This record already exists or cannot be changed.')
    def user_by_email(self, email): return self.__session.scalar(select(User).where(User.email == email.lower()))
    def user_by_id(self, user_id): return self.__session.scalar(select(User).where(User.id == user_id))
    def courses(self, teacher_id=None):
        stmt = select(Course).order_by(Course.id.desc())
        return list(self.__session.scalars(stmt.where(Course.teacher_id == teacher_id) if teacher_id else stmt))
    def course(self, course_id): return self.__session.scalar(select(Course).where(Course.id == course_id))
    def owned_course(self, course_id, teacher_id): return self.__session.scalar(select(Course).where(Course.id == course_id, Course.teacher_id == teacher_id))
    def enrollment(self, course_id, student_id): return self.__session.scalar(select(Enrollment).where(Enrollment.course_id == course_id, Enrollment.student_id == student_id))
    def enrollments(self, course_id): return list(self.__session.scalars(select(Enrollment).where(Enrollment.course_id == course_id)))
    def lessons(self, course_id): return list(self.__session.scalars(select(Lesson).where(Lesson.course_id == course_id).order_by(Lesson.position, Lesson.id)))
    def lesson(self, lesson_id): return self.__session.scalar(select(Lesson).where(Lesson.id == lesson_id))
    def completion(self, student_id, lesson_id): return self.__session.scalar(select(LessonCompletion).where(LessonCompletion.student_id == student_id, LessonCompletion.lesson_id == lesson_id))
    def completion_count(self, course_id, student_id): return self.__session.scalar(select(func.count(LessonCompletion.id)).join(Lesson, Lesson.id == LessonCompletion.lesson_id).where(Lesson.course_id == course_id, LessonCompletion.student_id == student_id)) or 0
    def quizzes(self, course_id): return list(self.__session.scalars(select(Quiz).where(Quiz.course_id == course_id).order_by(Quiz.id)))
    def quiz(self, quiz_id): return self.__session.scalar(select(Quiz).where(Quiz.id == quiz_id))
    def questions(self, quiz_id): return list(self.__session.scalars(select(Question).where(Question.quiz_id == quiz_id).order_by(Question.position, Question.id)))
    def options(self, question_id): return list(self.__session.scalars(select(AnswerOption).where(AnswerOption.question_id == question_id).order_by(AnswerOption.position, AnswerOption.id)))
    def attempts(self, quiz_id, student_id=None):
        stmt = select(QuizAttempt).where(QuizAttempt.quiz_id == quiz_id).order_by(QuizAttempt.id.desc())
        return list(self.__session.scalars(stmt.where(QuizAttempt.student_id == student_id) if student_id is not None else stmt))
    def student_attempts(self, student_id):
        return list(self.__session.scalars(select(QuizAttempt).where(QuizAttempt.student_id == student_id).order_by(QuizAttempt.id.desc())))
```

### 2.10 Application service

#### `backend/app/services/__init__.py`

This `__init__.py` marks the folder as a Python package and may collect imports used elsewhere.

```python
```

#### `backend/app/services/learning_service.py`

Contains the application rules for accounts, role checks, courses, lessons, attachments, quizzes, and results.

```python
from datetime import datetime, timedelta, timezone
from pathlib import Path
import secrets
import jwt
from passlib.context import CryptContext
from app.core.settings import settings
from app.db import User, Course, Lesson, Enrollment, LessonCompletion, Quiz, Question, AnswerOption, QuizAttempt
from app.enums.role import Role
from app.exceptions.app_error import AppError
from app.repositories.learning_repository import LearningRepository

class LearningService:
    def __init__(self, repository: LearningRepository):
        self.__repo = repository
        self.__passwords = CryptContext(schemes=['bcrypt'], deprecated='auto')

    def execute(self, operation: str, **kwargs):
        return getattr(self, '_LearningService__' + operation)(**kwargs)

    def __signup(self, data):
        user = User(email=data.email.lower(), display_name=data.display_name.strip(), role=data.role.value, password_hash=self.__passwords.hash(data.password))
        if not user.display_name: raise AppError(422, 'invalid_name', 'Display name is required.')
        self.__repo.add(user); self.__repo.save()
        return {'access_token': self.__token(user)}

    def __login(self, data):
        user = self.__repo.user_by_email(data.email)
        if not user or not self.__passwords.verify(data.password, user.password_hash):
            raise AppError(401, 'invalid_credentials', 'Invalid email or password.')
        return {'access_token': self.__token(user)}

    def __me(self, user_id):
        user = self.__user(user_id)
        return {'id': user.id, 'email': user.email, 'display_name': user.display_name, 'role': user.role}

    def __courses(self, user_id):
        user = self.__user(user_id)
        courses = self.__repo.courses(user.id if user.role == Role.TEACHER else None)
        return [self.__course_data(c, user) for c in courses]

    def __create_course(self, user_id, data):
        user = self.__role(user_id, Role.TEACHER)
        course = Course(teacher_id=user.id, **data.model_dump()); self.__repo.add(course); self.__repo.save()
        return self.__course_data(course, user)

    def __course(self, user_id, course_id):
        user = self.__user(user_id); course = self.__accessible(course_id, user)
        return self.__course_data(course, user)

    def __update_course(self, user_id, course_id, data):
        user = self.__role(user_id, Role.TEACHER); course = self.__owned(course_id, user.id)
        course.title, course.description = data.title, data.description; self.__repo.save()
        return self.__course_data(course, user)

    def __enroll(self, user_id, course_id):
        user = self.__role(user_id, Role.STUDENT); course = self.__repo.course(course_id)
        if not course: raise AppError(404, 'not_found', 'Course not found.')
        if not self.__repo.enrollment(course.id, user.id):
            self.__repo.add(Enrollment(course_id=course.id, student_id=user.id)); self.__repo.save()
        return self.__course_data(course, user)

    def __students(self, user_id, course_id):
        user = self.__role(user_id, Role.TEACHER); course = self.__owned(course_id, user.id)
        total = len(self.__repo.lessons(course.id)); result=[]
        for enrollment in self.__repo.enrollments(course.id):
            student = self.__repo.user_by_id(enrollment.student_id)
            result.append({'student_id': student.id, 'display_name': student.display_name, 'email': student.email, 'completed_lessons': self.__repo.completion_count(course.id, student.id), 'total_lessons': total})
        return result

    def __lessons(self, user_id, course_id):
        user = self.__user(user_id); course = self.__accessible(course_id, user)
        return [self.__lesson_data(x, user) for x in self.__repo.lessons(course.id)]

    def __create_lesson(self, user_id, course_id, data):
        user = self.__role(user_id, Role.TEACHER); course = self.__owned(course_id, user.id)
        lessons=self.__repo.lessons(course.id); position=max((x.position for x in lessons), default=-1)+1
        lesson=Lesson(course_id=course.id, position=position, **data.model_dump()); self.__repo.add(lesson); self.__repo.save()
        return self.__lesson_data(lesson,user)

    def __update_lesson(self, user_id, lesson_id, data):
        user=self.__role(user_id,Role.TEACHER); lesson=self.__lesson(lesson_id); self.__owned(lesson.course_id,user.id)
        lesson.title, lesson.content, lesson.video_url = data.title, data.content, data.video_url; self.__repo.save()
        return self.__lesson_data(lesson,user)

    def __complete_lesson(self, user_id, lesson_id):
        user=self.__role(user_id,Role.STUDENT); lesson=self.__lesson(lesson_id); self.__accessible(lesson.course_id,user)
        if not self.__repo.completion(user.id,lesson.id):
            self.__repo.add(LessonCompletion(student_id=user.id,lesson_id=lesson.id)); self.__repo.save()
        return self.__lesson_data(lesson,user)

    def __upload_attachment(self, user_id, lesson_id, filename, content):
        user=self.__role(user_id,Role.TEACHER); lesson=self.__lesson(lesson_id); self.__owned(lesson.course_id,user.id)
        if not filename or not content: raise AppError(422,'invalid_file','Choose a non-empty file.')
        if len(content)>10*1024*1024: raise AppError(413,'file_too_large','Files must be 10 MB or smaller.')
        clean=Path(filename.replace('\\','/')).name[:255]; directory=Path('uploads'); directory.mkdir(exist_ok=True)
        key=secrets.token_hex(24); (directory/key).write_bytes(content)
        lesson.attachment_name, lesson.attachment_path = clean,key; self.__repo.save()
        return self.__lesson_data(lesson,user)

    def __attachment(self, user_id, lesson_id):
        user=self.__user(user_id); lesson=self.__lesson(lesson_id); self.__accessible(lesson.course_id,user)
        if not lesson.attachment_path: raise AppError(404,'not_found','Attachment not found.')
        path=Path('uploads') / lesson.attachment_path
        if not path.is_file(): raise AppError(404,'not_found','Attachment not found.')
        return (path, lesson.attachment_name)

    def __quizzes(self, user_id, course_id):
        user=self.__user(user_id); course=self.__accessible(course_id,user)
        return [self.__quiz_data(q,user) for q in self.__repo.quizzes(course.id)]

    def __create_quiz(self, user_id, course_id, data):
        user=self.__role(user_id,Role.TEACHER); course=self.__owned(course_id,user.id)
        quiz=Quiz(course_id=course.id,title=data.title); self.__repo.add(quiz); self.__repo.save()
        return self.__quiz_data(quiz,user)

    def __quiz(self, user_id, quiz_id):
        user=self.__user(user_id); quiz=self.__get_quiz(quiz_id); self.__accessible(quiz.course_id,user)
        return self.__quiz_data(quiz,user)

    def __add_question(self, user_id, quiz_id, data):
        user=self.__role(user_id,Role.TEACHER); quiz=self.__get_quiz(quiz_id); self.__owned(quiz.course_id,user.id)
        existing=self.__repo.questions(quiz.id); q=Question(quiz_id=quiz.id,text=data.text,position=len(existing)); self.__repo.add(q); self.__repo.flush()
        for position, option in enumerate(data.options): self.__repo.add(AnswerOption(question_id=q.id,position=position,**option.model_dump()))
        self.__repo.save(); return self.__quiz_data(quiz,user)

    def __attempt(self, user_id, quiz_id, data):
        user=self.__role(user_id,Role.STUDENT); quiz=self.__get_quiz(quiz_id); self.__accessible(quiz.course_id,user)
        questions=self.__repo.questions(quiz.id)
        if not questions: raise AppError(409,'empty_quiz','This quiz has no questions yet.')
        answers={a.question_id:a.selected_option_id for a in data.answers}
        if len(data.answers)!=len(questions) or set(answers)!={q.id for q in questions}: raise AppError(422,'invalid_answers','Answer every question exactly once.')
        score=0
        for q in questions:
            selected=next((o for o in self.__repo.options(q.id) if o.id==answers[q.id]),None)
            if not selected: raise AppError(422,'invalid_option','An answer does not belong to its question.')
            score+=int(selected.is_correct)
        attempt=QuizAttempt(quiz_id=quiz.id,student_id=user.id,score=score,total=len(questions)); self.__repo.add(attempt); self.__repo.save()
        return self.__attempt_data(attempt)

    def __attempts(self, user_id, quiz_id):
        user=self.__user(user_id); quiz=self.__get_quiz(quiz_id); self.__accessible(quiz.course_id,user)
        return [self.__attempt_data(a) for a in self.__repo.attempts(quiz.id, user.id if user.role==Role.STUDENT else None)]

    def __my_attempts(self, user_id):
        user=self.__role(user_id,Role.STUDENT)
        return [self.__attempt_data(a) for a in self.__repo.student_attempts(user.id)]

    def __token(self,user): return jwt.encode({'sub':str(user.id),'exp':datetime.now(timezone.utc)+timedelta(hours=24)},settings.secret_key,algorithm='HS256')
    def __user(self,user_id):
        user=self.__repo.user_by_id(user_id)
        if not user: raise AppError(401,'unauthorized','Please log in again.')
        return user
    def __role(self,user_id,role):
        user=self.__user(user_id)
        if user.role!=role: raise AppError(403,'forbidden','Your role cannot perform this action.')
        return user
    def __owned(self,course_id,user_id):
        course=self.__repo.owned_course(course_id,user_id)
        if not course: raise AppError(404,'not_found','Course not found.')
        return course
    def __accessible(self,course_id,user):
        if user.role==Role.TEACHER: return self.__owned(course_id,user.id)
        course=self.__repo.course(course_id)
        if not course or not self.__repo.enrollment(course_id,user.id): raise AppError(404,'not_found','Course not found.')
        return course
    def __lesson(self,lesson_id):
        lesson=self.__repo.lesson(lesson_id)
        if not lesson: raise AppError(404,'not_found','Lesson not found.')
        return lesson
    def __get_quiz(self,quiz_id):
        quiz=self.__repo.quiz(quiz_id)
        if not quiz: raise AppError(404,'not_found','Quiz not found.')
        return quiz
    def __course_data(self,course,user):
        teacher=self.__repo.user_by_id(course.teacher_id)
        return {'id':course.id,'title':course.title,'description':course.description,'teacher_id':course.teacher_id,'teacher_name':teacher.display_name,'enrolled':bool(self.__repo.enrollment(course.id,user.id)) if user.role==Role.STUDENT else False,'lessons_count':len(self.__repo.lessons(course.id)),'completed_lessons':self.__repo.completion_count(course.id,user.id) if user.role==Role.STUDENT else 0}
    def __lesson_data(self,lesson,user):
        return {'id':lesson.id,'course_id':lesson.course_id,'title':lesson.title,'content':lesson.content,'video_url':lesson.video_url,'attachment_name':lesson.attachment_name,'position':lesson.position,'completed':bool(self.__repo.completion(user.id,lesson.id)) if user.role==Role.STUDENT else False}
    def __quiz_data(self,quiz,user):
        questions=[]
        for q in self.__repo.questions(quiz.id):
            options=[{'id':o.id,'text':o.text,**({'is_correct':o.is_correct} if user.role==Role.TEACHER else {})} for o in self.__repo.options(q.id)]
            questions.append({'id':q.id,'text':q.text,'position':q.position,'options':options})
        return {'id':quiz.id,'course_id':quiz.course_id,'title':quiz.title,'questions':questions}
    def __attempt_data(self,attempt):
        student=self.__repo.user_by_id(attempt.student_id)
        quiz=self.__get_quiz(attempt.quiz_id); course=self.__repo.course(quiz.course_id)
        return {'id':attempt.id,'quiz_id':attempt.quiz_id,'quiz_title':quiz.title,'course_title':course.title,'student_id':attempt.student_id,'student_name':student.display_name,'score':attempt.score,'total':attempt.total,'percentage':round(100*attempt.score/attempt.total,1) if attempt.total else None,'submitted_at':attempt.submitted_at}
```

### 2.11 API routers

#### `backend/app/routers/__init__.py`

This `__init__.py` marks the folder as a Python package and may collect imports used elsewhere.

```python
```

#### `backend/app/routers/auth.py`

Routes for signup, login, and current-user details.

```python
from fastapi import APIRouter, Depends
from app.dependencies.auth import current_user
from app.dependencies.services import service_factory
from app.services.learning_service import LearningService
from app.schemas import Signup, Login, TokenOut, UserOut
router = APIRouter(prefix='/auth', tags=['auth'])

@router.post('/signup', response_model=TokenOut, status_code=201)
def signup(data: Signup, service: LearningService = Depends(service_factory)):
    return service.execute('signup',data=data)

@router.post('/login', response_model=TokenOut)
def login(data: Login, service: LearningService = Depends(service_factory)):
    return service.execute('login',data=data)

@router.get('/me', response_model=UserOut)
def me(user_id: int = Depends(current_user), service: LearningService = Depends(service_factory)):
    return service.execute('me',user_id=user_id)
```

#### `backend/app/routers/course.py`

Routes for courses, enrollment, and enrolled students.

```python
from fastapi import APIRouter, Depends
from app.dependencies.auth import current_user
from app.dependencies.services import service_factory
from app.services.learning_service import LearningService
from app.schemas import CourseInput, CourseOut, EnrollmentOut
router = APIRouter(tags=['courses'])

@router.get('/courses',response_model=list[CourseOut])
def courses(user_id: int=Depends(current_user), service: LearningService=Depends(service_factory)):
    return service.execute('courses',user_id=user_id)

@router.post('/courses',response_model=CourseOut,status_code=201)
def create_course(data: CourseInput,user_id: int=Depends(current_user),service: LearningService=Depends(service_factory)):
    return service.execute('create_course',user_id=user_id,data=data)

@router.get('/courses/{course_id}',response_model=CourseOut)
def course(course_id: int,user_id: int=Depends(current_user),service: LearningService=Depends(service_factory)):
    return service.execute('course',user_id=user_id,course_id=course_id)

@router.put('/courses/{course_id}',response_model=CourseOut)
def update_course(course_id: int,data: CourseInput,user_id: int=Depends(current_user),service: LearningService=Depends(service_factory)):
    return service.execute('update_course',user_id=user_id,course_id=course_id,data=data)

@router.post('/courses/{course_id}/enroll',response_model=CourseOut)
def enroll(course_id: int,user_id: int=Depends(current_user),service: LearningService=Depends(service_factory)):
    return service.execute('enroll',user_id=user_id,course_id=course_id)

@router.get('/courses/{course_id}/students',response_model=list[EnrollmentOut])
def students(course_id: int,user_id: int=Depends(current_user),service: LearningService=Depends(service_factory)):
    return service.execute('students',user_id=user_id,course_id=course_id)
```

#### `backend/app/routers/lesson.py`

Routes for lessons, completions, and file attachments.

```python
from fastapi import APIRouter, Depends, File, UploadFile
from fastapi.responses import FileResponse
from app.dependencies.auth import current_user
from app.dependencies.services import service_factory
from app.services.learning_service import LearningService
from app.schemas import LessonInput, LessonOut
router = APIRouter(tags=['lessons'])

@router.get('/courses/{course_id}/lessons',response_model=list[LessonOut])
def lessons(course_id: int,user_id: int=Depends(current_user),service: LearningService=Depends(service_factory)):
    return service.execute('lessons',user_id=user_id,course_id=course_id)

@router.post('/courses/{course_id}/lessons',response_model=LessonOut,status_code=201)
def create_lesson(course_id: int,data: LessonInput,user_id: int=Depends(current_user),service: LearningService=Depends(service_factory)):
    return service.execute('create_lesson',user_id=user_id,course_id=course_id,data=data)

@router.put('/lessons/{lesson_id}',response_model=LessonOut)
def update_lesson(lesson_id: int,data: LessonInput,user_id: int=Depends(current_user),service: LearningService=Depends(service_factory)):
    return service.execute('update_lesson',user_id=user_id,lesson_id=lesson_id,data=data)

@router.post('/lessons/{lesson_id}/complete',response_model=LessonOut)
def complete(lesson_id: int,user_id: int=Depends(current_user),service: LearningService=Depends(service_factory)):
    return service.execute('complete_lesson',user_id=user_id,lesson_id=lesson_id)

@router.post('/lessons/{lesson_id}/attachment',response_model=LessonOut)
async def upload(lesson_id: int,file: UploadFile=File(...),user_id: int=Depends(current_user),service: LearningService=Depends(service_factory)):
    content=await file.read(10*1024*1024+1)
    return service.execute('upload_attachment',user_id=user_id,lesson_id=lesson_id,filename=file.filename,content=content)

@router.get('/lessons/{lesson_id}/attachment')
def attachment(lesson_id: int,user_id: int=Depends(current_user),service: LearningService=Depends(service_factory)):
    path,name=service.execute('attachment',user_id=user_id,lesson_id=lesson_id)
    return FileResponse(path,filename=name,media_type='application/octet-stream')
```

#### `backend/app/routers/quiz.py`

Routes for quizzes, questions, and attempts.

```python
from fastapi import APIRouter, Depends
from app.dependencies.auth import current_user
from app.dependencies.services import service_factory
from app.services.learning_service import LearningService
from app.schemas import QuizInput, QuizOut, QuestionInput, AttemptInput, AttemptOut
router = APIRouter(tags=['quizzes'])

@router.get('/me/attempts',response_model=list[AttemptOut])
def my_attempts(user_id: int=Depends(current_user),service: LearningService=Depends(service_factory)):
    return service.execute('my_attempts',user_id=user_id)

@router.get('/courses/{course_id}/quizzes',response_model=list[QuizOut],response_model_exclude_none=True)
def quizzes(course_id: int,user_id: int=Depends(current_user),service: LearningService=Depends(service_factory)):
    return service.execute('quizzes',user_id=user_id,course_id=course_id)

@router.post('/courses/{course_id}/quizzes',response_model=QuizOut,status_code=201)
def create_quiz(course_id: int,data: QuizInput,user_id: int=Depends(current_user),service: LearningService=Depends(service_factory)):
    return service.execute('create_quiz',user_id=user_id,course_id=course_id,data=data)

@router.get('/quizzes/{quiz_id}',response_model=QuizOut,response_model_exclude_none=True)
def quiz(quiz_id: int,user_id: int=Depends(current_user),service: LearningService=Depends(service_factory)):
    return service.execute('quiz',user_id=user_id,quiz_id=quiz_id)

@router.post('/quizzes/{quiz_id}/questions',response_model=QuizOut,status_code=201)
def add_question(quiz_id: int,data: QuestionInput,user_id: int=Depends(current_user),service: LearningService=Depends(service_factory)):
    return service.execute('add_question',user_id=user_id,quiz_id=quiz_id,data=data)

@router.post('/quizzes/{quiz_id}/attempts',response_model=AttemptOut,status_code=201)
def attempt(quiz_id: int,data: AttemptInput,user_id: int=Depends(current_user),service: LearningService=Depends(service_factory)):
    return service.execute('attempt',user_id=user_id,quiz_id=quiz_id,data=data)

@router.get('/quizzes/{quiz_id}/attempts',response_model=list[AttemptOut])
def attempts(quiz_id: int,user_id: int=Depends(current_user),service: LearningService=Depends(service_factory)):
    return service.execute('attempts',user_id=user_id,quiz_id=quiz_id)
```

### 2.12 Database migration

#### `backend/alembic/env.py`

Connects Alembic to the application database metadata.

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

Creates the initial database tables, constraints, and indexes.

```python
"""Initial learning management schema."""
from alembic import op
import sqlalchemy as sa

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
# ### commands auto generated by Alembic - please adjust! ###
    op.create_table('users',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('email', sa.String(length=320), nullable=False),
    sa.Column('password_hash', sa.String(length=255), nullable=False),
    sa.Column('display_name', sa.String(length=100), nullable=False),
    sa.Column('role', sa.String(length=20), nullable=False),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_users_email'), 'users', ['email'], unique=True)
    op.create_table('courses',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('teacher_id', sa.Integer(), nullable=False),
    sa.Column('title', sa.String(length=200), nullable=False),
    sa.Column('description', sa.String(length=2000), nullable=False),
    sa.Column('created_at', sa.DateTime(), nullable=False),
    sa.ForeignKeyConstraint(['teacher_id'], ['users.id'], ),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_courses_teacher_id'), 'courses', ['teacher_id'], unique=False)
    op.create_table('enrollments',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('student_id', sa.Integer(), nullable=False),
    sa.Column('course_id', sa.Integer(), nullable=False),
    sa.Column('enrolled_at', sa.DateTime(), nullable=False),
    sa.ForeignKeyConstraint(['course_id'], ['courses.id'], ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['student_id'], ['users.id'], ),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('student_id', 'course_id')
    )
    op.create_index(op.f('ix_enrollments_course_id'), 'enrollments', ['course_id'], unique=False)
    op.create_index(op.f('ix_enrollments_student_id'), 'enrollments', ['student_id'], unique=False)
    op.create_table('lessons',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('course_id', sa.Integer(), nullable=False),
    sa.Column('title', sa.String(length=200), nullable=False),
    sa.Column('content', sa.Text(), nullable=False),
    sa.Column('video_url', sa.String(length=2000), nullable=False),
    sa.Column('attachment_name', sa.String(length=255), nullable=True),
    sa.Column('attachment_path', sa.String(length=255), nullable=True),
    sa.Column('position', sa.Integer(), nullable=False),
    sa.ForeignKeyConstraint(['course_id'], ['courses.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_lessons_course_id'), 'lessons', ['course_id'], unique=False)
    op.create_table('quizzes',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('course_id', sa.Integer(), nullable=False),
    sa.Column('title', sa.String(length=200), nullable=False),
    sa.ForeignKeyConstraint(['course_id'], ['courses.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_quizzes_course_id'), 'quizzes', ['course_id'], unique=False)
    op.create_table('lesson_completions',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('student_id', sa.Integer(), nullable=False),
    sa.Column('lesson_id', sa.Integer(), nullable=False),
    sa.Column('completed_at', sa.DateTime(), nullable=False),
    sa.ForeignKeyConstraint(['lesson_id'], ['lessons.id'], ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['student_id'], ['users.id'], ),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('student_id', 'lesson_id')
    )
    op.create_index(op.f('ix_lesson_completions_lesson_id'), 'lesson_completions', ['lesson_id'], unique=False)
    op.create_index(op.f('ix_lesson_completions_student_id'), 'lesson_completions', ['student_id'], unique=False)
    op.create_table('questions',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('quiz_id', sa.Integer(), nullable=False),
    sa.Column('text', sa.String(length=1000), nullable=False),
    sa.Column('position', sa.Integer(), nullable=False),
    sa.ForeignKeyConstraint(['quiz_id'], ['quizzes.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_questions_quiz_id'), 'questions', ['quiz_id'], unique=False)
    op.create_table('quiz_attempts',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('quiz_id', sa.Integer(), nullable=False),
    sa.Column('student_id', sa.Integer(), nullable=False),
    sa.Column('score', sa.Integer(), nullable=False),
    sa.Column('total', sa.Integer(), nullable=False),
    sa.Column('submitted_at', sa.DateTime(), nullable=False),
    sa.ForeignKeyConstraint(['quiz_id'], ['quizzes.id'], ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['student_id'], ['users.id'], ),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_quiz_attempts_quiz_id'), 'quiz_attempts', ['quiz_id'], unique=False)
    op.create_index(op.f('ix_quiz_attempts_student_id'), 'quiz_attempts', ['student_id'], unique=False)
    op.create_table('answer_options',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('question_id', sa.Integer(), nullable=False),
    sa.Column('text', sa.String(length=500), nullable=False),
    sa.Column('is_correct', sa.Boolean(), nullable=False),
    sa.Column('position', sa.Integer(), nullable=False),
    sa.ForeignKeyConstraint(['question_id'], ['questions.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_answer_options_question_id'), 'answer_options', ['question_id'], unique=False)
    # ### end Alembic commands ###


def downgrade():
# ### commands auto generated by Alembic - please adjust! ###
    op.drop_index(op.f('ix_answer_options_question_id'), table_name='answer_options')
    op.drop_table('answer_options')
    op.drop_index(op.f('ix_quiz_attempts_student_id'), table_name='quiz_attempts')
    op.drop_index(op.f('ix_quiz_attempts_quiz_id'), table_name='quiz_attempts')
    op.drop_table('quiz_attempts')
    op.drop_index(op.f('ix_questions_quiz_id'), table_name='questions')
    op.drop_table('questions')
    op.drop_index(op.f('ix_lesson_completions_student_id'), table_name='lesson_completions')
    op.drop_index(op.f('ix_lesson_completions_lesson_id'), table_name='lesson_completions')
    op.drop_table('lesson_completions')
    op.drop_index(op.f('ix_quizzes_course_id'), table_name='quizzes')
    op.drop_table('quizzes')
    op.drop_index(op.f('ix_lessons_course_id'), table_name='lessons')
    op.drop_table('lessons')
    op.drop_index(op.f('ix_enrollments_student_id'), table_name='enrollments')
    op.drop_index(op.f('ix_enrollments_course_id'), table_name='enrollments')
    op.drop_table('enrollments')
    op.drop_index(op.f('ix_courses_teacher_id'), table_name='courses')
    op.drop_table('courses')
    op.drop_index(op.f('ix_users_email'), table_name='users')
    op.drop_table('users')
    # ### end Alembic commands ###
```

### 2.13 Follow a request through the backend

When a student marks a lesson complete, the lesson router receives the request. The authentication dependency validates the token. `LearningService` checks that the user is a student enrolled in the course. The repository checks for an existing completion and saves one if needed. A response schema describes the returned lesson.

When a student submits a quiz, the service checks the enrollment and validates that every question has a valid selected option. It awards one point per correct answer and saves an attempt. Student quiz responses do not include which choices are correct. A teacher can view the correct choices and the attempts for their own quiz.

## 3. How to run the app

Start in the project root with Python 3.11 or newer. In PowerShell, run these commands for the first setup:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
cd backend
Copy-Item .env.example .env
```

Edit `backend/.env` and replace `SECRET_KEY` with a long random value. If the virtual environment and `.env` already exist, activate the environment and enter `backend` instead of overwriting your configuration. Then run:

```powershell
alembic upgrade head
uvicorn app.main:app --reload
```

Alembic creates or updates the default `backend/learning.db` database. Keep Uvicorn running and open `frontend/index.html` directly in a browser. Create a teacher account to add courses, or a student account to enroll. The API documentation is at `http://127.0.0.1:8000/docs` on the backend computer. For another device, follow the local IP instructions in the project README.

## 4. Frontend code

The frontend is separate from FastAPI. HTML provides the page shell, CSS handles appearance, and JavaScript renders screens and calls the API. The backend address is configured at the top of `frontend/js/app.js`.

#### `frontend/index.html`

Provides the page shell and loads the stylesheet and JavaScript.

```html
<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="theme-color" content="#172d2a"><title>Learnspace — room to grow</title><link rel="stylesheet" href="css/style.css"></head>
<body><div id="app"></div><div id="toast" role="status" aria-live="polite"></div><script src="js/app.js" defer></script></body></html>
```

#### `frontend/css/style.css`

Styles the landing page, forms, dashboards, and responsive layouts.

```css
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root{font-family:'DM Sans',sans-serif;color:#20312e;background:#f5f8f6;font-size:16px;--ink:#20312e;--muted:#71827c;--green:#285f4e;--deep:#173b32;--line:#e1eae4;--lime:#d5edb8;--paper:#fff;-webkit-font-smoothing:antialiased}*{box-sizing:border-box}body{margin:0;min-width:320px}button,input,textarea,select{font:inherit}button{cursor:pointer;border:0}button:disabled{opacity:.55;cursor:not-allowed}button:focus-visible,a:focus-visible,input:focus-visible,textarea:focus-visible,select:focus-visible{outline:3px solid #a8d9b6;outline-offset:3px}a{color:#286e55}h1,h2,h3,p{margin-top:0}h1,h2,h3{font-family:Manrope,sans-serif;letter-spacing:-.045em}h1{font-size:clamp(2.1rem,4vw,3.3rem);line-height:1.14;margin-bottom:12px}h2{font-size:1.45rem}h3{font-size:1.08rem}p{line-height:1.7}.muted{color:var(--muted)}.eyebrow{font-size:.72rem;font-weight:800;letter-spacing:.14em;color:#578373;text-transform:uppercase}.btn{display:inline-flex;align-items:center;justify-content:center;gap:8px;min-height:46px;padding:11px 18px;border-radius:10px;background:#2c6954;color:white;font-weight:700;text-decoration:none;transition:background .18s,transform .18s}.btn:hover{background:#1e5442;transform:translateY(-1px)}.btn.light{color:#294d40;background:white;border:1px solid #dce9e1}.btn.light:hover{background:#f2f8f3}.btn.dark{color:#18372d;background:#d9efbe}.btn.dark:hover{background:#c8e8a2}.btn.small{min-height:38px;padding:9px 13px;font-size:.85rem}.link{background:transparent;color:#36775f;font-weight:700;padding:5px;border-radius:6px}.link:hover{background:#ebf5ed}.row{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.landing{max-width:1360px;margin:auto;padding:0 5%}.land-nav{height:88px;display:flex;align-items:center;justify-content:space-between;gap:15px;border-bottom:1px solid var(--line)}.brand{display:flex;align-items:center;gap:10px;text-decoration:none;color:var(--ink);font:800 1.3rem Manrope,sans-serif;letter-spacing:-.06em}.brand-icon{display:grid;place-items:center;width:36px;height:36px;border-radius:11px;background:#2b6752;color:#e5f4d7;font-size:1.25rem}.land-hero{display:grid;grid-template-columns:1fr .9fr;gap:8%;align-items:center;min-height:570px;padding:45px 0}.hero-copy h1{font-size:clamp(3.2rem,6vw,5.4rem);letter-spacing:-.07em;max-width:650px;margin:22px 0}.hero-copy h1 span{color:#528e70}.hero-copy p{max-width:490px;color:#72847c;font-size:1.08rem}.pill{display:inline-flex;align-items:center;gap:8px;border:1px solid #dae9dc;background:#eef7eb;color:#48765b;padding:8px 12px;border-radius:100px;font-size:.76rem;font-weight:800;letter-spacing:.04em}.hero-actions{display:flex;gap:12px;flex-wrap:wrap;margin-top:29px}.hero-note{margin-top:27px;font-size:.87rem;color:#829087}.hero-visual{position:relative;overflow:hidden;min-height:480px;border-radius:26px;background:#dcebdc;display:grid;place-items:center;isolation:isolate}.hero-visual:before,.hero-visual:after{content:'';position:absolute;z-index:-1;border:1px solid #b7d2ba;border-radius:50%;width:440px;height:440px;box-shadow:0 0 0 55px #ffffff35,0 0 0 110px #ffffff30}.hero-visual:after{width:210px;height:210px;right:-80px;top:-70px;background:#c7e2bc;box-shadow:none}.preview{width:min(75%,340px);padding:24px;border-radius:20px;background:white;box-shadow:0 25px 55px #355b3c22;transform:rotate(-4deg)}.preview-top{display:flex;justify-content:space-between;align-items:center}.mini-tag{background:#eaf5e4;color:#54865b;padding:7px 9px;border-radius:7px;font-size:.66rem;font-weight:800;letter-spacing:.08em}.preview h3{font-size:1.3rem;margin:21px 0 6px}.preview p{font-size:.8rem;color:#8c9a90;margin:0 0 18px}.preview-line{padding:13px;margin-top:8px;border-radius:9px;background:#f5f8f5;color:#4d6658;font-size:.85rem;font-weight:700}.preview-line span{display:inline-grid;place-items:center;width:24px;height:24px;border-radius:7px;background:#e1f0df;color:#4c8661;margin-right:9px}.float-card{position:absolute;bottom:10%;right:6%;padding:15px 18px;border-radius:13px;background:#234e3f;color:white;box-shadow:0 15px 35px #2a4b3833}.float-card strong,.float-card small{display:block}.float-card small{color:#c0d5c7;margin-top:4px}.features{display:grid;grid-template-columns:repeat(3,1fr);gap:20px;border-top:1px solid var(--line);padding:26px 0 45px}.feature{display:flex;gap:12px;align-items:center;font-weight:700;font-size:.9rem}.feature-icon{display:grid;place-items:center;width:42px;height:42px;border-radius:12px;background:#e8f2e7;color:#4c8061;font-size:1.2rem}.feature small{display:block;font-size:.78rem;color:#8c9a91;font-weight:400;margin-top:3px}.auth-wrap{min-height:100vh;display:grid;grid-template-columns:1fr 1fr}.auth-side{background:#193b31;color:#fff;padding:50px clamp(30px,7vw,110px);display:flex;flex-direction:column;justify-content:space-between}.auth-side .brand{color:#fff}.auth-side .brand-icon{background:#d5edb8;color:#235441}.auth-side h1{font-size:clamp(2.8rem,4.5vw,4.3rem);max-width:510px}.auth-side p{max-width:420px;color:#c1d2c7}.auth-main{display:grid;place-items:center;padding:40px 24px}.auth-card{width:min(100%,440px)}.auth-card h1{font-size:2.2rem}.auth-card .muted{font-size:.95rem}.form{display:grid;gap:17px;margin-top:25px}.form label{display:grid;gap:7px;font-size:.86rem;font-weight:700;color:#405a4d}.form input,.form textarea,.form select{width:100%;min-width:0;padding:13px 14px;border:1px solid #dbe6de;border-radius:9px;background:#fff;color:#20312e}.form textarea{min-height:110px;resize:vertical}.form input:focus,.form textarea:focus,.form select:focus{outline:0;border-color:#76aa8b;box-shadow:0 0 0 4px #e8f4e9}.form input[type=radio]{width:auto;accent-color:#34785d}.form input[type=file]{background:#fff}.form .btn{margin-top:3px}.auth-switch{margin-top:24px;text-align:center;color:#84918a;font-size:.9rem}.shell{min-height:100vh;display:grid;grid-template-columns:240px 1fr}.sidebar{background:#173a30;color:#e9f5eb;padding:28px 20px;display:flex;flex-direction:column;gap:40px}.sidebar .brand{color:white;padding:0 6px}.sidebar .brand-icon{background:#d6edc0;color:#285c49}.side-label{font-size:.68rem;letter-spacing:.12em;font-weight:800;color:#8daf9f;margin:0 10px 12px}.side-link{width:100%;display:flex;text-align:left;align-items:center;gap:12px;padding:12px;border-radius:9px;background:#305a49;color:#f4fbf4;font-weight:700}.side-bottom{margin-top:auto;border-top:1px solid #3a5d50;padding:19px 8px 0}.side-bottom small{display:block;color:#a8c3b1;margin-top:4px;overflow-wrap:anywhere}.workspace{min-width:0}.topbar{height:79px;background:#fff;border-bottom:1px solid #e7eee9;display:flex;align-items:center;justify-content:space-between;padding:0 5%;gap:20px}.topbar-title{font-weight:700;color:#435b4e;font-size:.9rem}.avatar{display:grid;place-items:center;width:37px;height:37px;border-radius:12px;background:#e5f1e4;color:#3f7957;font-weight:800}.content{max-width:1220px;padding:48px 5% 80px;margin:auto}.page-head{display:flex;justify-content:space-between;align-items:end;gap:20px;margin-bottom:32px}.page-head h1{font-size:2.4rem}.page-head p{margin:0}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,280px),1fr));gap:19px}.card,.panel{background:white;border:1px solid #e7eee9;border-radius:15px;box-shadow:0 12px 40px #1d4c2f08}.card{padding:22px}.card h3{margin:15px 0 8px}.card p{font-size:.9rem;min-height:44px}.card .row{margin-top:18px}.course-mark{width:46px;height:46px;display:grid;place-items:center;border-radius:13px;background:#e4f3e0;color:#4f8760;font-size:1.25rem}.tag{display:inline-flex;padding:6px 9px;border-radius:7px;background:#edf6ea;color:#4d8060;font-size:.73rem;font-weight:800}.tag.sand{background:#fbf2df;color:#98712e}.panel{padding:clamp(22px,3vw,32px)}.panel.narrow{max-width:670px}.section-head{display:flex;justify-content:space-between;align-items:center;gap:15px;margin:36px 0 15px}.section-head h2{margin:0}.list-row{display:flex;justify-content:space-between;align-items:center;gap:16px;padding:18px 0;border-bottom:1px solid #edf2ee}.list-row:last-child{border-bottom:0}.list-row h3{margin:0 0 5px}.list-row p{margin:0;font-size:.87rem}.progress{height:7px;border-radius:20px;background:#e9f0ea;overflow:hidden;margin:16px 0 7px}.progress span{height:100%;display:block;background:#70ad7b;border-radius:20px}.progress-label{font-size:.78rem;color:#829088}.empty{text-align:center;padding:55px 20px;color:#84928a}.empty h3{color:#294337}.back{margin-bottom:20px}.lesson-copy{white-space:pre-wrap;line-height:1.8;overflow-wrap:anywhere}.question{padding:18px 0;border-bottom:1px solid #edf2ee}.question:last-child{border-bottom:0}.option{display:flex;align-items:center;gap:10px;padding:12px;border:1px solid #e2ebe4;border-radius:9px;margin-top:8px;cursor:pointer}.option input{accent-color:#34785d}.question-editor .row input[type=radio]{width:auto}.question-editor .row input[type=text]{flex:1}.score{font:800 2.6rem Manrope,sans-serif;color:#34785d}.result-row{display:flex;justify-content:space-between;gap:15px;padding:13px 0;border-bottom:1px solid #edf2ee}.result-row:last-child{border-bottom:0}#toast{position:fixed;right:20px;bottom:20px;z-index:10;display:none;max-width:min(380px,calc(100vw - 40px));background:#213b31;color:#fff;border-radius:10px;padding:15px 18px;box-shadow:0 10px 40px #173b3233}@media(max-width:800px){.land-hero{grid-template-columns:1fr;gap:20px}.hero-visual{min-height:380px}.auth-wrap{grid-template-columns:1fr}.auth-side{min-height:240px;padding:28px}.auth-side h1{font-size:2.4rem}.auth-side p{margin-bottom:0}.shell{grid-template-columns:1fr}.sidebar{padding:15px 20px;display:flex;flex-direction:row;align-items:center;justify-content:space-between;gap:10px}.side-label,.side-link,.side-bottom{display:none}.topbar{height:64px}.content{padding:32px 20px 60px}}@media(max-width:520px){.landing{padding:0 18px}.land-nav{height:72px}.land-hero{padding:30px 0}.hero-copy h1{font-size:3rem}.hero-visual{min-height:320px}.features{grid-template-columns:1fr}.page-head{align-items:start;flex-direction:column}.page-head h1{font-size:2rem}.topbar{padding:0 20px}.list-row{align-items:flex-start;flex-direction:column}.auth-side{min-height:190px}.auth-side h1{font-size:2rem}.auth-side p{font-size:.9rem}}@media(prefers-reduced-motion:reduce){*,*:before,*:after{transition:none!important}}
```

#### `frontend/js/app.js`

Renders screens, sends API requests, and handles browser interactions.

```javascript
const API_BASE = 'http://127.0.0.1:8000/api';
const app = document.querySelector('#app');
let token = localStorage.getItem('learnspace_token') || '';
let currentUser = null;
const escapeHtml = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const button = (label, action, style='btn') => `<button type="button" class="${style}" data-action="${action}">${label}</button>`;
function notify(message) { const node=document.querySelector('#toast'); node.textContent=message; node.style.display='block'; clearTimeout(notify.timer); notify.timer=setTimeout(()=>node.style.display='none',4000); }
async function api(path,{method='GET',body,form=false}={}) {
  const headers={...(token?{Authorization:`Bearer ${token}`}:{})};
  if(!form && body!==undefined) headers['Content-Type']='application/json';
  let response;
  try { response=await fetch(API_BASE+path,{method,headers,body:body===undefined?undefined:form?body:JSON.stringify(body)}); }
  catch { throw new Error('Cannot reach the backend. Make sure it is running.'); }
  if(!response.ok){const error=await response.json().catch(()=>({}));throw new Error(error.message||'Something went wrong.');}
  return response.status===204?null:response.json();
}
function brand(){return `<a class="brand" href="index.html"><span class="brand-icon">✳</span>learnspace<span style="color:#79ad84">.</span></a>`}
function render(html){app.innerHTML=html;window.scrollTo(0,0)}
function landing(){currentUser=null;render(`<div class="landing"><nav class="land-nav">${brand()}<div class="row">${button('Log in','login','btn light small')} ${button('Get started','signup','btn small')}</div></nav><section class="land-hero"><div class="hero-copy"><div class="pill">✳ &nbsp; A BETTER SPACE TO LEARN</div><h1>Little steps.<br><span>Big possibilities.</span></h1><p>Bring courses, lessons, and quizzes together in one thoughtful space for teaching and learning.</p><div class="hero-actions">${button('Start learning','signup')} ${button('I have an account','login','btn light')}</div><div class="hero-note">✦ &nbsp; Made for curious minds and great teachers</div></div><div class="hero-visual" aria-hidden="true"><div class="preview"><div class="preview-top"><span class="mini-tag">YOUR LEARNING SPACE</span><span style="color:#b9c9bd">•••</span></div><h3>Every day is a chance to grow.</h3><p>One lesson at a time</p><div class="preview-line"><span>✦</span> Discover something new</div><div class="preview-line"><span>✓</span> Make progress your way</div><div class="preview-line"><span>◈</span> Celebrate what you know</div></div><div class="float-card"><strong>Keep growing ✨</strong><small>Great things take practice.</small></div></div></section><div class="features"><div class="feature"><span class="feature-icon">◈</span><span>Courses in one place<small>Everything easy to find</small></span></div><div class="feature"><span class="feature-icon">✓</span><span>Learn at your pace<small>Pick up where you left off</small></span></div><div class="feature"><span class="feature-icon">✦</span><span>See your progress<small>Every small step counts</small></span></div></div></div>`)}
function auth(mode='login'){
 const signup=mode==='signup';render(`<div class="auth-wrap"><div class="auth-side">${brand()}<div><div class="eyebrow" style="color:#aed4b5">A LITTLE PROGRESS EVERY DAY</div><h1>Make room for learning.</h1><p>A thoughtful place to share knowledge, build confidence, and keep moving forward.</p></div><small style="color:#94b4a0">Learnspace · A place to grow</small></div><div class="auth-main"><div class="auth-card"><div class="eyebrow">${signup?'GET STARTED':'WELCOME BACK'}</div><h1>${signup?'Create your account':'Good to see you.'}</h1><p class="muted">${signup?'Choose how you’ll use Learnspace.':'Log in to continue your learning journey.'}</p><form class="form" id="auth-form">${signup?'<label>Your name<input name="display_name" required maxlength="100" placeholder="Enter your name"></label>':''}<label>Email address<input name="email" type="email" required placeholder="you@example.com"></label><label>Password<input name="password" type="password" required minlength="8" maxlength="72" placeholder="At least 8 characters"></label>${signup?'<label>I am a<select name="role"><option value="student">Student</option><option value="teacher">Teacher</option></select></label>':''}<button class="btn">${signup?'Create account':'Log in'}</button></form><div class="auth-switch">${signup?'Already have an account?':'New to Learnspace?'} ${button(signup?'Log in':'Create an account',signup?'login':'signup','link')}</div></div></div></div>`);
 document.querySelector('#auth-form').onsubmit=async event=>{event.preventDefault();try{const data=Object.fromEntries(new FormData(event.target));const result=await api(`/auth/${mode}`,{method:'POST',body:data});token=result.access_token;localStorage.setItem('learnspace_token',token);currentUser=await api('/auth/me');dashboard()}catch(error){notify(error.message)}};
}
function shell(body,title='My learning'){
 const teacher=currentUser.role==='teacher';render(`<div class="shell"><aside class="sidebar"><div>${brand()}</div><div><div class="side-label">YOUR SPACE</div><button class="side-link" data-action="dashboard">◫ &nbsp; ${teacher?'My courses':'Explore courses'}</button></div><div class="side-bottom"><strong>${escapeHtml(currentUser.display_name)}</strong><small>${teacher?'Teacher':'Student'} account</small></div></aside><div class="workspace"><header class="topbar"><span class="topbar-title">${escapeHtml(title)}</span><div class="row"><span class="avatar">${escapeHtml(currentUser.display_name.charAt(0).toUpperCase())}</span>${button('Log out','logout','link')}</div></header><main class="content">${body}</main></div></div>`);
}
async function dashboard(){try{const courses=await api('/courses');const teacher=currentUser.role==='teacher';const enrolled=courses.filter(c=>c.enrolled);const recent=teacher?[]:await api('/me/attempts');const intro=teacher?'Your courses, all in one place.':'Discover a course and make it yours.';shell(`<div class="page-head"><div><div class="eyebrow">${teacher?'TEACHER WORKSPACE':'YOUR LEARNING SPACE'}</div><h1>Welcome, ${escapeHtml(currentUser.display_name)}.</h1><p class="muted">${intro}</p></div>${teacher?button('+ Create course','new-course'):''}</div>${!teacher&&enrolled.length?`<div class="section-head"><h2>My learning</h2><span class="muted">${enrolled.length} enrolled</span></div><div class="grid">${enrolled.map(c=>courseCard(c,true)).join('')}</div><div class="section-head"><h2>Explore courses</h2></div>`:''}${courses.length?`<div class="grid">${(teacher?courses:courses.filter(c=>!c.enrolled)).map(c=>courseCard(c,teacher||c.enrolled)).join('')||'<p class="muted">You’re enrolled in all available courses.</p>'}</div>`:`<div class="panel empty"><div class="course-mark" style="margin:0 auto 16px">✳</div><h3>${teacher?'Your first course starts here':'No courses available yet'}</h3><p>${teacher?'Create a welcoming space for your lessons and quizzes.':'Your teacher’s courses will appear here.'}</p>${teacher?button('+ Create course','new-course'):''}</div>`}${!teacher&&recent.length?`<div class="section-head"><h2>Recent quiz scores</h2></div><div class="panel">${recent.slice(0,5).map(a=>`<div class="result-row"><span>${escapeHtml(a.quiz_title)} <span class="muted">· ${escapeHtml(a.course_title)}</span></span><strong>${a.score} / ${a.total} · ${a.percentage??'—'}%</strong></div>`).join('')}</div>`:''}`,'Dashboard')}catch(error){notify(error.message)}}
function courseCard(c,open){const ratio=c.lessons_count?Math.round(c.completed_lessons/c.lessons_count*100):0;return `<article class="card"><div class="row" style="justify-content:space-between"><span class="course-mark">◈</span><span class="tag">${c.lessons_count} LESSON${c.lessons_count===1?'':'S'}</span></div><h3>${escapeHtml(c.title)}</h3><p class="muted">${escapeHtml(c.description||'A space to learn something new.')}</p><div class="muted" style="font-size:.82rem">By ${escapeHtml(c.teacher_name)}</div>${c.enrolled?`<div class="progress"><span style="width:${ratio}%"></span></div><div class="progress-label">${c.completed_lessons} of ${c.lessons_count} lessons complete</div>`:''}<div class="row">${open?button(currentUser.role==='teacher'?'Manage course':'Continue learning',`course:${c.id}`,'btn small'):button('Enroll in course',`enroll:${c.id}`,'btn small')}</div></article>`}
function courseForm(course){shell(`<div class="back">${button('Back to courses','dashboard','link')}</div><div class="panel narrow"><div class="eyebrow">YOUR COURSE</div><h1>${course?'Edit course':'Create a course'}</h1><p class="muted">Start with a name and a short description.</p><form id="course-form" class="form"><label>Course title<input name="title" required maxlength="200" value="${escapeHtml(course?.title||'')}" placeholder="e.g. Introduction to design"></label><label>Description<textarea name="description" maxlength="2000" placeholder="What will students learn?">${escapeHtml(course?.description||'')}</textarea></label><button class="btn">${course?'Save changes':'Create course'}</button></form></div>`,'Course details');document.querySelector('#course-form').onsubmit=async event=>{event.preventDefault();try{const data=Object.fromEntries(new FormData(event.target));const c=await api(course?`/courses/${course.id}`:'/courses',{method:course?'PUT':'POST',body:data});coursePage(c.id)}catch(error){notify(error.message)}}}
async function coursePage(id){try{const [course,lessons,quizzes]=await Promise.all([api(`/courses/${id}`),api(`/courses/${id}/lessons`),api(`/courses/${id}/quizzes`)]);const teacher=currentUser.role==='teacher';const students=teacher?await api(`/courses/${id}/students`):[];shell(`<div class="back">${button('Back to courses','dashboard','link')}</div><div class="page-head"><div><div class="eyebrow">${teacher?'YOUR COURSE':'LEARNING PATH'}</div><h1>${escapeHtml(course.title)}</h1><p class="muted">${escapeHtml(course.description||'A little learning goes a long way.')}</p></div>${teacher?button('Edit details',`edit-course:${id}`,'btn light'):''}</div>${!teacher?`<div class="panel"><strong>Your progress</strong><div class="progress"><span style="width:${course.lessons_count?Math.round(100*course.completed_lessons/course.lessons_count):0}%"></span></div><div class="progress-label">${course.completed_lessons} of ${course.lessons_count} lessons complete</div></div>`:''}<div class="section-head"><h2>Lessons</h2>${teacher?button('+ Add lesson',`new-lesson:${id}`,'btn light small'):''}</div><div class="panel">${lessons.length?lessons.map((l,i)=>`<div class="list-row"><div><div class="eyebrow">LESSON ${i+1} ${l.completed?' · COMPLETED':''}</div><h3>${escapeHtml(l.title)}</h3><p class="muted">${l.video_url?'Video · ':''}${l.attachment_name?'File · ':''}Lesson</p></div><div class="row">${button('Open lesson',`lesson:${id}:${l.id}`,'btn light small')}${teacher?button('Edit',`edit-lesson:${id}:${l.id}`,'link'):''}</div></div>`).join(''):'<div class="empty">No lessons yet.</div>'}</div><div class="section-head"><h2>Quizzes</h2>${teacher?button('+ Add quiz',`new-quiz:${id}`,'btn light small'):''}</div><div class="panel">${quizzes.length?quizzes.map(q=>`<div class="list-row"><div><h3>${escapeHtml(q.title)}</h3><p class="muted">${q.questions.length} question${q.questions.length===1?'':'s'}</p></div>${button(teacher?'Manage quiz':'Open quiz',`quiz:${id}:${q.id}`,'btn light small')}</div>`).join(''):'<div class="empty">No quizzes yet.</div>'}</div>${teacher?`<div class="section-head"><h2>Enrolled students</h2><span class="tag">${students.length} TOTAL</span></div><div class="panel">${students.length?students.map(s=>`<div class="list-row"><div><h3>${escapeHtml(s.display_name)}</h3><p class="muted">${escapeHtml(s.email)}</p></div><span class="tag">${s.completed_lessons} / ${s.total_lessons} LESSONS</span></div>`).join(''):'<div class="empty">No students enrolled yet.</div>'}</div>`:''}`,'Course') }catch(error){notify(error.message)}}
function lessonForm(courseId,lesson){shell(`<div class="back">${button('Back to course',`course:${courseId}`,'link')}</div><div class="panel narrow"><div class="eyebrow">LESSON EDITOR</div><h1>${lesson?'Edit lesson':'Add a lesson'}</h1><p class="muted">Add your lesson text and an optional video link or file.</p><form id="lesson-form" class="form"><label>Lesson title<input name="title" required maxlength="200" value="${escapeHtml(lesson?.title||'')}" placeholder="Give your lesson a title"></label><label>Lesson text<textarea name="content" maxlength="50000" placeholder="Write your lesson here">${escapeHtml(lesson?.content||'')}</textarea></label><label>Video URL <span class="muted">Optional</span><input name="video_url" type="url" maxlength="2000" value="${escapeHtml(lesson?.video_url||'')}" placeholder="https://..."></label><label>Lesson file <span class="muted">Optional · up to 10 MB${lesson?.attachment_name?' · Current: '+escapeHtml(lesson.attachment_name):''}</span><input name="file" type="file"></label><button class="btn">Save lesson</button></form></div>`,'Lesson editor');document.querySelector('#lesson-form').onsubmit=async event=>{event.preventDefault();const data=new FormData(event.target);const file=data.get('file');try{const result=await api(lesson?`/lessons/${lesson.id}`:`/courses/${courseId}/lessons`,{method:lesson?'PUT':'POST',body:{title:data.get('title'),content:data.get('content'),video_url:data.get('video_url')}});if(file&&file.size){const upload=new FormData();upload.append('file',file);try{await api(`/lessons/${result.id}/attachment`,{method:'POST',body:upload,form:true})}catch(error){notify(`Lesson saved, but the file could not be uploaded: ${error.message}`);coursePage(courseId);return}}coursePage(courseId)}catch(error){notify(error.message)}}}
async function lessonPage(courseId,lessonId){try{const lessons=await api(`/courses/${courseId}/lessons`);const l=lessons.find(x=>x.id===Number(lessonId));if(!l)throw new Error('Lesson not found.');const teacher=currentUser.role==='teacher';shell(`<div class="back">${button('Back to course',`course:${courseId}`,'link')}</div><div class="panel"><div class="eyebrow">LESSON ${l.position+1}</div><h1>${escapeHtml(l.title)}</h1><div class="lesson-copy">${escapeHtml(l.content||'')}</div>${l.video_url?`<p><a href="${escapeHtml(l.video_url)}" target="_blank" rel="noopener noreferrer">Open lesson video</a></p>`:''}${l.attachment_name?`<div class="row" style="margin-top:20px">${button('Download '+escapeHtml(l.attachment_name),`download:${l.id}`,'btn light small')}</div>`:''}<div class="row" style="margin-top:28px">${teacher?button('Edit lesson',`edit-lesson:${courseId}:${l.id}`,'btn light'):l.completed?'<span class="tag">✓ LESSON COMPLETED</span>':button('Mark as complete',`complete:${courseId}:${l.id}`)}</div></div>`,'Lesson')}catch(error){notify(error.message)}}
function quizForm(courseId){shell(`<div class="back">${button('Back to course',`course:${courseId}`,'link')}</div><div class="panel narrow"><div class="eyebrow">QUIZ BUILDER</div><h1>Create a quiz</h1><p class="muted">Give your quiz a name, then add questions.</p><form id="quiz-form" class="form"><label>Quiz title<input name="title" required maxlength="200" placeholder="e.g. Check your understanding"></label><button class="btn">Create quiz</button></form></div>`,'Create quiz');document.querySelector('#quiz-form').onsubmit=async event=>{event.preventDefault();try{const q=await api(`/courses/${courseId}/quizzes`,{method:'POST',body:Object.fromEntries(new FormData(event.target))});quizPage(courseId,q.id)}catch(error){notify(error.message)}}}
async function quizPage(courseId,quizId){try{const [q,attempts]=await Promise.all([api(`/quizzes/${quizId}`),api(`/quizzes/${quizId}/attempts`)]);const teacher=currentUser.role==='teacher';shell(`<div class="back">${button('Back to course',`course:${courseId}`,'link')}</div><div class="page-head"><div><div class="eyebrow">${teacher?'QUIZ BUILDER':'TIME TO PRACTICE'}</div><h1>${escapeHtml(q.title)}</h1><p class="muted">${q.questions.length} question${q.questions.length===1?'':'s'} · 1 point each</p></div>${teacher?button('+ Add question',`new-question:${courseId}:${quizId}`):''}</div><div class="panel">${q.questions.length?teacher?q.questions.map((x,i)=>`<div class="question"><div class="eyebrow">QUESTION ${i+1}</div><h3>${escapeHtml(x.text)}</h3>${x.options.map(o=>`<div class="option">${o.is_correct?'✓':'○'} &nbsp; ${escapeHtml(o.text)}</div>`).join('')}</div>`).join(''):`<form id="attempt-form">${q.questions.map((x,i)=>`<div class="question"><div class="eyebrow">QUESTION ${i+1}</div><h3>${escapeHtml(x.text)}</h3>${x.options.map(o=>`<label class="option"><input type="radio" name="q${x.id}" value="${o.id}" required> ${escapeHtml(o.text)}</label>`).join('')}</div>`).join('')}<button class="btn" style="margin-top:22px">Submit quiz</button></form>`:'<div class="empty">No questions yet.</div>'}</div><div class="section-head"><h2>${teacher?'Student results':'Your attempts'}</h2></div><div class="panel">${attempts.length?attempts.map(a=>`<div class="result-row"><span>${teacher?escapeHtml(a.student_name):new Date(a.submitted_at+'Z').toLocaleDateString()}</span><strong>${a.score} / ${a.total} · ${a.percentage??'—'}%</strong></div>`).join(''):'<div class="empty">No attempts yet.</div>'}</div>`,'Quiz');if(!teacher&&q.questions.length)document.querySelector('#attempt-form').onsubmit=async event=>{event.preventDefault();try{const form=new FormData(event.target);const answers=q.questions.map(x=>({question_id:x.id,selected_option_id:Number(form.get(`q${x.id}`))}));const result=await api(`/quizzes/${quizId}/attempts`,{method:'POST',body:{answers}});shell(`<div class="panel narrow" style="text-align:center"><div class="eyebrow">QUIZ COMPLETE</div><h1>Nice work!</h1><p class="muted">Here’s how you did</p><div class="score">${result.score} / ${result.total}</div><p class="muted">${result.percentage}%</p>${button('Back to quiz',`quiz:${courseId}:${quizId}`)}</div>`,'Quiz results')}catch(error){notify(error.message)}}}catch(error){notify(error.message)}}
function questionForm(courseId,quizId){shell(`<div class="back">${button('Back to quiz',`quiz:${courseId}:${quizId}`,'link')}</div><div class="panel narrow"><div class="eyebrow">QUIZ BUILDER</div><h1>Add a question</h1><p class="muted">Add two to four choices and select the correct answer.</p><form class="form question-editor" id="question-form"><label>Question<input name="text" required maxlength="1000" placeholder="What would you like to ask?"></label><div>${[0,1,2,3].map(i=>`<label class="row" style="margin-bottom:10px"><input type="radio" name="correct" value="${i}" ${i===0?'checked':''}><input type="text" name="option${i}" maxlength="500" ${i<2?'required':''} placeholder="Choice ${i+1}${i<2?' (required)':' (optional)'}"></label>`).join('')}</div><button class="btn">Add question</button></form></div>`,'Add question');document.querySelector('#question-form').onsubmit=async event=>{event.preventDefault();let f=new FormData(event.target);let options=[0,1,2,3].map(i=>({text:String(f.get(`option${i}`)).trim(),is_correct:Number(f.get('correct'))===i})).filter(o=>o.text);try{await api(`/quizzes/${quizId}/questions`,{method:'POST',body:{text:f.get('text'),options}});quizPage(courseId,quizId)}catch(error){notify(error.message)}}}
async function downloadLesson(id){const response=await fetch(`${API_BASE}/lessons/${id}/attachment`,{headers:{Authorization:`Bearer ${token}`}});if(!response.ok)throw new Error('Could not download the file.');const blob=await response.blob();const disposition=response.headers.get('content-disposition')||'';const match=disposition.match(/filename\*?=(?:UTF-8''|"?)([^";]+)/i);const name=match?decodeURIComponent(match[1]):'lesson-file';const url=URL.createObjectURL(blob);const link=document.createElement('a');link.href=url;link.download=name;document.body.appendChild(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),1000)}
document.addEventListener('click',async event=>{const element=event.target.closest('[data-action]');if(!element)return;const [action,...args]=element.dataset.action.split(':');try{if(action==='login'||action==='signup')auth(action);else if(action==='logout'){token='';currentUser=null;localStorage.removeItem('learnspace_token');landing()}else if(action==='dashboard')dashboard();else if(action==='new-course')courseForm();else if(action==='edit-course')courseForm(await api(`/courses/${args[0]}`));else if(action==='course')coursePage(args[0]);else if(action==='enroll'){await api(`/courses/${args[0]}/enroll`,{method:'POST'});coursePage(args[0])}else if(action==='new-lesson')lessonForm(args[0]);else if(action==='edit-lesson'){const items=await api(`/courses/${args[0]}/lessons`);lessonForm(args[0],items.find(x=>x.id===Number(args[1])))}else if(action==='lesson')lessonPage(args[0],args[1]);else if(action==='complete'){await api(`/lessons/${args[1]}/complete`,{method:'POST'});lessonPage(args[0],args[1])}else if(action==='download')downloadLesson(args[0]).catch(error=>notify(error.message));else if(action==='new-quiz')quizForm(args[0]);else if(action==='quiz')quizPage(args[0],args[1]);else if(action==='new-question')questionForm(args[0],args[1])}catch(error){notify(error.message)}});
async function start(){if(!token){landing();return}try{currentUser=await api('/auth/me');dashboard()}catch{token='';localStorage.removeItem('learnspace_token');landing()}}start();
```

### 4.1 Follow the frontend flow

1. A user opens the frontend and signs up or logs in as a teacher or student.
2. Teachers create courses and add lessons and quizzes. Students browse courses and enroll.
3. An enrolled student opens lessons, downloads attachments where available, and marks lessons complete.
4. Students submit quizzes and see scores. Teachers see the quiz attempts in their course.
