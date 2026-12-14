"""
Telegram-бот для чтения и анализа CSV-файлов.
Поддержка RU/EN промптов, логирование в SQLite для курсового эксперимента.

Стек: aiogram 3.x, OpenAI SDK (совместим с DeepSeek/GPT), pandas, subprocess, sqlite3.
"""

import os
import re
import sys
import time
import asyncio
import sqlite3
import logging
import subprocess
from datetime import datetime
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from aiogram import Bot, Dispatcher, F
from aiogram.types import Message, Document
from aiogram.filters import Command

# ============================================================
# КОНФИГУРАЦИЯ
# ============================================================

load_dotenv()

BOT_TOKEN = os.getenv("BOT_TOKEN")
LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")

UPLOAD_DIR = "uploads"
DB_PATH = "logs.db"
CODE_TIMEOUT = 30  # секунд на выполнение сгенерированного кода

logging.basicConfig(level=logging.INFO)

# ============================================================
# БАЗА ДАННЫХ (ЛОГИРОВАНИЕ)
# ============================================================

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS requests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            lang TEXT,
            model TEXT,
            user_query TEXT,
            csv_file TEXT,
            generated_code TEXT,
            status TEXT,
            error TEXT,
            output TEXT,
            exec_time REAL,
            created_at TEXT
        )
    """)
    conn.commit()
    conn.close()


def log_request(user_id, lang, model, user_query, csv_file,
                generated_code, status, error, output, exec_time):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO requests
        (user_id, lang, model, user_query, csv_file, generated_code,
         status, error, output, exec_time, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        user_id, lang, model, user_query, csv_file,
        generated_code, status, error, output, exec_time,
        datetime.now().isoformat()
    ))
    conn.commit()
    conn.close()

# ============================================================
# ПРОМПТЫ (ЯДРО ЭКСПЕРИМЕНТА RU/EN)
# ============================================================

SYSTEM_PROMPTS = {
    "ru": """Ты — ассистент по анализу CSV-файлов.
Пользователь загрузил CSV со следующими параметрами:
- Путь к файлу: {file_path}
- Колонки: {columns}
- Разделитель: {sep}
- Кодировка: {encoding}

Сгенерируй Python-код на pandas, который выполняет запрос пользователя.
Требования:
- Код должен быть самодостаточным и выполняться без аргументов.
- Результат выведи через print().
- Верни ТОЛЬКО код без пояснений и без markdown-разметки.
""",

    "en": """You are a CSV analysis assistant.
The user uploaded a CSV with the following parameters:
- File path: {file_path}
- Columns: {columns}
- Separator: {sep}
- Encoding: {encoding}

Generate Python code using pandas that performs the user's request.
Requirements:
- The code must be self-contained and run without arguments.
- Print the result using print().
- Return ONLY code without explanations and without markdown formatting.
""",
}


def build_system_prompt(lang: str, file_path: str, columns: list,
                        sep: str, encoding: str) -> str:
    template = SYSTEM_PROMPTS.get(lang, SYSTEM_PROMPTS["en"])
    return template.format(
        file_path=file_path,
        columns=", ".join(columns),
        sep=sep,
        encoding=encoding,
    )

# ============================================================
# КЛИЕНТ LLM
# ============================================================

client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)


def generate_code(system_prompt: str, user_query: str) -> str:
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_query},
        ],
        temperature=0.2,
    )
    raw = response.choices[0].message.content
    return extract_code(raw)


def extract_code(text: str) -> str:
    """Достаёт код из markdown-блока или возвращает текст как есть."""
    match = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()

# ============================================================
# РАБОТА С CSV И ВЫПОЛНЕНИЕ КОДА
# ============================================================

def detect_csv_meta(file_path: str) -> dict:
    """Определяет разделитель, кодировку и колонки."""
    encoding = "utf-8"
    try:
        df = pd.read_csv(file_path, nrows=5)
    except UnicodeDecodeError:
        encoding = "cp1251"
        df = pd.read_csv(file_path, nrows=5, encoding=encoding)
    except Exception:
        df = pd.read_csv(file_path, nrows=5, sep=";")
        encoding = "utf-8"

    with open(file_path, "r", encoding=encoding, errors="ignore") as f:
        first_line = f.readline()
    sep = ";" if first_line.count(";") > first_line.count(",") else ","

    return {
        "columns": list(df.columns.astype(str)),
        "sep": sep,
        "encoding": encoding,
    }


def execute_code(code: str, timeout: int = CODE_TIMEOUT) -> tuple:
    """Выполняет код в отдельном процессе. Возвращает (status, output, error, time)."""
    code_path = "temp_generated.py"
    with open(code_path, "w", encoding="utf-8") as f:
        f.write(code)

    start = time.time()
    try:
        result = subprocess.run(
            [sys.executable, code_path],
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
        )
        exec_time = time.time() - start
        if result.returncode == 0:
            return "success", result.stdout.strip(), None, exec_time
        return "error", result.stdout.strip(), result.stderr.strip(), exec_time
    except subprocess.TimeoutExpired:
        return "timeout", "", f"Timeout {timeout}s", time.time() - start
    finally:
        if os.path.exists(code_path):
            os.remove(code_path)

# ============================================================
# TELEGRAM-БОТ
# ============================================================

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()

# Хранилище: user_id -> {lang, file_path, meta}
user_state = {}


@dp.message(Command("start"))
async def cmd_start(message: Message):
    await message.answer(
        "Привет! Я бот для анализа CSV.\n\n"
        "1. Отправь CSV-файл\n"
        "2. Выбери язык: /lang_ru или /lang_en\n"
        "3. Напиши запрос (например: «покажи первые 5 строк»)\n\n"
        "По умолчанию язык — русский."
    )


@dp.message(Command("lang_ru"))
async def set_lang_ru(message: Message):
    user_state.setdefault(message.from_user.id, {})["lang"] = "ru"
    await message.answer("Язык промпта: русский 🇷🇺")


@dp.message(Command("lang_en"))
async def set_lang_en(message: Message):
    user_state.setdefault(message.from_user.id, {})["lang"] = "en"
    await message.answer("Prompt language: English 🇬🇧")


@dp.message(F.document)
async def handle_csv(message: Message):
    doc: Document = message.document
    if not doc.file_name.lower().endswith(".csv"):
        await message.answer("Пожалуйста, отправь файл с расширением .csv")
        return

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    file_path = os.path.join(UPLOAD_DIR, f"{message.from_user.id}_{doc.file_name}")

    file = await bot.get_file(doc.file_id)
    await bot.download_file(file.file_path, file_path)

    try:
        meta = detect_csv_meta(file_path)
    except Exception as e:
        await message.answer(f"Не удалось прочитать CSV: {e}")
        return

    state = user_state.setdefault(message.from_user.id, {})
    state["file_path"] = file_path
    state["meta"] = meta
    state.setdefault("lang", "ru")

    await message.answer(
        f"Файл загружен ✅\n"
        f"Колонки: {', '.join(meta['columns'])}\n"
        f"Разделитель: `{meta['sep']}`, кодировка: `{meta['encoding']}`\n\n"
        f"Теперь напиши запрос. Язык промпта: {state['lang']}"
    )


@dp.message(F.text)
async def handle_query(message: Message):
    uid = message.from_user.id
    state = user_state.get(uid)

    if not state or "file_path" not in state:
        await message.answer("Сначала отправь CSV-файл.")
        return

    lang = state.get("lang", "ru")
    file_path = state["file_path"]
    meta = state["meta"]

    await message.answer("Генерирую код… ⏳")

    system_prompt = build_system_prompt(
        lang=lang,
        file_path=os.path.abspath(file_path),
        columns=meta["columns"],
        sep=meta["sep"],
        encoding=meta["encoding"],
    )

    try:
        code = generate_code(system_prompt, message.text)
    except Exception as e:
        await message.answer(f"Ошибка LLM: {e}")
        return

    status, output, error, exec_time = execute_code(code)

    log_request(
        user_id=uid,
        lang=lang,
        model=LLM_MODEL,
        user_query=message.text,
        csv_file=os.path.basename(file_path),
        generated_code=code,
        status=status,
        error=error,
        output=output,
        exec_time=exec_time,
    )

    if status == "success":
        answer = f"✅ Результат:\n\n{output[:3500]}"
    elif status == "timeout":
        answer = f"⏱ Превышено время выполнения.\n\n{error}"
    else:
        answer = f"❌ Ошибка выполнения:\n\n{error[:2000]}\n\nСгенерированный код:\n{code[:1500]}"

    await message.answer(answer)

# ============================================================
# ЗАПУСК
# ============================================================

async def main():
    init_db()
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())