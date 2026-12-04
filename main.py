
import os
import json
import asyncio
from pathlib import Path
from contextlib import AsyncExitStack

from dotenv import load_dotenv
from openai import AsyncOpenAI
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# ============================================================
# 1. ЗАГРУЗКА НАСТРОЕК
# ============================================================

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

CLIENTS_PATH = os.getenv("CLIENTS_PATH", "./clients")
REPORTS_PATH = os.getenv("REPORTS_PATH", "./reports")

GOOGLE_CREDENTIALS = os.getenv("GOOGLE_CREDENTIALS")
SPREADSHEET_ID = os.getenv("SPREADSHEET_ID")

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

MAX_TOOL_ROUNDS = 8


def validate_config():
    """Проверяет наличие обязательных настроек."""

    required = {
        "OPENAI_API_KEY": OPENAI_API_KEY,
        "GOOGLE_CREDENTIALS": GOOGLE_CREDENTIALS,
        "SPREADSHEET_ID": SPREADSHEET_ID,
        "TELEGRAM_BOT_TOKEN": TELEGRAM_BOT_TOKEN,
        "TELEGRAM_CHAT_ID": TELEGRAM_CHAT_ID,
    }

    missing = [
        name for name, value in required.items()
        if not value or not value.strip()
    ]

    if missing:
        raise ValueError(
            "Не заполнены обязательные настройки: "
            + ", ".join(missing)
        )

    credentials_path = Path(GOOGLE_CREDENTIALS).expanduser()

    if not credentials_path.is_file():
        raise FileNotFoundError(
            f"Не найден файл Google Credentials: {credentials_path}"
        )

    clients_path = Path(CLIENTS_PATH).expanduser().resolve()

    if not clients_path.is_dir():
        raise FileNotFoundError(
            f"Не найдена папка клиентов: {clients_path}"
        )

    reports_path = Path(REPORTS_PATH).expanduser().resolve()
    reports_path.mkdir(parents=True, exist_ok=True)

    return clients_path, reports_path


# ============================================================
# 2. ПОДГОТОВКА MCP ИНСТРУМЕНТОВ ДЛЯ OPENAI
# ============================================================

def clean_schema(value):
    """Удаляет ограничения JSON Schema, несовместимые с API."""

    if isinstance(value, dict):
        return {
            key: clean_schema(item)
            for key, item in value.items()
            if key not in ("exclusiveMaximum", "exclusiveMinimum")
        }

    if isinstance(value, list):
        return [clean_schema(item) for item in value]

    return value


def convert_tools(mcp_tools, prefix):
    """Преобразует MCP-инструменты в формат OpenAI."""

    tools = []

    for tool in mcp_tools:
        schema = clean_schema(tool.inputSchema)

        tools.append({
            "type": "function",
            "function": {
                "name": f"{prefix}__{tool.name}",
                "description": tool.description or "",
                "parameters": schema,
            }
        })

    return tools

# ============================================================
# 3. ПОДТВЕРЖДЕНИЕ ОПЕРАЦИЙ
# ============================================================

def requires_confirmation(tool_name):
    """Определяет, нужно ли подтверждение перед вызовом инструмента."""

    read_prefixes = (
        "list",
        "get",
        "read",
        "search",
        "find",
        "describe",
    )

    real_name = tool_name.split("__", 1)[-1].lower()

    return not real_name.startswith(read_prefixes)


def confirm_action(tool_name, arguments):
    """Запрашивает подтверждение потенциально изменяющей операции."""

    print("\n" + "=" * 60)
    print("ТРЕБУЕТСЯ ПОДТВЕРЖДЕНИЕ")
    print(f"Инструмент: {tool_name}")
    print("Параметры:")
    print(json.dumps(arguments, ensure_ascii=False, indent=2))
    print("=" * 60)

    answer = input("Разрешить выполнение? (да/нет): ").strip().lower()

    return answer in ("да", "д", "yes", "y")

# ============================================================
# 4. ПОДКЛЮЧЕНИЕ MCP СЕРВЕРОВ
# ============================================================

async def connect_mcp_servers(exit_stack, clients_path, reports_path):

    filesystem_params = StdioServerParameters(
        command="npx",
        args=[
            "-y",
            "@modelcontextprotocol/server-filesystem",
            str(clients_path),
            str(reports_path),
        ],
    )

    sheets_env = {
        **os.environ,
        "GOOGLE_APPLICATION_CREDENTIALS": str(
            Path(GOOGLE_CREDENTIALS).expanduser().resolve()
        ),
        "SPREADSHEET_ID": SPREADSHEET_ID,
    }

    sheets_params = StdioServerParameters(
        command="npx",
        args=["-y", "mcp-google-sheets"],
        env=sheets_env,
    )

    telegram_env = {
        **os.environ,
        "TELEGRAM_BOT_TOKEN": TELEGRAM_BOT_TOKEN,
        "TELEGRAM_CHANNEL_ID": TELEGRAM_CHAT_ID,
    }

    telegram_params = StdioServerParameters(
        command="npx",
        args=["-y", "mcp-telegram-bot"],
        env=telegram_env,
    )

    server_params = {
        "filesystem": filesystem_params,
        "sheets": sheets_params,
        "telegram": telegram_params,
    }

    sessions = {}
    all_tools = []

    for prefix, params in server_params.items():

        print(f"\n[INFO] Подключение MCP: {prefix}")

        read_stream, write_stream = await exit_stack.enter_async_context(
            stdio_client(params)
        )

        session = await exit_stack.enter_async_context(
            ClientSession(read_stream, write_stream)
        )

        await session.initialize()

        sessions[prefix] = session

        mcp_tools = (await session.list_tools()).tools

        print(f"[INFO] {prefix}: найдено инструментов — {len(mcp_tools)}")

        for tool in mcp_tools:
            print(f"  - {tool.name}: {tool.description or ''}")

        all_tools.extend(convert_tools(mcp_tools, prefix))

    print("\n[INFO] Все MCP-серверы подключены.")
    print(f"[INFO] Всего инструментов: {len(all_tools)}")

    return sessions, all_tools

# ============================================================
# 5. СИСТЕМНАЯ ИНСТРУКЦИЯ AI-ОПЕРАТОРА
# ============================================================

SYSTEM_INSTRUCTION = """
Ты — AI-оператор клиентской базы фитнес-клуба.

Твоя задача — анализировать информацию о клиентах,
выявлять проблемы и формировать отчёты для руководителя.

У тебя есть три источника данных:

1. FILESYSTEM
   Папки клиентов, заметки, история взаимодействия и договоры.

2. GOOGLE SHEETS
   Основная таблица клиентов со статусами, датами и суммами.

3. TELEGRAM
   Отправка подготовленных отчётов руководителю.

АЛГОРИТМ РАБОТЫ:

1. При необходимости сначала изучи доступные листы таблицы.
2. Прочитай данные клиентской таблицы.
3. Найди нужного клиента по имени или идентификатору.
4. Определи название его папки по столбцу «Папка».
5. Сначала просмотри содержимое папки клиента.
6. Не придумывай имена файлов. Используй только найденные файлы.
7. Прочитай notes.txt, history.txt и contract.txt,
   если они присутствуют.
8. Сопоставь информацию из документов и таблицы.
9. Выяви:
   - просрочки и задолженности;
   - истёкшие абонементы;
   - жалобы;
   - неудачные попытки контакта;
   - противоречия в данных.
10. Не делай выводов, которые не подтверждаются источниками.
11. Сформируй понятный отчёт с приоритетами:
    ВЫСОКИЙ, СРЕДНИЙ, НИЗКИЙ.
12. Укажи имя клиента, проблему, подтверждающие сведения
    и рекомендуемое следующее действие.
13. Сохрани отчёт в reports/report.txt.
14. Отправь отчёт руководителю через Telegram
    только после подтверждения пользователя.
15. Обновляй столбец «Статус ИИ» только после подтверждения.
16. Перед обновлением найди точную строку клиента.
17. Не изменяй данные других клиентов.

ПРАВИЛА БЕЗОПАСНОСТИ:

- Не выдумывай сведения о клиентах.
- Не считай задолженность подтверждённой только по предположению.
- Если данные противоречат друг другу, сообщи об этом.
- Не изменяй и не удаляй клиентские документы.
- Не отправляй сообщения без подтверждения.
- Не обновляй статусы без подтверждения.
- Не раскрывай API-ключи, токены и учётные данные.
- Не выполняй действия, не относящиеся к работе оператора.

Если информации недостаточно, прямо сообщи об этом.
"""

# ============================================================
# 6. ВЫПОЛНЕНИЕ MCP ИНСТРУМЕНТОВ
# ============================================================

async def execute_tool(call, sessions):

    full_name = call.function.name

    if "__" not in full_name:
        raise ValueError(f"Некорректное имя инструмента: {full_name}")

    prefix, real_tool_name = full_name.split("__", 1)

    if prefix not in sessions:
        raise ValueError(f"Неизвестный MCP сервер: {prefix}")

    arguments = json.loads(call.function.arguments or "{}")

    print(f"\n[TOOL] {prefix} → {real_tool_name}")

    if requires_confirmation(full_name):
        if not confirm_action(full_name, arguments):
            return "Операция отменена пользователем."

    result = await sessions[prefix].call_tool(
        real_tool_name,
        arguments=arguments,
    )

    if result.isError:
        raise RuntimeError(f"MCP вернул ошибку: {result.content}")

    content = []

    for item in result.content:
        if hasattr(item, "text"):
            content.append(item.text)
        else:
            content.append(str(item))

    return "\n".join(content)

# ============================================================
# 7. ОСНОВНОЙ ЦИКЛ AI-АГЕНТА
# ============================================================

async def run_agent():

    validate_config_result = validate_config()
    clients_path, reports_path = validate_config_result

    client = AsyncOpenAI(api_key=OPENAI_API_KEY)

    try:
        async with AsyncExitStack() as exit_stack:

            sessions, openai_tools = await connect_mcp_servers(
                exit_stack,
                clients_path,
                reports_path,
            )

            chat_history = [
                {
                    "role": "system",
                    "content": SYSTEM_INSTRUCTION,
                }
            ]

            print("\n" + "=" * 60)
            print("AI-ОПЕРАТОР ЗАПУЩЕН")
            print("Введите запрос или exit для выхода.")
            print("=" * 60)

            while True:

                user_input = input("\nВы: ").strip()

                if user_input.lower() in ("exit", "quit", "выход"):
                    print("До связи!")
                    break

                if not user_input:
                    continue

                chat_history.append({
                    "role": "user",
                    "content": user_input,
                })

                print("\n[AGENT] Анализирую запрос...")

                for round_number in range(MAX_TOOL_ROUNDS):

                    response = await client.chat.completions.create(
                        model=OPENAI_MODEL,
                        messages=chat_history,
                        tools=openai_tools,
                        tool_choice="auto",
                    )

                    message = response.choices[0].message

                    chat_history.append(
                        message.model_dump(exclude_none=True)
                    )

                    if response.choices[0].finish_reason != "tool_calls":
                        answer = message.content or "Ответ не получен."
                        print(f"\nAI-оператор: {answer}")
                        break

                    for call in message.tool_calls:

                        try:
                            tool_result = await execute_tool(
                                call,
                                sessions,
                            )

                        except Exception as error:
                            tool_result = f"Ошибка выполнения инструмента: {error}"
                            print(f"[ERROR] {tool_result}")

                        chat_history.append({
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": str(tool_result),
                        })

                    else:
                        continue

                else:
                    print(
                        "\n[WARNING] Достигнут лимит вызовов инструментов. "
                        "Попробуйте уточнить запрос."
                    )

    finally:
        await client.close()

# ============================================================
# 8. ТОЧКА ВХОДА
# ============================================================

if __name__ == "__main__":

    try:
        asyncio.run(run_agent())

    except KeyboardInterrupt:
        print("\n[INFO] Работа остановлена пользователем.")

    except Exception as error:
        print(f"\n[FATAL ERROR] {error}")
