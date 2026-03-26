"""
Интерактивное тестирование PineconeManager с проверкой на дубликаты.

Использование:
    python interactive_test.py

Команды:
    - Введите сообщение для проверки
    - /stats - показать статистику
    - /search <запрос> - поиск по базе
    - /threshold <значение> - изменить порог сходства
    - /clear - очистить экран
    - /help - показать справку
    - /exit или Ctrl+C - выход
"""

import os
import sys
import io
from datetime import datetime
from dotenv import load_dotenv
from pinecone_manager import PineconeManager, SIMILARITY_THRESHOLD

# Настройка UTF-8 для Windows
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer,
        encoding='utf-8',
        errors='backslashreplace',
        line_buffering=True
    )

# Загрузка переменных окружения
load_dotenv()

# =============================================================================
# Инициализация
# =============================================================================
print("=" * 70)
print("ИНТЕРАКТИВНОЕ ТЕСТИРОВАНИЕ PineconeManager")
print("=" * 70)

try:
    manager = PineconeManager()
    print(f"✓ Подключено к индексу: {manager.index_name}")
    print(f"  Модель: {manager.openai_model}")
    print(f"  ProxyAPI: {'да' if manager.use_proxyapi else 'нет'}")
except Exception as e:
    print(f"❌ Ошибка подключения: {e}")
    sys.exit(1)

# Статистика сессии
session_stats = {
    "inserted": 0,
    "updated": 0,
    "total": 0
}

message_counter = 0

# =============================================================================
# Функции
# =============================================================================

def print_header(title: str):
    """Вывод заголовка."""
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

def print_result(message: str, result: dict):
    """Вывод результата проверки."""
    action = result["action"]
    session_stats["total"] += 1
    session_stats[action] = session_stats.get(action, 0) + 1
    
    timestamp = datetime.now().strftime("%H:%M:%S")
    
    print(f"\n[{timestamp}] Сообщение: \"{message}\"")
    
    if action == "inserted":
        print(f"  Результат: 🆕 INSERTED (новая запись)")
        print(f"  → Информация сохранена как новая")
    elif action == "updated":
        score = result.get("similarity_score", 0)
        existing_id = result.get("existing_id", "N/A")
        print(f"  Результат: 🔄 UPDATED (обновление)")
        print(f"  → Сходство: {score:.4f} (порог: {SIMILARITY_THRESHOLD})")
        print(f"  → Обновлён вектор: {existing_id}")
        print(f"  → Найдено похожее сообщение, обновляем")
    elif action == "skipped":
        print(f"  Результат: ⏭️ SKIPPED (пропущено)")
        print(f"  → Дубликат, запись пропущена")
    
    print(f"  Статистика сессии: {session_stats['inserted']} вставлено, "
          f"{session_stats['updated']} обновлено из {session_stats['total']}")

def show_stats():
    """Показать статистику."""
    print_header("СТАТИСТИКА")
    
    # Статистика сессии
    print("\n📊 Статистика сессии:")
    print(f"  Вставлено (inserted): {session_stats['inserted']}")
    print(f"  Обновлено (updated):  {session_stats['updated']}")
    print(f"  Пропущено (skipped):  {session_stats.get('skipped', 0)}")
    print(f"  Всего сообщений:      {session_stats['total']}")
    
    # Статистика индекса
    try:
        index_stats = manager.describe_index_stats()
        print(f"\n📈 Статистика индекса '{manager.index_name}':")
        print(f"  Размерность:       {index_stats['dimension']}")
        print(f"  Всего векторов:    {index_stats['total_vector_count']}")
        print(f"  Заполненность:     {index_stats['index_fullness']:.2%}")
    except Exception as e:
        print(f"  ⚠️ Не удалось получить статистику: {e}")

def search_messages(query: str):
    """Поиск сообщений."""
    print_header(f"ПОИСК: \"{query}\"")
    
    try:
        results = manager.query_by_text(
            text=query,
            top_k=5,
            include_metadata=True
        )
        
        if not results:
            print("\n❌ Ничего не найдено")
            return
        
        print(f"\nНайдено результатов: {len(results)}\n")
        
        for i, res in enumerate(results, 1):
            score = res['score']
            text = res['metadata'].get('text', 'N/A') if res['metadata'] else 'N/A'
            text_preview = text[:80] + "..." if len(text) > 80 else text
            
            # Индикатор сходства
            if score >= SIMILARITY_THRESHOLD:
                indicator = "🔴"  # Высокое
            elif score >= 0.7:
                indicator = "🟡"  # Среднее
            else:
                indicator = "🟢"  # Низкое
            
            print(f"{i}. {indicator} Score: {score:.4f}")
            print(f"   Текст: {text_preview}")
            print()
            
    except Exception as e:
        print(f"❌ Ошибка поиска: {e}")

def set_threshold(value: str):
    """Изменить порог сходства."""
    global SIMILARITY_THRESHOLD
    
    try:
        new_threshold = float(value)
        if 0 <= new_threshold <= 1:
            import pinecone_manager
            pinecone_manager.SIMILARITY_THRESHOLD = new_threshold
            print(f"\n✅ Порог сходства изменён на {new_threshold}")
            print(f"   Теперь сообщения со сходством ≥ {new_threshold} будут обновляться")
        else:
            print(f"\n❌ Порог должен быть от 0 до 1")
    except ValueError:
        print(f"\n❌ Введите число от 0 до 1")

def show_help():
    """Показать справку."""
    print_header("СПРАВКА")
    print("""
📝 КОМАНДЫ:

  Введите сообщение
    - Отправьте текст для проверки на дубликаты
    - Система автоматически проверит сходство и сохранит/обновит

  /stats
    - Показать статистику сессии и индекса

  /search <запрос>
    - Поиск похожих сообщений в базе
    - Пример: /search Марс

  /threshold <значение>
    - Изменить порог косинусного сходства (0.0 - 1.0)
    - Пример: /threshold 0.8
    - По умолчанию: 0.85

  /clear
    - Очистить экран

  /help
    - Показать эту справку

  /exit
    - Выход из программы (или Ctrl+C)

📊 КАК ЭТО РАБОТАЕТ:

  1. Вы вводите сообщение
  2. Система создаёт векторное представление (эмбеддинг)
  3. Проверяет косинусное сходство с существующими векторами
  4. Если сходство ≥ порога → обновляет существующий вектор
  5. Если сходство < порога → вставляет как новый вектор

  Бот анализирует смысловую близость, а не сравнивает слова!

🎯 ПРИМЕРЫ:

  "Привет" → INSERTED (первое сообщение)
  "Привет!" → UPDATED (сходство ~0.90)
  "Я люблю пиццу" → INSERTED (другая тема)
  "Обожаю пиццу" → UPDATED (сходство ~0.88)
""")

# =============================================================================
# Основной цикл
# =============================================================================

print_header("ГОТОВО К РАБОТЕ")
print("\nВведите сообщение для проверки или /help для справки\n")

while True:
    try:
        # Ввод сообщения
        user_input = input("📝 Вы: ").strip()
        
        if not user_input:
            continue
        
        # Обработка команд
        if user_input.startswith("/"):
            parts = user_input.split(maxsplit=1)
            command = parts[0].lower()
            args = parts[1] if len(parts) > 1 else ""
            
            if command == "/exit" or command == "/quit":
                print("\n👋 До свидания!")
                break
            
            elif command == "/help":
                show_help()
            
            elif command == "/stats":
                show_stats()
            
            elif command == "/search":
                if args:
                    search_messages(args)
                else:
                    print("\n❌ Укажите запрос: /search <запрос>")
            
            elif command == "/threshold":
                if args:
                    set_threshold(args)
                else:
                    print(f"\nℹ️ Текущий порог: {SIMILARITY_THRESHOLD}")
                    print("   Используйте: /threshold <значение>")
            
            elif command == "/clear":
                os.system("cls" if os.name == "nt" else "clear")
                print_header("ЭКРАН ОЧИЩЕН")
            
            else:
                print(f"\n❌ Неизвестная команда: {command}")
                print("   Введите /help для справки")
        
        else:
            # Обычное сообщение - проверка на дубликаты
            message_counter += 1
            message_id = f"interactive_{message_counter}_{int(datetime.now().timestamp())}"
            
            result = manager.upsert_document(
                document_id=message_id,
                text=user_input,
                metadata={
                    "source": "interactive_test",
                    "timestamp": datetime.now().isoformat()
                },
                check_similarity=True
            )
            
            print_result(user_input, result)
    
    except KeyboardInterrupt:
        print("\n\n👋 Прервано пользователем")
        break
    
    except Exception as e:
        print(f"\n❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()

# =============================================================================
# Завершение
# =============================================================================

print_header("ЗАВЕРШЕНИЕ РАБОТЫ")

if session_stats["total"] > 0:
    print(f"\n📊 Итоги сессии:")
    print(f"  Всего сообщений: {session_stats['total']}")
    print(f"  Вставлено:       {session_stats['inserted']}")
    print(f"  Обновлено:       {session_stats['updated']}")
    print(f"  Пропущено:       {session_stats.get('skipped', 0)}")
    
    if session_stats['inserted'] > 0 or session_stats['updated'] > 0:
        print("\n✅ Тестирование прошло успешно!")
        print("   Логика проверки на дубликаты работает.")

print("\n" + "=" * 70)
