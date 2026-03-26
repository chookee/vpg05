# Pinecone Manager

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Модуль для управления чтением и записью в векторную базу данных **Pinecone**. Поддерживает создание эмбеддингов через **OpenAI** или **ProxyAPI**, автоматическую проверку на дубликаты по косинусному сходству и различные стратегии записи/поиска.

---

## 🚀 Возможности

- ✅ **Создание эмбеддингов** — через OpenAI или ProxyAPI (proxyapi.ru)
- ✅ **Запись векторов** — по одному или пакетно, с метаданными
- ✅ **Запись документов** — текст автоматически преобразуется в эмбеддинг
- ✅ **Поиск** — по вектору или по тексту
- ✅ **Проверка на дубликаты** — косинусное сходство перед записью
- ✅ **Удаление** — по ID, по фильтру или все векторы
- ✅ **Обновление метаданных** — частичное или полное
- ✅ **Статистика индекса** — размерность, количество векторов, заполненность
- ✅ **Гибкая конфигурация** — через параметры или `.env` файл

---

## 📦 Установка

```bash
# Клонируйте репозиторий или скачайте файл pinecone_manager.py
git clone <repository-url>
cd project

# Установите зависимости
pip install -r requirements.txt
```

### Зависимости

| Пакет | Версия | Назначение |
|-------|--------|------------|
| `pinecone` | >=5.0.0 | Клиент Pinecone |
| `openai` | >=1.0.0 | OpenAI SDK для эмбеддингов |
| `python-dotenv` | >=1.0.0 | Загрузка `.env` файлов |
| `numpy` | >=1.24.0 | Вычисление косинусного сходства |

---

## ⚙️ Настройка

### 1. Создайте файл `.env`

Скопируйте `.env.example` и заполните значения:

```bash
cp .env.example .env
```

### 2. Заполните переменные окружения

```env
# Pinecone
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_INDEX_NAME=your_index_name_here
PINECONE_ENVIRONMENT=us-east-1

# OpenAI (стандартный режим)
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=text-embedding-3-small

# ProxyAPI (альтернативный режим)
PROXYAPI_API_KEY=your_proxyapi_key_here
PROXYAPI_BASE_URL=https://api.proxyapi.ru/openai/v1

# Порог сходства (0.0 - 1.0)
SIMILARITY_THRESHOLD=0.85
```

---

## 📖 Использование

### Базовый пример

```python
from pinecone_manager import PineconeManager

# Инициализация (переменные берутся из .env)
manager = PineconeManager()

# Создание эмбеддинга
embedding = manager.create_embedding("Привет, мир!")
print(f"Размер вектора: {len(embedding)}")

# Запись документа (текст → эмбеддинг → запись)
result = manager.upsert_document(
    document_id="doc_001",
    text="Это мой первый документ",
    metadata={"source": "test", "category": "example"}
)
print(f"Действие: {result['action']}")

# Поиск по тексту
results = manager.query_by_text(
    text="первый документ",
    top_k=3,
    include_metadata=True
)
for res in results:
    print(f"ID: {res['id']}, Score: {res['score']:.4f}")
```

### Использование с ProxyAPI

```python
manager = PineconeManager(
    use_proxyapi=True,
    openai_model="text-embedding-3-small"
)
```

### Передача параметров напрямую

```python
manager = PineconeManager(
    api_key="pc_...",
    index_name="my-index",
    openai_api_key="sk-...",
    base_url="https://api.openai.com/v1"
)
```

---

## 📚 API Reference

### Инициализация

```python
PineconeManager(
    api_key: Optional[str] = None,
    environment: Optional[str] = None,
    index_name: Optional[str] = None,
    openai_api_key: Optional[str] = None,
    openai_model: str = "text-embedding-3-small",
    base_url: Optional[str] = None,
    use_proxyapi: bool = False
)
```

| Параметр | Описание | По умолчанию |
|----------|----------|--------------|
| `api_key` | API ключ Pinecone | из `.env` |
| `environment` | Окружение Pinecone | `"us-east-1"` |
| `index_name` | Имя индекса Pinecone | из `.env` |
| `openai_api_key` | API ключ для эмбеддингов | из `.env` |
| `openai_model` | Модель для эмбеддингов | `"text-embedding-3-small"` |
| `base_url` | Base URL API | из `.env` |
| `use_proxyapi` | Использовать ProxyAPI | `False` |

---

### Методы

#### `create_embedding(text: str) -> List[float]`

Создаёт эмбеддинг для текста.

```python
embedding = manager.create_embedding("Текст для векторизации")
```

---

#### `upsert_vector(vector_id, vector, metadata=None, check_similarity=True)`

Записывает вектор с проверкой на дубликат.

```python
result = manager.upsert_vector(
    vector_id="vec_001",
    vector=[0.1, 0.2, ...],
    metadata={"source": "manual"},
    check_similarity=True
)
# result = {
#     "action": "inserted" | "updated" | "skipped",
#     "similarity_score": 0.92,
#     "existing_id": "vec_000"
# }
```

---

#### `upsert_vectors(vectors, check_similarity=True)`

Записывает несколько векторов.

```python
vectors = [
    {"id": "vec_001", "values": [0.1, ...], "metadata": {}},
    {"id": "vec_002", "values": [0.2, ...], "metadata": {}}
]
results = manager.upsert_vectors(vectors)
```

---

#### `upsert_document(document_id, text, metadata=None, check_similarity=True)`

Записывает документ (текст → эмбеддинг).

```python
result = manager.upsert_document(
    document_id="doc_001",
    text="Текст документа",
    metadata={"category": "news"}
)
```

---

#### `upsert_documents(documents, check_similarity=True)`

Записывает несколько документов.

```python
documents = [
    {"id": "doc_001", "text": "Текст 1", "metadata": {}},
    {"id": "doc_002", "text": "Текст 2", "metadata": {}}
]
results = manager.upsert_documents(documents)
```

---

#### `query_by_vector(vector, top_k=5, filter=None, include_metadata=True, include_values=False)`

Поиск по вектору.

```python
results = manager.query_by_vector(
    vector=[0.1, 0.2, ...],
    top_k=5,
    filter={"category": "news"}
)
```

---

#### `query_by_text(text, top_k=5, filter=None, include_metadata=True, include_values=False)`

Поиск по тексту.

```python
results = manager.query_by_text(
    text="поисковый запрос",
    top_k=5
)
```

---

#### `fetch_vectors(ids, include_metadata=True, include_values=True)`

Получение векторов по ID.

```python
vectors = manager.fetch_vectors(
    ids=["vec_001", "vec_002"],
    include_metadata=True,
    include_values=False
)
```

---

#### `delete(ids)`

Удаление векторов по ID.

```python
manager.delete(ids=["vec_001", "vec_002"])
```

---

#### `delete_by_filter(filter)`

Удаление по фильтру.

```python
manager.delete_by_filter(filter={"category": "spam"})
```

---

#### `delete_all()`

Удаление всех векторов.

```python
manager.delete_all()
```

---

#### `describe_index_stats()`

Получение статистики индекса.

```python
stats = manager.describe_index_stats()
# {
#     "dimension": 1536,
#     "total_vector_count": 1000,
#     "index_fullness": 0.1,
#     "namespaces": {...}
# }
```

---

#### `update_metadata(vector_id, metadata, set_metadata=True)`

Обновление метаданных вектора.

```python
manager.update_metadata(
    vector_id="vec_001",
    metadata={"category": "updated"}
)
```

---

## 🔍 Проверка на дубликаты

Модуль автоматически проверяет косинусное сходство нового вектора с существующими:

- **Сходство < `SIMILARITY_THRESHOLD`** → запись как новый вектор (`action: inserted`)
- **Сходство ≥ `SIMILARITY_THRESHOLD`** → обновление существующего (`action: updated`)

Порог настраивается в `.env`:

```env
SIMILARITY_THRESHOLD=0.85
```

Или в коде:

```python
import pinecone_manager
pinecone_manager.SIMILARITY_THRESHOLD = 0.75
```

---

## 🧪 Тестирование

### Автоматические тесты

Запустите встроенные тесты PineconeManager:

```bash
python pinecone_manager.py
```

Тест проверяет:
1. Подключение к Pinecone
2. Создание эмбеддинга
3. Запись документа
4. Поиск по тексту
5. Получение вектора по ID
6. LLM через ProxyAPI
7. RAG-подобный запрос

---

### Интерактивный режим

**Интерактивное тестирование** с проверкой на дубликаты в реальном времени:

```bash
python interactive_test.py
```

**Команды интерактивного режима:**

| Команда | Описание |
|---------|----------|
| `<сообщение>` | Отправить текст на проверку |
| `/stats` | Показать статистику |
| `/search <запрос>` | Поиск по базе |
| `/threshold <значение>` | Изменить порог сходства |
| `/clear` | Очистить экран |
| `/help` | Показать справку |
| `/exit` | Выход |

**Пример сессии:**

```
📝 Вы: Привет

[12:30:45] Сообщение: "Привет"
  Результат: 🆕 INSERTED (новая запись)
  → Информация сохранена как новая
  Статистика сессии: 1 вставлено, 0 обновлено из 1

📝 Вы: Привет!

[12:30:52] Сообщение: "Привет!"
  Результат: 🔄 UPDATED (обновление)
  → Сходство: 0.8962 (порог: 0.85)
  → Обновлён вектор: interactive_1_...
  → Найдено похожее сообщение, обновляем
```

---

### Тест на дубликаты

Автоматический тест проверки на дубликаты:

```bash
python test_similarity.py
```

Сценарий:
1. Первое сообщение → inserted
2. Вопрос → inserted
3. Похожее сообщение → updated
4. С отрицанием → проверка чувствительности
5. Другая тема → inserted

---

## 📁 Структура проекта

```
project/
├── pinecone_manager.py    # Основной модуль
├── interactive_test.py    # Интерактивный режим тестирования
├── test_similarity.py     # Автоматический тест на дубликаты
├── requirements.txt       # Зависимости
├── .env.example          # Пример конфигурации
├── README.md             # Документация
└── examples/             # Примеры использования
    ├── PROXYAPI_CLIENT.md
    └── .env.example
```

---

## 🔐 Безопасность

- **Не храните ключи в коде** — используйте `.env` файл
- **Добавьте `.env` в `.gitignore`**:

```gitignore
.env
__pycache__/
*.pyc
```

---

## 📝 Лицензия

MIT License — см. [LICENSE](LICENSE) файл.

---

## 🤝 Вклад

1. Fork репозиторий
2. Создайте ветку (`git checkout -b feature/amazing-feature`)
3. Commit изменения (`git commit -m 'Add amazing feature'`)
4. Push (`git push origin feature/amazing-feature`)
5. Откройте Pull Request

---

## 📞 Контакты

Вопросы и предложения — через Issues на GitHub.

---

## 🙏 Благодарности

- [Pinecone](https://pinecone.io) — векторная база данных
- [OpenAI](https://openai.com) — модели эмбеддингов
- [ProxyAPI](https://proxyapi.ru) — прокси к LLM
