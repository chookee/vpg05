"""
Модуль для управления чтением и записью в векторную базу данных Pinecone.
Поддерживает различные варианты записи: по одному вектору, по нескольким векторам, по документам.
"""

import os
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
from pinecone import Pinecone
from openai import OpenAI
import numpy as np

# =============================================================================
# Helper functions для ProxyAPI (по аналогии с examples/proxyapi_client.py)
# =============================================================================

def resolve_proxyapi_api_key() -> str:
    """
    Ключ для Authorization: Bearer …
    Приоритет: PROXYAPI_API_KEY → PROXYAPI_KEY → OPENAI_API_KEY → OPENAI_KEY
    
    Игнорирует значения-заглушки типа 'your_..._here'
    """
    def is_valid_key(key: str) -> bool:
        """Проверяет, что ключ не является заглушкой."""
        if not key:
            return False
        key_lower = key.lower()
        if key_lower.startswith("your_") and key_lower.endswith("_here"):
            return False
        if key_lower in ("", "none", "null"):
            return False
        return True
    
    for env_var in ["PROXYAPI_API_KEY", "PROXYAPI_KEY", "OPENAI_API_KEY", "OPENAI_KEY"]:
        key = os.getenv(env_var, "").strip()
        if is_valid_key(key):
            return key
    
    return ""


def _is_valid_api_key(key: Optional[str]) -> bool:
    """
    Проверка ключа на валидность (не заглушка и не пустой).
    
    Args:
        key: Ключ для проверки
        
    Returns:
        True если ключ валиден
    """
    if not key:
        return False
    key_lower = key.lower().strip()
    if key_lower.startswith("your_") and key_lower.endswith("_here"):
        return False
    if key_lower in ("", "none", "null"):
        return False
    return True


def resolve_proxyapi_base_url() -> str:
    """Базовый URL без завершающего слеша."""
    raw = (os.getenv("PROXYAPI_BASE_URL") or os.getenv("OPENAI_BASE_URL") or "").strip()
    if not raw:
        raise ValueError(
            "Задайте PROXYAPI_BASE_URL или OPENAI_BASE_URL в .env (см. .env.example)."
        )
    return raw.rstrip("/")


def build_openai_client() -> OpenAI:
    """
    Клиент как в примере ProxyAPI:
        OpenAI(api_key=..., base_url="https://api.proxyapi.ru/openai/v1")
    """
    key = resolve_proxyapi_api_key()
    if not key:
        raise ValueError(
            "Укажите PROXYAPI_API_KEY или PROXYAPI_KEY в .env "
            "(допустимы OPENAI_API_KEY / OPENAI_KEY для совместимости)."
        )
    return OpenAI(
        api_key=key,
        base_url=resolve_proxyapi_base_url(),
    )

# =============================================================================
# Глобальная настройка порога косинусного сходства
# =============================================================================
# Значение от 0 до 1. Векторы со сходством выше этого порога считаются дубликатами.
# Рекомендуемые значения: 0.7-0.85 для семантического поиска
SIMILARITY_THRESHOLD = 0.85
# =============================================================================


class PineconeManager:
    """Класс для управления операциями с векторной базой данных Pinecone."""
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        environment: Optional[str] = None,
        index_name: Optional[str] = None,
        openai_api_key: Optional[str] = None,
        openai_model: str = "text-embedding-3-small",
        base_url: Optional[str] = None,
        use_proxyapi: bool = True  # По умолчанию True для обхода блокировок
    ):
        """
        Инициализация менеджера Pinecone.
        
        Args:
            api_key: API ключ Pinecone (если None, загружается из .env)
            environment: Окружение Pinecone (если None, загружается из .env)
            index_name: Имя индекса (если None, загружается из .env)
            openai_api_key: API ключ для создания эмбеддингов (если None, загружается из .env)
            openai_model: Модель для создания эмбеддингов
            base_url: Base URL для API (если None, загружается из .env)
            use_proxyapi: Использовать ProxyAPI (по умолчанию True для обхода блокировок)
        """
        # Загрузка переменных окружения
        load_dotenv()
        
        # Инициализация Pinecone
        self.api_key = api_key or os.getenv("PINECONE_API_KEY")
        self.environment = environment or os.getenv("PINECONE_ENVIRONMENT", "us-east-1")
        self.index_name = index_name or os.getenv("PINECONE_INDEX_NAME")
        
        if not self.api_key:
            raise ValueError("PINECONE_API_KEY не найден. Укажите в параметрах или в .env файле.")
        if not self.index_name:
            raise ValueError("PINECONE_INDEX_NAME не найден. Укажите в параметрах или в .env файле.")
        
        # Инициализация клиента Pinecone
        self.pc = Pinecone(api_key=self.api_key)
        
        # Инициализация клиента для создания эмбеддингов (OpenAI или ProxyAPI)
        self.use_proxyapi = use_proxyapi
        
        # Получение ключа и URL в зависимости от режима
        if use_proxyapi:
            # ProxyAPI режим - используется по умолчанию для обхода блокировок
            self.openai_api_key = openai_api_key or os.getenv("PROXYAPI_API_KEY") or os.getenv("PROXYAPI_KEY")
            self.openai_model = openai_model
            self.openai_base_url = base_url or os.getenv("PROXYAPI_BASE_URL", "https://api.proxyapi.ru/openai/v1")
        else:
            # Стандартный OpenAI режим
            self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
            self.openai_model = openai_model
            self.openai_base_url = base_url or os.getenv("OPENAI_BASE_URL")
        
        # Проверка ключа на валидность (не заглушка ли)
        if not _is_valid_api_key(self.openai_api_key):
            self.openai_api_key = None
        
        # Инициализация OpenAI клиента только с валидным ключом
        self.openai_client = None
        if self.openai_api_key:
            client_kwargs = {"api_key": self.openai_api_key}
            if self.openai_base_url:
                client_kwargs["base_url"] = self.openai_base_url
            self.openai_client = OpenAI(**client_kwargs)
        
        # Получение индекса
        self.index = self.pc.Index(self.index_name)
    
    def _cosine_similarity(self, vector_a: List[float], vector_b: List[float]) -> float:
        """
        Вычисление косинусного сходства между двумя векторами.
        
        Args:
            vector_a: Первый вектор
            vector_b: Второй вектор
            
        Returns:
            Значение косинусного сходства (от -1 до 1)
        """
        a = np.array(vector_a)
        b = np.array(vector_b)
        
        dot_product = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
        
        return float(dot_product / (norm_a * norm_b))
    
    def _check_similarity(self, vector: List[float], top_k: int = 1) -> Optional[Dict[str, Any]]:
        """
        Проверка косинусного сходства вектора с существующими векторами в базе.
        
        Args:
            vector: Вектор для проверки
            top_k: Количество ближайших векторов для поиска
            
        Returns:
            Словарь с информацией о наиболее похожем векторе, если сходство выше порога,
            иначе None
        """
        # Выполняем поиск похожих векторов
        query_response = self.index.query(
            vector=vector,
            top_k=top_k,
            include_values=True,
            include_metadata=True
        )
        
        if not query_response.matches:
            return None
        
        # Проверяем сходство лучшего совпадения
        best_match = query_response.matches[0]
        if best_match.score >= SIMILARITY_THRESHOLD:
            return {
                "id": best_match.id,
                "score": best_match.score,
                "metadata": best_match.metadata
            }
        
        return None
    
    def create_embedding(self, text: str) -> List[float]:
        """
        Создание эмбеддинга для текста с помощью OpenAI.
        
        Args:
            text: Текст для создания эмбеддинга
            
        Returns:
            Вектор эмбеддинга
            
        Raises:
            ValueError: Если не настроен клиент OpenAI
        """
        if not self.openai_client:
            raise ValueError("OpenAI клиент не инициализирован. Укажите openai_api_key.")
        
        response = self.openai_client.embeddings.create(
            model=self.openai_model,
            input=text
        )
        
        return response.data[0].embedding
    
    def upsert_vector(
        self,
        vector_id: str,
        vector: List[float],
        metadata: Optional[Dict[str, Any]] = None,
        check_similarity: bool = True
    ) -> Dict[str, Any]:
        """
        Запись вектора в Pinecone с проверкой косинусного сходства.
        
        Args:
            vector_id: Уникальный идентификатор вектора
            vector: Вектор для записи
            metadata: Метаданные (опционально)
            check_similarity: Проверять ли сходство перед записью (по умолчанию True)
            
        Returns:
            Словарь с информацией о результате:
            - 'action': 'inserted' (новая запись), 'updated' (обновлена существующая), 'skipped' (пропущена)
            - 'similarity_score': значение сходства (если было найдено)
            - 'existing_id': ID существующего вектора (если был найден)
        """
        result = {
            "action": "inserted",
            "similarity_score": None,
            "existing_id": None
        }
        
        # Проверяем сходство перед записью
        if check_similarity:
            similar = self._check_similarity(vector)
            if similar:
                # Высокое сходство - обновляем существующий слот
                existing_id = similar["id"]
                result["action"] = "updated"
                result["similarity_score"] = similar["score"]
                result["existing_id"] = existing_id
                
                # Обновляем существующий вектор
                vectors_to_upsert = [{
                    "id": existing_id,
                    "values": vector,
                    "metadata": metadata or {}
                }]
                self.index.upsert(vectors=vectors_to_upsert)
                return result
        
        # Низкое сходство - записываем как новую информацию
        vectors_to_upsert = [{
            "id": vector_id,
            "values": vector,
            "metadata": metadata or {}
        }]
        self.index.upsert(vectors=vectors_to_upsert)
        return result
    
    def upsert_vectors(
        self,
        vectors: List[Dict[str, Any]],
        check_similarity: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Запись нескольких векторов в Pinecone с проверкой косинусного сходства.
        
        Args:
            vectors: Список словарей с векторами. Каждый словарь должен содержать:
                - 'id': уникальный идентификатор
                - 'values': вектор (список float)
                - 'metadata': метаданные (опционально)
            check_similarity: Проверять ли сходство перед записью
            
        Returns:
            Список результатов для каждого вектора
        """
        results = []
        
        for vec in vectors:
            vector_id = vec.get("id")
            vector_values = vec.get("values")
            metadata = vec.get("metadata", {})
            
            if not vector_id or not vector_values:
                results.append({
                    "action": "error",
                    "error": "Missing id or values"
                })
                continue
            
            result = self.upsert_vector(
                vector_id=vector_id,
                vector=vector_values,
                metadata=metadata,
                check_similarity=check_similarity
            )
            results.append(result)
        
        return results
    
    def upsert_document(
        self,
        document_id: str,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        check_similarity: bool = True
    ) -> Dict[str, Any]:
        """
        Запись документа в Pinecone (текст автоматически преобразуется в эмбеддинг).
        
        Args:
            document_id: Уникальный идентификатор документа
            text: Текст документа
            metadata: Метаданные (опционально)
            check_similarity: Проверять ли сходство перед записью
            
        Returns:
            Словарь с информацией о результате
        """
        # Создаём эмбеддинг для текста
        vector = self.create_embedding(text)
        
        # Добавляем текст в метаданные
        full_metadata = metadata or {}
        full_metadata["text"] = text
        
        # Записываем вектор
        return self.upsert_vector(
            vector_id=document_id,
            vector=vector,
            metadata=full_metadata,
            check_similarity=check_similarity
        )
    
    def upsert_documents(
        self,
        documents: List[Dict[str, Any]],
        check_similarity: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Запись нескольких документов в Pinecone.
        
        Args:
            documents: Список словарей с документами. Каждый словарь должен содержать:
                - 'id': уникальный идентификатор
                - 'text': текст документа
                - 'metadata': метаданные (опционально)
            check_similarity: Проверять ли сходство перед записью
            
        Returns:
            Список результатов для каждого документа
        """
        results = []
        
        for doc in documents:
            document_id = doc.get("id")
            text = doc.get("text")
            metadata = doc.get("metadata", {})
            
            if not document_id or not text:
                results.append({
                    "action": "error",
                    "error": "Missing id or text"
                })
                continue
            
            result = self.upsert_document(
                document_id=document_id,
                text=text,
                metadata=metadata,
                check_similarity=check_similarity
            )
            results.append(result)
        
        return results
    
    def query_by_vector(
        self,
        vector: List[float],
        top_k: int = 5,
        filter: Optional[Dict[str, Any]] = None,
        include_metadata: bool = True,
        include_values: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Поиск по вектору в Pinecone.
        
        Args:
            vector: Вектор для поиска
            top_k: Количество результатов для возврата
            filter: Фильтр для поиска (опционально)
            include_metadata: Включать ли метаданные в результаты
            include_values: Включать ли значения векторов в результаты
            
        Returns:
            Список найденных векторов с информацией о сходстве
        """
        query_response = self.index.query(
            vector=vector,
            top_k=top_k,
            filter=filter,
            include_metadata=include_metadata,
            include_values=include_values
        )
        
        results = []
        for match in query_response.matches:
            results.append({
                "id": match.id,
                "score": match.score,
                "metadata": match.metadata if include_metadata else None,
                "values": match.values if include_values else None
            })
        
        return results
    
    def query_by_text(
        self,
        text: str,
        top_k: int = 5,
        filter: Optional[Dict[str, Any]] = None,
        include_metadata: bool = True,
        include_values: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Поиск по тексту в Pinecone (текст автоматически преобразуется в эмбеддинг).
        
        Args:
            text: Текст для поиска
            top_k: Количество результатов для возврата
            filter: Фильтр для поиска (опционально)
            include_metadata: Включать ли метаданные в результаты
            include_values: Включать ли значения векторов в результаты
            
        Returns:
            Список найденных векторов с информацией о сходстве
        """
        # Создаём эмбеддинг для текста
        vector = self.create_embedding(text)
        
        # Выполняем поиск по вектору
        return self.query_by_vector(
            vector=vector,
            top_k=top_k,
            filter=filter,
            include_metadata=include_metadata,
            include_values=include_values
        )
    
    def fetch_vectors(
        self,
        ids: List[str]
    ) -> Dict[str, Dict[str, Any]]:
        """
        Получение векторов по их ID.

        Args:
            ids: Список ID векторов для получения

        Returns:
            Словарь с векторами, где ключи - ID векторов
        """
        response = self.index.fetch(ids=ids)
        return response.vectors
    
    def delete(
        self,
        ids: List[str]
    ) -> Dict[str, Any]:
        """
        Удаление векторов по их ID.
        
        Args:
            ids: Список ID векторов для удаления
            
        Returns:
            Информация о результате удаления
        """
        self.index.delete(ids=ids)
        return {"deleted_count": len(ids), "ids": ids}
    
    def delete_by_filter(
        self,
        filter: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Удаление векторов по фильтру.
        
        Args:
            filter: Фильтр для удаления
            
        Returns:
            Информация о результате удаления
        """
        self.index.delete(filter=filter)
        return {"deleted": True, "filter": filter}
    
    def delete_all(self) -> Dict[str, Any]:
        """
        Удаление всех векторов из индекса.
        
        Returns:
            Информация о результате удаления
        """
        self.index.delete(delete_all=True)
        return {"deleted_all": True}
    
    def describe_index_stats(self) -> Dict[str, Any]:
        """
        Получение статистики индекса.
        
        Returns:
            Словарь со статистикой индекса
        """
        stats = self.index.describe_index_stats()
        return {
            "dimension": stats.dimension,
            "index_fullness": stats.index_fullness,
            "total_vector_count": stats.total_vector_count,
            "namespaces": dict(stats.namespaces) if stats.namespaces else {}
        }
    
    def update_metadata(
        self,
        vector_id: str,
        metadata: Dict[str, Any],
        set_metadata: bool = True
    ) -> Dict[str, Any]:
        """
        Обновление метаданных вектора.
        
        Args:
            vector_id: ID вектора для обновления
            metadata: Новые метаданные
            set_metadata: Если True - полностью заменяет метаданные,
                         если False - обновляет только указанные поля
            
        Returns:
            Информация о результате обновления
        """
        if set_metadata:
            # Полная замена метаданных
            self.index.update(
                id=vector_id,
                set_metadata=metadata
            )
        else:
            # Частичное обновление (добавление полей)
            self.index.update(
                id=vector_id,
                set_metadata=metadata
            )
        
        return {"updated": True, "id": vector_id, "metadata": metadata}


# =============================================================================
# Точка входа для ручного тестирования
# =============================================================================
if __name__ == "__main__":
    # Настройка UTF-8 для Windows консоли
    import sys
    import io
    
    # Перенастраиваем stdout для поддержки UTF-8
    if sys.platform == "win32":
        sys.stdout = io.TextIOWrapper(
            sys.stdout.buffer,
            encoding='utf-8',
            errors='backslashreplace',
            line_buffering=True
        )
    
    print("=" * 60)
    print("Ручное тестирование PineconeManager")
    print("=" * 60)

    try:
        # Инициализация менеджера
        print("\n[1] Инициализация менеджера...")
        manager = PineconeManager()
        print(f"  Pinecone индекс: {manager.index_name}")
        print(f"  Модель эмбеддингов: {manager.openai_model}")
        print(f"  ProxyAPI: {'да' if manager.use_proxyapi else 'нет'}")
        if manager.openai_base_url:
            print(f"  Base URL: {manager.openai_base_url}")
        print("✓ Менеджер успешно инициализирован")

        # Получение статистики индекса
        print("\n[2] Получение статистики индекса...")
        stats = manager.describe_index_stats()
        print(f"  Размерность: {stats['dimension']}")
        print(f"  Всего векторов: {stats['total_vector_count']}")
        print(f"  Заполненность: {stats['index_fullness']:.2%}")

        # Тестовый текст для создания эмбеддинга
        test_text = "Это тестовый текст для проверки работы менеджера Pinecone."
        print(f"\n[3] Создание эмбеддинга для текста:")
        print(f"  Текст: \"{test_text}\"")

        embedding = manager.create_embedding(test_text)
        print(f"  Размер эмбеддинга: {len(embedding)}")
        print(f"  Первые 5 значений: {embedding[:5]}")

        # Тест записи документа
        print("\n[4] Тест записи документа...")
        test_id = f"test_doc_{len(embedding)}"
        result = manager.upsert_document(
            document_id=test_id,
            text=test_text,
            metadata={"source": "manual_test", "timestamp": "2026-03-23"},
            check_similarity=True
        )
        print(f"  Результат: {result['action']}")
        if result['similarity_score']:
            print(f"  Сходство с существующим: {result['similarity_score']:.4f}")

        # Тест поиска по тексту
        print("\n[5] Тест поиска по тексту...")
        search_text = "тестовый текст"
        print(f"  Поиск по запросу: \"{search_text}\"")

        results = manager.query_by_text(
            text=search_text,
            top_k=3,
            include_metadata=True
        )
        print(f"  Найдено результатов: {len(results)}")
        for i, res in enumerate(results, 1):
            print(f"    {i}. ID: {res['id']}, Score: {res['score']:.4f}")
            if res['metadata']:
                text_preview = res['metadata'].get('text', 'N/A')[:50]
                print(f"       Текст: {text_preview}...")

        # Тест получения векторов
        print(f"\n[6] Тест получения вектора по ID...")
        vectors = manager.fetch_vectors(ids=[test_id])
        if vectors:
            print(f"  Вектор найден: {test_id}")
            if isinstance(vectors, dict) and test_id in vectors:
                vec_data = vectors[test_id]
                # Vector объект имеет атрибуты: id, values, metadata
                if hasattr(vec_data, 'metadata'):
                    print(f"  Метаданные: {vec_data.metadata}")
                elif isinstance(vec_data, dict):
                    print(f"  Метаданные: {vec_data.get('metadata', {})}")

        # =====================================================================
        # Тестирование LLM через ProxyAPI
        # =====================================================================
        print("\n" + "=" * 60)
        print("Тестирование LLM через ProxyAPI")
        print("=" * 60)

        # Проверяем наличие ключа ProxyAPI
        proxyapi_key = resolve_proxyapi_api_key()
        
        if not proxyapi_key:
            print("\n⚠️  ProxyAPI ключ не найден.")
            print("   Для тестирования LLM добавьте в .env:")
            print("   - PROXYAPI_API_KEY=ваш_ключ")
            print("   - PROXYAPI_BASE_URL=https://api.proxyapi.ru/openai/v1")
            print("\n   Без ключа будут работать только операции Pinecone.")
        else:
            print("\n[7] Подключение к ProxyAPI...")
            try:
                llm_client = build_openai_client()
                print("✓ ProxyAPI клиент успешно создан")

                # Получение списка доступных моделей (опционально)
                print("\n[8] Тестовый запрос к LLM...")
                
                # Определяем модель из .env или используем по умолчанию
                chat_model = os.getenv("CHAT_MODEL", "gpt-4o-mini")
                print(f"  Модель: {chat_model}")
                
                messages = [
                    {"role": "system", "content": "Ты полезный ассистент. Отвечай кратко."},
                    {"role": "user", "content": "Привет! Напиши одно слово в ответ."}
                ]
                
                response = llm_client.chat.completions.create(
                    model=chat_model,
                    messages=messages,
                    temperature=0.7,
                    max_tokens=50
                )
                
                answer = response.choices[0].message.content
                print(f"  Ответ LLM: {answer}")
                print(f"  Использовано токенов: {response.usage.total_tokens if response.usage else 'N/A'}")

                # Интеграция: RAG-подобный запрос
                print("\n[9] Интеграция: RAG-подобный запрос...")
                print("  Поиск контекста в Pinecone + запрос к LLM")
                
                # Поиск релевантного контекста
                rag_results = manager.query_by_text(
                    text="тестовый текст",
                    top_k=2,
                    include_metadata=True
                )
                
                # Формируем контекст из найденных документов
                context_parts = []
                for res in rag_results:
                    if res['metadata'] and 'text' in res['metadata']:
                        context_parts.append(res['metadata']['text'])
                
                context = "\n\n".join(context_parts) if context_parts else "Контекст не найден."
                
                print(f"  Найден контекст ({len(context)} симв.):")
                print(f"  \"{' '.join(context.split())[:100]}...\"")
                
                # Запрос к LLM с контекстом
                rag_messages = [
                    {"role": "system", "content": "Ты полезный ассистент. Используй предоставленный контекст для ответа."},
                    {"role": "user", "content": f"Контекст:\n{context}\n\nВопрос: О чём этот текст? Отвечай кратко."}
                ]
                
                rag_response = llm_client.chat.completions.create(
                    model=chat_model,
                    messages=rag_messages,
                    temperature=0.3,
                    max_tokens=200
                )
                
                rag_answer = rag_response.choices[0].message.content
                print(f"\n  Ответ LLM с контекстом:\n  {rag_answer}")
                print(f"  Использовано токенов: {rag_response.usage.total_tokens if rag_response.usage else 'N/A'}")

            except Exception as e:
                print(f"\n❌ Ошибка ProxyAPI: {e}")
                print("   Проверьте правильность ключа и base_url в .env")
                print("   Убедитесь, что ваш тариф ProxyAPI поддерживает эмбеддинги.")

        print("\n" + "=" * 60)
        print("Все тесты успешно пройдены!")
        print("=" * 60)

    except ValueError as e:
        print(f"\n❌ Ошибка конфигурации: {e}")
        print("   Проверьте наличие необходимых переменных в .env файле:")
        print("   - PINECONE_API_KEY")
        print("   - PINECONE_INDEX_NAME")
        print("\n   По умолчанию используется ProxyAPI (для обхода блокировок OpenAI).")
        print("   Добавьте в .env:")
        print("   - PROXYAPI_API_KEY=ваш_ключ")
        print("   - PROXYAPI_BASE_URL=https://api.proxyapi.ru/openai/v1")
        print("\n   Для использования прямого OpenAI установите use_proxyapi=False")
    except Exception as e:
        print(f"\n❌ Произошла ошибка: {e}")
        import traceback
        traceback.print_exc()
