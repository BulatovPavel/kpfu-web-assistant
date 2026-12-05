# Этап 7: индексация и гибридный поиск

На этом этапе используются уже заполненные строки `knowledge_base`. Сбор
страниц и подготовка набора оценки в этап не входят. Поиск возвращает ID,
текст чанка и оценку; URL источника не хранится и не возвращается.

## Компоненты

- `BM25Index` — лексический индекс в памяти текущего процесса.
- `VectorIndex` — dense-векторы чанков в постоянной коллекции Qdrant.
- `HybridRetriever` — объединение двух ранжирований через RRF.
- `index_knowledge_base` — загрузка строк из БД в оба индекса.

Повторная индексация делает upsert по ID строки и удаляет из Qdrant ID,
которых больше нет в таблице. Коллекция не удаляется. Если пустая база
неожиданно попала в индексатор, он завершится с ошибкой, а не очистит индекс.

## Локальный запуск

1. Запустить PostgreSQL (если он используется) и Qdrant:

   ```powershell
   docker compose -f infrastructure/docker-compose.yml up -d db qdrant
   ```

2. Убедиться, что `DATABASE_URL` указывает на заполненную базу, а
   `QDRANT_HOST=localhost` и `QDRANT_COLLECTION_NAME=kpfu_knowledge_chunks`
   заданы в локальном `.env`.

3. Построить индексы:

   ```powershell
   venv\Scripts\python.exe scripts\index_knowledge_base.py
   ```

   Альтернатива в активированной виртуальной среде:

   ```powershell
   python scripts/index_knowledge_base.py
   ```

Qdrant сохраняет векторы в Docker volume `kpfu_qdrant_data`. BM25 создаётся
в памяти и живёт только в процессе, который его построил; API должен
создавать/загружать BM25 в своём lifespan при последующей интеграции.

## Проверки

```powershell
pytest tests/unit/test_bm25_index.py tests/unit/test_vector_index.py tests/unit/test_hybrid_retriever.py
```

Unit-тесты подменяют Qdrant и embedding-модель, поэтому не требуют запущенного
Qdrant и скачивания embedding-модели. Проверочный eval JSONL остаётся отдельным
набором: его можно использовать для измерения retrieval после интеграции
метрик.
