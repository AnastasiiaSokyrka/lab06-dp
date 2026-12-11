# Лабораторна робота №6

## Прогнозування вартості будинків Ames Housing

Програма прогнозує ціну будинку за його характеристиками з використанням машинного навчання та патернів проєктування.

## Встановлення бібліотек

```bash
python -m pip install -r requirements.txt
```

## Запуск прототипу

```bash
python main.py --prototype
```

## Навчання моделей

```bash
python main.py
```

## Перевірка збереженої моделі

```bash
python main.py --verify
```

## Запуск вебсервісу

```bash
python -m uvicorn api:app --reload
```

Документація API: http://127.0.0.1:8000/docs

## Запуск тестів

```bash
python -m pytest test_model.py -v
```

## Використані патерни

- Strategy — взаємозамінні моделі та масштабувальники.
- Factory — створення моделей і масштабувальників.
- Repository — збереження та завантаження артефактів.
- Facade — спрощений інтерфейс прогнозування.

## Моделі машинного навчання

- DummyRegressor
- Ridge
- RandomForestRegressor