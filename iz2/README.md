# ИЗ 2. Реальное распознавание показаний счётчиков

Стартовый Python-проект для группы из 2–3 человек. Готовый слабый baseline — эвристика области дисплея + Tesseract; сильное обученное решение не выдаётся. UFPR-AMR и Copel-AMR получают законным институциональным запросом (DATA_ACCESS.md). Не включены закрытые изображения, токены или выдуманные результаты.

## Запуск технической проверки без заявки

Python3.10–3.12. Установите Tesseract с языком eng (Ubuntu: `sudo apt-get install tesseract-ocr tesseract-ocr-eng`). Затем из каталога проекта:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -p 'test_*.py'
python prepare_reserve.py --download
python audit.py --data data/reserve --out data/reserve/audit.json
python baseline.py --data data/reserve --split reserve_test --variant raw --out runs/raw_predictions.json
python evaluate.py --data data/reserve --split reserve_test --predictions runs/raw_predictions.json --out runs/raw
```

В каталоге data уже лежат реальные фотографии: используйте готовую копию либо загрузите по зафиксированным URL. `prepare_reserve.py` проверяет SHA256. Повторный запуск не перезаписывает результаты: выбирайте новый каталог.

Второй резерв содержит 5 полных сцен Commons с предварительной разметкой:

```bash
python prepare_commons.py --download
python audit.py --data data/commons --out data/commons/audit.json
python baseline.py --data data/commons --split reserve_test --variant localized --out runs/commons_predictions.json
python evaluate.py --data data/commons --split reserve_test --predictions runs/commons_predictions.json --out runs/commons
```

Разметку Commons проверили две зрительные модели, а не два человека. Перед использованием в оценивании преподаватель проверяет её сам. Четыре читаемых кадра и один нечитаемый подходят только для проверки программного конвейера. Неоднозначный commons_08 исключён из расчёта. Малый резерв не подтверждает пороги на оценку 5.

## Основное исследование

После официальной выдачи оригиналов преподаватель экспортирует поставленную аннотацию в `metadata_schema.csv`, сохраняя официальные train/val/test. Это явный адаптер нормализованной таблицы, а не автоматический парсер неизвестного формата архива. `source_group` обязателен: оригинал и все его производные имеют одну группу; известный `meter_id` указывается, неизвестный оставляют пустым и фиксируют ограничение проверки новых приборов. Не придумывайте идентификаторы физических приборов.

```bash
python prepare_local.py --images /authorized/UFPR --metadata ufpr_metadata.csv --dataset ufpr_amr --out data/ufpr
python audit.py --data data/ufpr --out data/ufpr/audit.json
python select_subset.py --data data/ufpr --readable-only --train 200 --val 100 --test 200 --out data/controlled
python audit.py --data data/controlled --out data/controlled/audit.json
```

Альтернатива: `select_subset.py --data data/ufpr --ids controlled_ids.csv --out data/controlled`. CSV содержит столбец `id` и заранее согласуется до предсказаний; группы расширяются целиком. Выбор по SHA256(seed,dataset,source_group) воспроизводим, сохраняет официальный split и не гарантирует, что поднабор лёгкий. Контролируемость определяют заранее по сцене/видимости; нельзя отбирать удачные предсказания. Читаемый контролируемый поднабор не заменяет отдельный фиксированный тест нечитаемых и полный полевой тест.

Если аудит нашёл совпадение прибора/оригинала/копии между частями, остановите обучение. Преподаватель проверяет конфликт и исключает соответствующие train/val-группы либо документирует независимый групповой протокол; официальный test сохраняется. Запрещено молча менять test и называть результат официальным. Хеши и pHash не доказывают отсутствия всех повторных съёмок.

В `baseline.py` локализация получает только изображение. GT-углы в manifest служат отдельной диагностике; их нельзя подавать при основном тестировании. Эвристика не обещает надёжного поиска дисплея. Tesseract confidence — эвристика отказа, не калиброванная вероятность. Физическая нечитаемость — исходная метка, она не выводится из ошибки OCR.

Четырёхвариантная абляция с одним локализатором: A=`localized` (осевой ROI), B=`rectified` (перспектива), C=`processed` (осевой ROI + CLAHE/шумоподавление), D=`enhanced` (оба улучшения). `raw` — дополнительный запуск на полном кадре. Все настройки выбираются только по train/val. Улучшите локализацию и распознавание самостоятельно, сравните с выданным baseline. Не копируйте готовое сильное решение.

Перед первым официальным тестом:

```bash
python freeze.py --data data/ufpr --notes experiment_notes.md
# Передайте напечатанный SHA256 преподавателю и зарегистрируйте его ДО теста.
python baseline.py --data data/ufpr --split test --variant enhanced --registered-freeze-sha256 REGISTERED_SHA256 --out runs/official_predictions.json
python evaluate.py --data data/ufpr --split test --predictions runs/official_predictions.json --out runs/official
```

Изменение исходников/конфига после регистрации вызывает отказ. Локальный freeze не доказывает, что тест раньше не просматривали: нужны журнал экспериментов и внешняя регистрация. Не используйте GT-классы, длину строки отдельного тестового изображения, углы или confidence после просмотра test для настройки.

## Метрики и результаты

`metrics.py` считает метрики по строгому совпадению ID. Читаемый отказ считается ошибкой. Digit accuracy = правильно сопоставленные при выравнивании GT-символы / все GT-символы; вставки отдельно штрафует CER = сумма расстояний Левенштейна / число GT-символов. Exact match считает целую строку с ведущими нулями. Mean edit — среднее расстояние по читаемым изображениям. Positive class для unreadable F1 — действительно нечитаемое изображение. Без положительных GT F1=null. Coverage и selective accuracy обязательны; в знаменателе последней все принятые кадры, включая ошибочно принятые нечитаемые.

Измеренный слабый baseline: на 25 MIT-кропах одного прибора все варианты отвергли все снимки: digit0/150, EM0/25, CER1, meanedit6, coverage0, F1неоценивается. На 5 Commons-сценах: digit0/19, EM0/4, CER1, meanedit4.75, TP1/FP4/FN0/TN0, F1=1/3, coverage0. Это честный пример провала общего OCR на роликовых цифрах. Параметры после просмотра не подгонялись. В архиве результатов — исходные предсказания, метрики, изображения ошибок, версия и хеши. Опубликованный baseline Copel96.98% относится к другой сильной системе, а не к этому стартовому OCR.

Yamaton-резерв: один неподвижный физический водомер, уже вырезанные дисплеи, 25 оригиналов с интервалом не менее трёх дней. Все reserve_test, без train/val. Шесть роликовых цифр; фиксированный напечатанный седьмой 0 не оценивается. Это только проверка чтения/предобработки внутри одного прибора, без проверки поиска области и переноса на новый прибор.

Сдайте независимый тест, baseline и улучшение, A/B/C/D, полный список ошибок, не менее пяти подробных разборов, проверку утечек, журнал заморозки, confusion matrix нечитаемости и графики по типам условий. Пороги оценок и обязательные исследовательские требования указаны в DOCX.

Готовые измерения находятся в measured/: каждая оценка содержит metrics.json,per_image.csv,report.md,worst_errors.png; *_predictions.json — сырые результаты сSHAmanifest/config/sourceиTesseractversion. compare.py объединяет каталоги оценок и строит comparison.csv/png.
