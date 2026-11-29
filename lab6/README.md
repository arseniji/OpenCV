# ЛР 6. Классификация цифр сверточной нейронной сетью

Работайте из каталога проекта. Нужен Python 3.11 или 3.12. В оболочке:

```sh
python -m venv .venv
```

Активируйте окружение (`source .venv/bin/activate` в Linux/macOS,
`.venv\Scripts\Activate.ps1` в PowerShell). На Linux/Windows без GPU можно
сначала установить CPU-сборку PyTorch:

```sh
python -m pip install "torch>=2.5,<3" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

На macOS обычно достаточно второй команды. Откройте `starter.ipynb` в
Jupyter или VS Code и выберите это окружение. Команды ниже позволяют выполнить
те же шаги без блокнота.

## Данные и проверка

Если приложен отдельный архив подготовленных данных, распакуйте его поверх
каталога проекта, чтобы появились `data/svhn/manifest.json` и
`data/mnist/manifest.json`. Исходные большие архивы в этом случае не нужны.
Иначе:

```sh
python prepare_mnist.py --download
python prepare_svhn.py --download
```

Второй скрипт получает два официальных архива **SVHN Format 1** (около
680 МБ суммарно) и проверяет их SHA-256. Можно вручную положить
`train.tar.gz`, `test.tar.gz` в `data/raw` и запустить без `--download`.
SVHN Format 2 здесь не подходит: из одиночных кропов нельзя достоверно
собрать исходные номера и их группы. Официальная часть extra не используется.

Учебная выборка SVHN: 4000/800/1000 исходных фото. Первые две части взяты
из официального train, последняя из официального test. Seed 20261113,
порядок по SHA-256, блоки по 32 соседних числовых имени из train,
первое и последнее имена каждого блока исключены. Блоки не пересекаются.
Все цифры фотографии идут в одну часть. При совпадении декодированного
RGB-фото, отдельного кропа либо dHash или pHash с расстоянием Хэмминга не
больше 3 отклоняется всё фото в менее приоритетной части (test → val → train).
SVHN не содержит идентификаторов съёмочной серии или физического адреса:
защитная полоса по именам и хэши закрывают известные пересечения и
выявляют часть похожих фото, но не доказывают уникальность адресов.
При обнаружении известной серии нескольких кадров укажите единый ID группы
и держите всю серию в одной части. Проверку не ослабляйте.

Из официальной рамки берётся квадрат со стороной 1,30 × max(w,h) вокруг
центра, недостающие граничные пиксели повторяются. После билинейного
масштабирования форма кропа — 32×32×3 RGB. Метка SVHN 10 преобразуется в 0.
Цифры упорядочены по x-координате центра исходной рамки. Хранятся строки,
поэтому «007» сохраняет нули. Это классификация **при известных рамках**:
оценка не измеряет обнаружение цифр на произвольном кадре.

```sh
python audit.py --data data/svhn --out results/audit_svhn.json
python audit.py --data data/mnist --against data/svhn --out results/audit_transfer.json
python preview.py
python -m unittest tests -v
```

В отчёт внесите число исходных фото и цифр, хэш манифеста, результаты
проверки групп, SHA-256 источников и кропов и перцептивных хэшей. В
проверке MNIST доступны исходный индекс и точные хэши; dHash/pHash для
чёрно-белых рукописных кропов не применяются. Этот быстрый smoke не
проверяет авторство отдельных рукописных цифр. Масштабирование пикселей
в [0,1] не оценивает статистики по всему набору.

## Обучение и оценка

MNIST — 10–15 минут для проверки работоспособности. В основе архитектуры
два блока Conv/ReLU/MaxPool, как в официальном примере Keras. Для отдельного
воспроизведения исходной архитектуры установите `keras==3.12.0` и выполните
`python keras_smoke.py` (нужен оригинальный `data/raw/mnist.npz`).
Модель этого шага не используется в переносе. Основной проверяемый
перенос ниже выполняется одной и той же архитектурой и формой входа 32×32×3
в обоих доменах.

```sh
python train.py --data data/mnist --out runs/mnist
python train.py --data data/svhn --out runs/svhn
python plot_history.py --run runs/svhn
python evaluate.py --data data/svhn --run runs/svhn --part val --out results/svhn_val
python train.py --data data/svhn --architecture mlp --out runs/mlp
python evaluate.py --data data/svhn --run runs/mlp --part val --out results/mlp_val
```

Сравните CNN и MLP на val, решите, какую настройку проверяете, и запишите
SHA-256 весов и параметры из `run.json`. `train.py` выбирает эпоху по
точности отдельных цифр на val; тестовые массивы не загружаются.
После фиксации:

```sh
python evaluate.py --data data/mnist --run runs/mnist --part test --out results/mnist_test
python evaluate.py --data data/svhn --run runs/svhn --part test --out results/svhn_test
python evaluate.py --data data/svhn --run runs/mnist --part test --out results/mnist_to_svhn
```

Оба последних запуска оцениваются на одинаковых исходных фото и кропах
SVHN test. В переносе MNIST→SVHN никакой настройки по SVHN не выполняется.
В `metrics.json` есть точность по цифрам, полное совпадение по всем фото,
отдельно по многозначным фото и по каждой длине. В `confusion.csv` строки
соответствуют истинным цифрам, столбцы — предсказанным. `worst_digits.png`
показывает ошибки с наибольшим softmax для ошибочно выбранного класса.
`worst_numbers.png` показывает числа с наибольшим количеством
неверно распознанных позиций; при равенстве — с большей средней
кросс-энтропией. CSV со строками номеров открывайте в режиме импорта
текста, чтобы табличный редактор не удалил ведущие нули.

## UFPR-AMR при наличии разрешённого доступа

[Условия авторов](https://github.com/raysonlaroca/ufpr-amr-dataset/blob/master/license-agreement.md)
требуют обращения с университетской почты. Данные и кропы UFPR-AMR
не передаются с этим проектом. Используйте только свой разрешённый доступ.
Скрипт принимает официальные папки train/training, val/validation,
test/testing или CSV `path,split[,group]`, составленный из официальных
списков, с путями относительно корня и значениями `train,val,test`.
При наличии известной серии или номера физического счётчика укажите
одинаковый `group` для связанных кадров. Случайно делить UFPR заново нельзя.
Ожидается 800/400/800 фото, в каждом пять рамок и пятизначное поле
`reading`. Обработчик проверен на формате открыто опубликованного
примера аннотации, но полный закрытый архив не использован.

```sh
python prepare_ufpr.py --root /path/to/authorized/UFPR-AMR --out data/ufpr
python audit.py --data data/ufpr --out results/audit_ufpr.json
python audit.py --data data/svhn --against data/ufpr --out results/audit_svhn_to_ufpr.json
python evaluate.py --data data/ufpr --run runs/svhn --part test --out results/svhn_to_ufpr
```

При обнаружении близких копий вручную проверьте пары и сообщите преподавателю,
прежде чем использовать эти данные для сравнения. Если сравниваете перенос
с дообучением, используйте только UFPR train для градиентов и UFPR val
для выбора эпохи:

```sh
python train.py --data data/ufpr --init runs/svhn/weights.pt --out runs/ufpr
python evaluate.py --data data/ufpr --run runs/ufpr --part test --out results/ufpr_test
```

Сравнивайте метрики на одном и том же UFPR test. Если разрешённый набор
недоступен, выполните перенос MNIST→SVHN и не указывайте оценку по UFPR.

## Источники

- [Stanford SVHN, Format 1](https://ufldl.stanford.edu/housenumbers/).
  Netzer Y. et al. *Reading Digits in Natural Images with Unsupervised
  Feature Learning*. NIPS Workshop, 2011. Только некоммерческое использование.
- [Официальный Simple MNIST convnet](https://keras.io/examples/vision/mnist_convnet/).
- [UFPR-AMR](https://web.inf.ufpr.br/vri/databases/ufpr-amr/). Laroca R. et al.
  *Convolutional Neural Networks for Automatic Meter Reading*. JEI, 2019.
  DOI: [10.1117/1.JEI.28.1.013023](https://doi.org/10.1117/1.JEI.28.1.013023).
