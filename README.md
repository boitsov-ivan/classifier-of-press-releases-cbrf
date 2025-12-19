# Классификация направления роста ключевой ставки на основе пресс-релизов Центрального банка России

## Постановка задачи

Проект по классификации направления роста ключевой ставки на основе
пресс-релизов Центрального банка России. Цель проекта – прогнозное моделирование
направления роста будущей ключевой ставки с использованием методов машинного и
глубинного обучения, классифицируется пресс-релиз решения Совета директоров ЦБ
РФ о ключевой ставке и по итогу семантического анализа пресс-релиза делается
предсказания о направлении роста ключевой ставки в будущем решении. За основу
взят мой годовой проект за 2024-2025 учебный год в магистратуре.

Пресс-релиз представляет собой описание текущего состояния экономики и прогноз
на период до принятия следующего решения о ключевой ставке. Пользователь модели
в любой момент времени может взять текст последнего пресс-релиза и, в случае
расхождения текущей экономической ситуации с пресс-релизом, внести в текст
правки, а затем сделать прогноз с помощью модели.

## Формат входных и выходных данных

Входные данные:

На вход подаётся пресс-релиз (средняя длина 5695 символов).

Выходные данные:

Модель предсказывает один из трёх классов (ставка снизится, ставка останется без
изменений, ставка повысится).

## Метрики

В задаче используется метрикики Accuracy, F1-score.

## Валидация

Для тренировки и тестирования данные делятся в соотношении 80/20, для
воспроизводимости зафиксирую конкретный seed 42. Берём от train-а 5% объектов с
помощью функции
[random_split из torch.utils.data.dataset](https://pytorch.org/docs/stable/data.html#torch.utils.data.random_split).
Во время валидации мы смотрим, как падает loss и растет accuracy. Для
визуализации используется система логирования [WandB](https://docs.wandb.ai/).

## Данные

### Данные

Датасет - это парсинг всех пресс-релизов решений Совета директоров ЦБ РФ с 2014
года https://cbr.ru/dkp/cal_mp/.
[ссылка на диск с примером датасета](https://docs.google.com/spreadsheets/d/1EOJJE-ml1Uj_Tnji3Uq-vY-tGw9k_Ko5aQ5yhD82ELo/edit?usp=sharing.).
Датасет сбалансированный.

### Потенциальные проблемы:

Пресс-релиз представляет собой описание текущего состояния экономики и прогноз
на период до принятия следующего решения о ключевой ставке. Пользователь модели
в любой момент времени может взять текст последнего пресс-релиза и, в случае
расхождения текущей экономической ситуации с пресс-релизом, внести в текст
правки, а затем сделать прогноз с помощью модели. Прогноз модели можно считать
обоснованным тогда и только тогда, когда текст на входе релевантен текущей
экономической ситуации.

## Моделирование

### Бейзлайн

Модель должна справляться лучше чем модель, выдающая случайный класс в качестве
предсказания.

### Основная модель

За основу данного проекта была взята CNN-BiLSTM.
[модель](https://github.com/HSE-AI-Master-Team-14/Classifier-of-Press-Releases-CBR-with-Prediction-of-Future-Key-Rate-public-/blob/main/checkpoint_6/checkpoint_6_12_05_2025_v1.ipynb).

0. Предобработка данных

Данные из .csv файлов конвертируются в pd.DataFrame, затем посредством класса

```python
class TextDataset(Dataset):
    """Dataset class for torch dataloaders"""

    def __init__(self, sentences, labels):
        self.sentences = sentences
        self.labels = labels

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, index):
        return torch.tensor(self.sentences[index], dtype=torch.long), torch.tensor(
            self.labels[index], dtype=torch.long
        )
```

мы преобразуем их в датасет (только после этого шага можно применить метод
random_split). По всем словам, имеющимся в тренировочном датасете, мы составляем
словарь и токенизируем тексты. Для дальнейшего разбиения на батчи дополняем
короткие строки токеном <pad>. При предобработке тестовых данных неизвестные
слова токенизируются как <unk>.

В данном проекте активно используется библиотека
[PyTorch](https://pytorch.org/), поэтому после предобработки подаем наши данные
в
[torch.nn.DataLoader](https://docs.pytorch.org/docs/stable/data.html#torch.utils.data.DataLoader),
это упрощает написание кода и ускоряет загрузку данных;

1. Модель:

```python
self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=padding_idx
        )

self.convs = nn.ModuleList([
            nn.Conv2d(
                in_channels=1,
                out_channels=num_filters,
                kernel_size=(fs, embedding_dim)
            )
            for fs in filter_sizes
        ])

self.lstm = nn.LSTM(
            input_size=num_filters * len(filter_sizes),
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )

self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2 if bidirectional else hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1)
```

2. Оптимизатор

В качестве оптимизатора в данной задаче используется
[Adam](https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html) с
LR scheduler-ом
[ExponentialLR](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ExponentialLR.html);

3. Минимизируем функцию потерь
   [CrossEntropyLoss](https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html);

4. Модель обучается 10 эпох.

## Внедрение

Модель может использоваться как пакет для классификации направления роста
ключевой ставки на основе пресс-релизов Центрального банка России. Пресс-релиз
представляет собой описание текущего состояния экономики и прогноз на период до
принятия следующего решения о ключевой ставке. Пользователь модели в любой
момент времени может взять текст последнего пресс-релиза и, в случае расхождения
текущей экономической ситуации с пресс-релизом, внести в текст правки, а затем
сделать прогноз с помощью модели. В проекте осуществляется перевод обученной
модели в формат .onnx для дальнейшей работы над моделью как продуктом.

# Работа с проектом

## Setup

Клонирование репозитория:

```
git clone git@github.com:boitsov-ivan/classifier-of-press-releases-cbrf.git
```

После клонирования репозитория перейдите в его папку:

```
cd classifier_of_press_releases_cbrf
```

Установите Poetry для управления зависимостями:

```
pip install poetry==2.1.2
```

Установка зависимостей проекта:

```
poetry install
```

Установка хуков для pre-commit:

```
poetry run pre-commit install
```

Запустите проверки:

```
cd ..      # перейдите в корень проекта classifier-of-press-releases-cbrf
git add .  # добавьте проект в индекс гита
poetry run pre-commit run --all-files
cd classifier_of_press_releases_cbrf
```

## Структура папок

```
classifier_of_press_releases_cbrf
\----data_load
|        ---download_data.py
|
\----infer
|        ---infer.py
|
\----modules
|        ---compile_to_onnx.py
|
\----train
|        ---train.py
|----config
|
\----data
|        ---\vocab_data
|               ---vocab.json
|
|----models
```

## Train

Активируйте окружение:

```
poetry env activate
```

Для отслеживания метрик в ходе обучения и валидации необходимо авторизоваться в
WandB. По предложенной ссылке перейдите в личный кабинет, скопируйте и введите
API-ключ в командную строку:

```
poetry run wandb login --relogin
```

Скачайте данные для обучения и тестирования модели:

```
cd classifier_of_press_releases_cbrf/data_load

poetry run python download_data.py
```

Запустите модель обучаться:

```
cd ../train

poetry run python train.py
```

## Infer

После того, как модель обучится, запустите систему предсказаний на тестовых
данных classifier_of_press_releases_cbrf_test.csv с помощью модели, сохраненной
во время обучения в папке models в файле .ckpt.

Название вашего файла может отличаться. Пример запуска:

```
cd ../infer
poetry run python infer.py classifier_of_press_releases_cbrf_test.csv epoch=09-val_loss=0.5523.ckpt
```

Обученную модель можно перевести из .ckpt в формат .onnx. Не забудьте поменять
название файла:

```
cd ../modules

poetry run python compile_to_onnx.py epoch=09-val_loss=0.5523.ckpt
```

## Inference server

Перейдите в корневую директорию проекта и из неё в папку triton.

```
cd triton
```

Скопируйте файл vocab.json из папки data/vocab_data в папку triton.

Установите [Docker](https://www.docker.com/products/docker-desktop/). После
успешной установки убедитесь, что активна сессия:

```
docker ps
```

Соберите образ вашего веб-сервиса:

```
docker-compose build --no-cache web --progress=plain
```

Соберите сервисы:

```
docker-compose build --no-cache
```

Запустите сервисы:

```
docker-compose up
```

Сервер доступен по адресу http://0.0.0.0:8080

Чтобы выйти, нажмите Ctrl+C. Для завершения сессии Docker-а исполните команду

```
docker-compose down
```
