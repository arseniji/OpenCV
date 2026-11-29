ЛР 6. Фиксированные учебные поднаборы SVHN и MNIST

Распакуйте поверх каталога с кодом ЛР6. Должны появиться data/svhn и data/mnist.
В каждом каталоге по три массива NPZ и manifest.json. Содержимое data/svhn/preview
нужно только для проверки картинок из обучающей части; там четыре оригинальных PNG.
Для основной работы загрузка больших исходных архивов больше не нужна.
Вариант Keras требует официального MNIST NPZ; python prepare_mnist.py --download
получит только этот файл (около 11 МБ) и подготовит MNIST с тем же разбиением.

SVHN Format 1: https://ufldl.stanford.edu/housenumbers/
Использование только в некоммерческих целях.
Yuval Netzer, Tao Wang, Adam Coates, Alessandro Bissacco, Bo Wu,
Andrew Y. Ng. Reading Digits in Natural Images with Unsupervised Feature Learning.
NIPS Workshop on Deep Learning and Unsupervised Feature Learning, 2011.
Подготовленные кропы взяты из официальных train.tar.gz и test.tar.gz.
В data/svhn: 4000/800/1000 исходных фото, 8793/1775/1975 отдельных цифр.

MNIST: https://keras.io/examples/vision/mnist_convnet/
https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz
В data/mnist: 9000/1000/2000 фиксированных кропов из официального MNIST.
Источник: Yann LeCun, Corinna Cortes, Christopher J. C. Burges, MNIST.

В этой поставке нет данных UFPR-AMR. Получайте разрешение у авторов:
https://github.com/raysonlaroca/ufpr-amr-dataset/blob/master/license-agreement.md
