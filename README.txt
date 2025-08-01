mbert_train/
├── arc/                
    ├── dataset.py - функции загрузки датасета из json файла и его токенизация
    ├── load_model.py - функции загрузки предобученной модели и загрузки модели с утройства
├── data/ - данные в формате json         
    ├── train.json
    ├── test.json
    ├── valid.json 
├── requirements.txt - зависимости
├── config.py - конфигурации и параметры
├── model_save.py - сохранение обученной модели по указанному пути
├── sample_translation_test.py - тестирование обученной модели на сэмпле из валидационного набора
├── save_data.py - вспомогательная функция сохранения данных с hugging face и создание json файлов 
├── train.py - обучение модели
└── README.txt - этот файл

обученная модель сохраняется в папку chv-ru-model (переменная model_save_path).

для обучения необходимо запустить файл train.py.

для валидации на определенном количестве предложений (sample_size) необходимо запустить 
файл sample_translation_test.py

batch_size_train и batch_size_eval - размер батча в рамках обучения, 
batch_size_test_translation - размер батча в рамках валидации на случайной выборке.