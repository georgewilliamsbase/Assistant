import os
import sys
import datetime
import speech_recognition as sr
import pyttsx3
from llama_cpp import Llama

### НЕ ЗАБЫТЬ: Вынести функции в отдельный класс/файл, привести структуру проекта в порядок

#   === НАСТРОЙКИ КОНФИГУРАЦИИ ===
MODEL_PATH = "models/qwen2.5-coder-7b-instruct-q4_k_m.gguf"
#   Использую квантифицированную модель для ускорения процесса тестирования и отладки
N_CTX = 2048
N_GPU_LAYERS = -1

#   ИНИЦИАЛИЗАЦИЯ СИСТЕМЫ
if not os.path.exists(MODEL_PATH):
    print(f"Ошибка: Файл модели не найден по пути {MODEL_PATH}"
          f"\nПожалуйста, создайте папку models и положите туда ваш .gguf файл.")
    sys.exit(1)

print("Загрузка локальной LLM модели (это может занять время)...")
llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=N_CTX,
    n_gpu_layers=N_GPU_LAYERS,
    verbose=False
)


def speak(text: str):
    """Озвучивание текста через динамики с перезапуском движка"""
    try:
        engine = pyttsx3.init()
        voices = engine.getProperty('voices')

        for voice in voices:
            if "russian" in voice.name.lower() or "ru" in voice.id.lower():
                engine.setProperty('voice', voice.id)
                break

        engine.say(text)
        engine.runAndWait()
        del engine
    except Exception as e:
        print(f"[TTS Ошибка] Не удалось озвучить: {e}")


def listen() -> str:
    """Запись звука с микрофона и перевод в текст (STT)"""
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("\n[Микрофон] Слушаю вас...")
        recognizer.adjust_for_ambient_noise(source, duration=1)
        recognizer.pause_threshold = 1.2  # Время паузы, после которой запись прекращается
        try:
            audio = recognizer.listen(source, timeout=10, phrase_time_limit=30)
            print("[STT] Распознавание речи...")
            query = recognizer.recognize_google(audio, language="ru-RU")
            print(f"[Вы]: {query}")
            return query
        except sr.WaitTimeoutError:
            return ""
        except sr.UnknownValueError:
            print("[STT] Речь не распознана.")
            return ""
        except sr.RequestError as e:
            print(f"[STT] Ошибка сервиса распознавания: {e}")
            return ""


def generate_llm_response(prompt: str) -> str:
    """Генерация ответа локальной моделью Qwen"""
    print("[LLM] Модель думает...")

    system_prompt = (
        "Ты — полезный, лаконичный и умный голосовой ассистент. "
        "Отвечай развернуто, но избегай длинных программных кодов, "
        "если тебя об этом прямо не попросили, так как твой ответ будет озвучен голосом."
    )

    full_prompt = (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

    output = llm(
        full_prompt,
        max_tokens=512,
        stop=["<|im_end|>", "<|im_start|>"],
        temperature=0.7,
        top_p=0.9
    )

    response_text = output['choices'][0]['text'].strip()
    return response_text


def main():
    print("\n-= Голосовой ассистент готов к работе! =-")
    speak("Привет! Я локальный голосовой ассистент. Чем могу помочь?")

    while True:
        user_text = listen()
        if not user_text:
            continue

        if any(word in user_text.lower() for word in ["выход", "стоп", "выключись", "пока"]):
            print("[Система] Завершение работы.")
            speak("До свидания!")
            break

        assistant_text = generate_llm_response(user_text)
        print(f"\n[Ассистент]: {assistant_text}\n")
        speak(assistant_text)


