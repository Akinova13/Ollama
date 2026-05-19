from flask import Flask, render_template, request, jsonify, session
import requests
import json
import os

app = Flask(__name__)
app.secret_key = os.urandom(24)

OLLAMA_BASE_URL = "http://localhost:11434"

ROLES = {
    "assistant": {
        "name": "Обычный помощник",
        "system": "Ты полезный AI-помощник. Отвечай чётко, лаконично и по делу на русском языке."
    },
    "teacher": {
        "name": "Преподаватель",
        "system": (
            "Ты опытный преподаватель. Объясняй материал подробно, используй примеры, "
            "структурируй ответы по пунктам, задавай уточняющие вопросы если нужно. "
            "Общайся на русском языке."
        )
    },
    "examiner": {
        "name": "Экзаменатор",
        "system": (
            "Ты строгий экзаменатор. Проверяй знания студента: задавай вопросы по теме, "
            "оценивай ответы, указывай на ошибки, давай краткую обратную связь. "
            "Общайся на русском языке."
        )
    },
    "python_helper": {
        "name": "Помощник по Python",
        "system": (
            "Ты эксперт по языку программирования Python. "
            "Объясняй код, помогай находить ошибки, предлагай лучшие практики, "
            "приводи рабочие примеры кода. Общайся на русском языке."
        )
    }
}


def get_available_models():
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            return [m["name"] for m in data.get("models", [])]
    except Exception:
        pass
    return []


def chat_with_ollama(model, messages):
    try:
        payload = {
            "model": model,
            "messages": messages,
            "stream": False
        }
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=120
        )
        if resp.status_code == 200:
            data = resp.json()
            return data.get("message", {}).get("content", "Нет ответа от модели.")
        return f"Ошибка Ollama: статус {resp.status_code}"
    except requests.exceptions.ConnectionError:
        return "❌ Не удалось подключиться к Ollama. Убедитесь, что сервис запущен (ollama serve)."
    except requests.exceptions.Timeout:
        return "⏱️ Превышено время ожидания ответа от модели."
    except Exception as e:
        return f"Ошибка: {str(e)}"


@app.route("/")
def index():
    if "history" not in session:
        session["history"] = []
    models = get_available_models()
    return render_template("index.html", roles=ROLES, models=models)


@app.route("/api/models")
def api_models():
    return jsonify(get_available_models())


@app.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.get_json()
    question = data.get("question", "").strip()
    context_text = data.get("context_text", "").strip()
    model = data.get("model", "")
    role_key = data.get("role", "assistant")
    only_context = data.get("only_context", False)

    if not question:
        return jsonify({"error": "Вопрос не может быть пустым."}), 400
    if not model:
        return jsonify({"error": "Выберите модель."}), 400
    if only_context and not context_text:
        return jsonify({"error": "Режим 'только по тексту' требует вставленного текста."}), 400

    role = ROLES.get(role_key, ROLES["assistant"])
    system_prompt = role["system"]

    if context_text:
        if only_context:
            system_prompt += (
                "\n\nОтвечай ТОЛЬКО на основе предоставленного текста ниже. "
                "Если ответа нет в тексте — так и скажи.\n\n"
                f"=== ТЕКСТ ===\n{context_text}\n=== КОНЕЦ ТЕКСТА ==="
            )
        else:
            system_prompt += f"\n\nДополнительный контекст от пользователя:\n{context_text}"

    if "history" not in session:
        session["history"] = []

    history = session["history"]

    messages = [{"role": "system", "content": system_prompt}]
    for msg in history:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": question})

    answer = chat_with_ollama(model, messages)

    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": answer})
    session["history"] = history
    session.modified = True

    return jsonify({
        "answer": answer,
        "role_name": role["name"],
        "model": model
    })


@app.route("/api/clear_history", methods=["POST"])
def clear_history():
    session["history"] = []
    session.modified = True
    return jsonify({"status": "ok"})


@app.route("/api/history")
def get_history():
    return jsonify(session.get("history", []))


if __name__ == "__main__":
    app.run(debug=True, port=5000)
