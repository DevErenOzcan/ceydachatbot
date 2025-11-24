import os
import re
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from flask import Flask, request, jsonify
from flask_cors import CORS  # <-- CORS EKLENDİ

# --- AYARLAR ---
DATA_FOLDER = "data"
SOURCE_FILE = "enerji_rehberi.txt"
CHUNKS_FILE = os.path.join(DATA_FOLDER, "enerji_chunks.json")
INDEX_FILE = os.path.join(DATA_FOLDER, "faiss_index.index")
EMBEDDING_MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2'

# LM Studio Ayarları
LM_STUDIO_API_URL = "http://localhost:1234/v1"
LM_STUDIO_API_KEY = "lm-studio"

# Flask Uygulaması
app = Flask(__name__)
CORS(app)  # <-- TÜM ENDPOINT'LER ARTIK CORS DESTEKLİ

if not os.path.exists(DATA_FOLDER):
    os.makedirs(DATA_FOLDER)


# --- 1. FONKSİYONLAR ---
def chunk_text(text, max_words=120):
    text = re.sub(r'\n+', '\n', text).strip()
    lines = text.split("\n")
    chunks = []
    current_title = ""
    current_content = ""

    for line in lines:
        line = line.strip()
        if not line:
            continue

        if line.startswith("Konu:"):
            if current_title:
                full_text = current_title + "\n" + current_content
                words = full_text.split()
                if len(words) <= max_words:
                    chunks.append(full_text.strip())
                else:
                    for i in range(0, len(words), max_words):
                        chunks.append(" ".join(words[i:i+max_words]))

            current_title = line
            current_content = ""
        else:
            current_content += " " + line if current_content else line

    if current_title:
        full_text = current_title + "\n" + current_content
        words = full_text.split()
        if len(words) <= max_words:
            chunks.append(full_text.strip())
        else:
            for i in range(0, len(words), max_words):
                chunks.append(" ".join(words[i:i+max_words]))

    return chunks


def prepare_vector_db():
    print(">>> Veri bulunamadı, veritabanı oluşturuluyor...")

    if not os.path.exists(SOURCE_FILE):
        print(f"Hata: {SOURCE_FILE} bulunamadı!")
        return False

    with open(SOURCE_FILE, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = chunk_text(text)
    json_data = [{"id": i, "text": c} for i, c in enumerate(chunks)]

    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)

    print(f">>> {len(chunks)} parça kaydedildi.")

    embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    embeddings = embedder.encode([c["text"] for c in json_data], show_progress_bar=True)
    embeddings = np.array(embeddings).astype("float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    faiss.write_index(index, INDEX_FILE)

    print(">>> FAISS index kaydedildi.")
    return True


# --- 2. CHATBOT ---
class RAGChatbot:
    def __init__(self):
        print(">>> Bot yükleniyor...")

        if not os.path.exists(INDEX_FILE) or not os.path.exists(CHUNKS_FILE):
            if not prepare_vector_db():
                raise Exception("Veritabanı oluşturulamadı.")

        self.embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)

        self.index = faiss.read_index(INDEX_FILE)
        with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)

        try:
            self.client = OpenAI(
                base_url=LM_STUDIO_API_URL,
                api_key=LM_STUDIO_API_KEY
            )
            self.client.models.list()
            print(">>> LM Studio bağlantısı başarılı.")
        except Exception as e:
            print("!!! LM Studio bağlantı hatası !!!")
            print(e)
            raise e

    def retrieve(self, query, k=3):
        query_vec = self.embedder.encode([query]).astype("float32")
        _, indices = self.index.search(query_vec, k)
        return [self.chunks[i]["text"] for i in indices[0]]

    def clean_think_tags(self, text):
        return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    def generate_answer(self, query):
        context = "\n\n".join(self.retrieve(query))

        system_prompt = (
            "Sen yardımsever bir asistansın. Sadece sana verilen bağlamı kullanarak "
            "cevap ver. Bağlamda bilgi yoksa 'Bilmiyorum' de."
        )

        user_prompt = f"Bağlam:\n{context}\n\nSoru: {query}"

        completion = self.client.chat.completions.create(
            model="local-model",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.2,
            max_tokens=500,
            stream=False
        )

        raw = completion.choices[0].message.content
        return self.clean_think_tags(raw)


# --- 3. ENDPOINTS ---
bot = None


@app.route("/ask", methods=["POST"])
def ask():
    global bot
    if bot is None:
        bot = RAGChatbot()

    data = request.get_json()
    if not data or "question" not in data:
        return jsonify({"error": "JSON içinde 'question' bulunmalı"}), 400

    try:
        answer = bot.generate_answer(data["question"])
        return jsonify({"answer": answer})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# --- MAIN ---
if __name__ == "__main__":
    print(">>> Sunucu başlatılıyor...")
    bot = RAGChatbot()
    app.run(host="0.0.0.0", port=5000, debug=False)
