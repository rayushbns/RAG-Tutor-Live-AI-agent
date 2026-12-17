# LangChain RAG Teacher & AI Avatar (`Dev`) — Flutter UI

An interactive Retrieval-Augmented Generation (RAG) learning studio that **scrapes live documentation from the LangChain website (`docs.langchain.com`)**, indexes it locally in **ChromaDB**, and teaches you RAG concepts through **Dev**, an animated **Flutter** + **LiveKit** AI Avatar tutor with voice synthesis, voice input, a 6-module RAG course, and quiz mode.

## Architecture
- **Flutter Web UI (`flutter_app/`)**: Material 3 studio UI featuring a `CustomPainter` animated AI Avatar (`AriaAvatarWidget`), real-time viseme lip-sync & Web Speech TTS/Mic integration (`speech_bridge.js` + `dart:js_interop`), Markdown & Python code renderer, live RAG pipeline stepper, 6-module course, quiz mode, and scraper/vector inspector.
- **FastAPI Backend & Static Host (`app.py`)**: Runs on Uvicorn (`http://127.0.0.1:5000`), serves the compiled Flutter Web build (`flutter_app/build/web`), provides interactive OpenAPI docs at `/docs`, and exposes `/api/status`, `/api/ask`, `/api/lesson/<id>`, `/api/quiz`, `/api/quiz/grade`, `/api/search_chunks`, `/api/scrape`, and `/api/livekit/*`.
- **LangChain Web Scraper & Indexer (`scraper.py`)**: Scrapes `docs.langchain.com`, chunks by section using `RecursiveCharacterTextSplitter`, and embeds locally into `chroma_db/` (`all-MiniLM-L6-v2` ONNX) with a low-memory TF-IDF fallback cache (`data/chunks_cache.json`).
- **RAG & Curriculum Engine (`rag_engine.py`)**: Works out-of-the-box with zero API keys via the built-in **Local RAG Tutor**, or connects to **Google Gemini**, **OpenAI-compatible**, or **Ollama** models.

## Quickstart
```bash
# 1. Install Python dependencies (if not already installed)
pip install -r requirements.txt

# 2. (Optional) Scrape/refresh LangChain docs into ./chroma_db
python scraper.py

# 3. Build the Flutter UI (already built in flutter_app/build/web)
cd flutter_app
flutter build web --release
cd ..

# 4. Start the server
python app.py
```
Open `http://127.0.0.1:5000` in Chrome or Edge.
