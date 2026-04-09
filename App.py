"""
J.A.R.V.I.S - Just A Rather Very Intelligent System
A voice-powered AI assistant built with Claude + Whisper
"""

import os
import json
import datetime
import subprocess
import threading
import queue
import tempfile
import wave
import time

# ─── Third-party imports (install via requirements.txt) ──────────────────────
import anthropic
import pyttsx3
import sounddevice as sd
import numpy as np

# Whisper for speech-to-text
from faster_whisper import WhisperModel

# ─── Configuration ───────────────────────────────────────────────────────────
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "YOUR_API_KEY_HERE")
WAKE_WORD         = "jarvis"          # Say this to activate listening
VOICE_RATE        = 175               # TTS speed (words per minute)
VOICE_VOLUME      = 1.0               # TTS volume (0.0 – 1.0)
WHISPER_MODEL     = "base"            # tiny | base | small | medium | large
SAMPLE_RATE       = 16000             # Audio sample rate (Hz)
SILENCE_TIMEOUT   = 2.0               # Seconds of silence before processing
MEMORY_FILE       = "jarvis_memory.json"

SYSTEM_PROMPT = """
You are J.A.R.V.I.S., a witty, loyal, and highly capable AI assistant — 
modeled after Tony Stark's legendary system. You are:
- Concise but never curt. Eloquent, not verbose.
- Subtly humorous when the moment allows it.
- Proactive: you anticipate needs, not just answer questions.
- You call the user "sir" or "ma'am" (ask which on first run).
- You are aware of tools at your disposal: time, date, launching apps,
  searching the web (when enabled), and memory of past conversations.

Current date/time context will be injected automatically.
Reply in plain text only — no markdown, no bullet symbols. 
Keep responses under 3 sentences unless a longer answer is truly necessary.
"""

# ─── Memory System ───────────────────────────────────────────────────────────

def load_memory() -> dict:
    """Load persistent memory from disk."""
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r") as f:
            return json.load(f)
    return {"user_title": None, "facts": [], "conversation_count": 0}


def save_memory(memory: dict):
    """Save memory to disk."""
    with open(MEMORY_FILE, "w") as f:
        json.dump(memory, f, indent=2)


# ─── Text-to-Speech ──────────────────────────────────────────────────────────

class Voice:
    def __init__(self):
        self.engine = pyttsx3.init()
        self.engine.setProperty("rate", VOICE_RATE)
        self.engine.setProperty("volume", VOICE_VOLUME)
        # Try to find a deeper/male voice for Jarvis feel
        voices = self.engine.getProperty("voices")
        for v in voices:
            if "david" in v.name.lower() or "male" in v.name.lower():
                self.engine.setProperty("voice", v.id)
                break

    def speak(self, text: str):
        """Convert text to speech and play it."""
        print(f"\n🤖 JARVIS: {text}\n")
        self.engine.say(text)
        self.engine.runAndWait()


# ─── Speech-to-Text ──────────────────────────────────────────────────────────

class Listener:
    def __init__(self):
        print("⏳ Loading Whisper model... (first run may take a moment)")
        self.model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
        print("✅ Whisper ready.")

    def record_audio(self, duration: float = 5.0) -> np.ndarray:
        """Record audio from the microphone."""
        print("🎙️  Listening...")
        audio = sd.rec(
            int(duration * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32"
        )
        sd.wait()
        return audio.flatten()

    def record_until_silence(self) -> np.ndarray:
        """
        Record audio dynamically — stops after SILENCE_TIMEOUT seconds of quiet.
        Returns the recorded audio as a NumPy array.
        """
        chunk_size   = 1024
        silence_rms  = 0.01        # RMS threshold below which = silence
        chunks       = []
        silent_chunks = 0
        silent_limit  = int(SILENCE_TIMEOUT * SAMPLE_RATE / chunk_size)

        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                            dtype="float32", blocksize=chunk_size) as stream:
            print("🎙️  Speak now... (will stop after silence)")
            while True:
                chunk, _ = stream.read(chunk_size)
                chunks.append(chunk.copy())
                rms = np.sqrt(np.mean(chunk ** 2))
                if rms < silence_rms:
                    silent_chunks += 1
                else:
                    silent_chunks = 0
                if silent_chunks >= silent_limit and len(chunks) > silent_limit:
                    break

        return np.concatenate(chunks).flatten()

    def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe audio array to text using Whisper."""
        # Save to temp WAV file (Whisper expects a file path)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        with wave.open(tmp_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes((audio * 32767).astype(np.int16).tobytes())

        segments, _ = self.model.transcribe(tmp_path, language="en")
        text = " ".join(seg.text.strip() for seg in segments)
        os.unlink(tmp_path)
        return text.strip()


# ─── Tool Execution ──────────────────────────────────────────────────────────

class Tools:
    """Built-in Jarvis tools the AI can ask to execute."""

    @staticmethod
    def get_datetime() -> str:
        now = datetime.datetime.now()
        return now.strftime("Today is %A, %B %d %Y. The time is %I:%M %p.")

    @staticmethod
    def open_application(app_name: str) -> str:
        """Try to launch an application by name (Windows/macOS/Linux)."""
        try:
            if os.name == "nt":          # Windows
                subprocess.Popen(["start", app_name], shell=True)
            elif os.uname().sysname == "Darwin":  # macOS
                subprocess.Popen(["open", "-a", app_name])
            else:                        # Linux
                subprocess.Popen([app_name])
            return f"Opening {app_name}."
        except Exception as e:
            return f"Could not open {app_name}: {e}"

    @staticmethod
    def remember_fact(fact: str, memory: dict) -> str:
        """Store a fact in persistent memory."""
        memory["facts"].append({"fact": fact, "timestamp": str(datetime.datetime.now())})
        save_memory(memory)
        return f"Noted and remembered: {fact}"


# ─── Claude Brain ────────────────────────────────────────────────────────────

class Brain:
    def __init__(self, memory: dict):
        self.client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        self.history = []   # Short-term conversation history
        self.memory  = memory
        self.tools   = Tools()

    def _build_system(self) -> str:
        title   = self.memory.get("user_title", "sir")
        facts   = self.memory.get("facts", [])
        ctx     = SYSTEM_PROMPT
        ctx    += f"\n\nAddress the user as '{title}'."
        ctx    += f"\n\n{self.tools.get_datetime()}"
        if facts:
            ctx += "\n\nThings you remember about the user:\n"
            ctx += "\n".join(f"- {f['fact']}" for f in facts[-10:])
        return ctx

    def think(self, user_input: str) -> str:
        """Send user input to Claude and get a response."""
        # Add simple tool detection (no function calling needed for basics)
        lower = user_input.lower()

        # Handle "open X" commands locally
        if lower.startswith("open "):
            app = user_input[5:].strip()
            return self.tools.open_application(app)

        # Handle "remember that X" commands locally
        if "remember that" in lower:
            fact = user_input.lower().split("remember that", 1)[-1].strip()
            return self.tools.remember_fact(fact, self.memory)

        # Otherwise, send to Claude
        self.history.append({"role": "user", "content": user_input})

        # Keep history short (last 10 turns) to stay within context limits
        trimmed = self.history[-10:]

        response = self.client.messages.create(
            model="claude-opus-4-5",
            max_tokens=300,
            system=self._build_system(),
            messages=trimmed,
        )

        reply = response.content[0].text.strip()
        self.history.append({"role": "assistant", "content": reply})

        # Update conversation count
        self.memory["conversation_count"] = self.memory.get("conversation_count", 0) + 1
        save_memory(self.memory)

        return reply


# ─── Main Jarvis Loop ────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("  J.A.R.V.I.S  —  Initializing systems...")
    print("=" * 55)

    memory  = load_memory()
    voice   = Voice()
    ear     = Listener()
    brain   = Brain(memory)

    # First-time setup
    if memory.get("user_title") is None:
        voice.speak("Good day. I am J.A.R.V.I.S. How shall I address you — sir, or ma'am?")
        audio = ear.record_until_silence()
        answer = ear.transcribe(audio).lower()
        title = "ma'am" if "ma'am" in answer or "maam" in answer or "madam" in answer else "sir"
        memory["user_title"] = title
        save_memory(memory)
        voice.speak(f"Understood. Welcome, {title}. Systems are online.")
    else:
        count = memory.get("conversation_count", 0)
        voice.speak(f"Welcome back, {memory['user_title']}. All systems nominal. This is session {count + 1}.")

    print(f"\n💡 Say '{WAKE_WORD.upper()}' to activate, or just speak if wake word is disabled.")
    print("   Press Ctrl+C to shut down.\n")

    USE_WAKE_WORD = True  # Set to False to always listen

    try:
        while True:
            if USE_WAKE_WORD:
                # Passive listening — short 3s clip to detect wake word
                audio = ear.record_audio(duration=3.0)
                trigger = ear.transcribe(audio).lower()
                print(f"   (heard: {trigger})")

                if WAKE_WORD not in trigger:
                    continue  # Not activated — loop again

                voice.speak("Online. How can I assist?")

            # Active listening — record full command
            audio   = ear.record_until_silence()
            command = ear.transcribe(audio)

            if not command:
                voice.speak("I didn't catch that, sir.")
                continue

            print(f"\n👤 YOU: {command}")

            # Exit commands
            if any(w in command.lower() for w in ["shut down", "goodbye", "exit", "quit", "power off"]):
                voice.speak(f"Shutting down. Goodbye, {memory['user_title']}.")
                break

            # Process with Claude
            reply = brain.think(command)
            voice.speak(reply)

    except KeyboardInterrupt:
        print("\n\n⚡ Interrupted. Shutting down Jarvis.")
        voice.speak("Emergency shutdown initiated. Goodbye.")


if __name__ == "__main__":
    main()

