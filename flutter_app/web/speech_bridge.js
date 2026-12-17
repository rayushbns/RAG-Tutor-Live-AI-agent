// Lightweight browser bridge for Web Speech TTS, SpeechRecognition, localStorage, and links.
(function () {
  let recognition = null;

  window.ariaGetVoices = function () {
    if (!("speechSynthesis" in window)) return JSON.stringify([]);
    const voices = window.speechSynthesis.getVoices() || [];
    const en = voices.filter((v) => (v.lang || "").toLowerCase().startsWith("en"));
    const list = en.length ? en : voices;
    return JSON.stringify(
      list.map((v) => ({
        name: v.name,
        lang: v.lang || "",
      }))
    );
  };

  window.ariaSubscribeVoices = function (onChange) {
    if (!("speechSynthesis" in window)) return;
    window.speechSynthesis.onvoiceschanged = function () {
      if (typeof onChange === "function") onChange();
    };
  };

  window.ariaSpeak = function (text, voiceName, rate, onStart, onViseme, onEnd) {
    if (!("speechSynthesis" in window) || !text) {
      if (typeof onEnd === "function") onEnd();
      return;
    }
    try {
      window.speechSynthesis.cancel();
      window.speechSynthesis.resume();
    } catch (_) {}

    const utter = new SpeechSynthesisUtterance(text);
    const voices = window.speechSynthesis.getVoices() || [];
    const match = voices.find((v) => v.name === voiceName);
    if (match) utter.voice = match;
    utter.rate = typeof rate === "number" && rate > 0 ? rate : 1.0;
    utter.pitch = 0.96;

    let finished = false;
    const finish = function () {
      if (finished) return;
      finished = true;
      if (typeof onEnd === "function") onEnd();
    };

    utter.onstart = function () {
      if (typeof onStart === "function") onStart();
    };
    utter.onboundary = function (ev) {
      const ch = (text[ev.charIndex] || "a").toLowerCase();
      let viseme = 1; // A
      if ("ao".includes(ch)) viseme = 3; // O
      else if ("ei".includes(ch)) viseme = 2; // E
      else if ("mbp".includes(ch)) viseme = 4; // M
      if (typeof onViseme === "function") onViseme(viseme);
    };
    utter.onend = finish;
    utter.onerror = finish;

    window.speechSynthesis.speak(utter);
  };

  window.ariaStopSpeak = function () {
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
  };

  window.ariaMicSupported = function () {
    return Boolean(window.SpeechRecognition || window.webkitSpeechRecognition);
  };

  window.ariaStartMic = function (onResult, onEnd) {
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec) {
      if (typeof onEnd === "function") onEnd();
      return false;
    }
    if (recognition) {
      try {
        recognition.stop();
      } catch (_) {}
    }
    recognition = new SpeechRec();
    recognition.lang = "en-US";
    recognition.interimResults = false;

    recognition.onresult = function (event) {
      const transcript = event.results[0][0].transcript;
      if (typeof onResult === "function") onResult(transcript);
    };
    recognition.onend = function () {
      if (typeof onEnd === "function") onEnd();
    };
    recognition.onerror = function () {
      if (typeof onEnd === "function") onEnd();
    };
    recognition.start();
    return true;
  };

  window.ariaStopMic = function () {
    if (recognition) {
      try {
        recognition.stop();
      } catch (_) {}
    }
  };

  window.ariaOpenUrl = function (url) {
    window.open(url, "_blank", "noopener,noreferrer");
  };

  window.ariaGetStorage = function (key) {
    try {
      return window.localStorage.getItem(key) || "";
    } catch (_) {
      return "";
    }
  };

  window.ariaSetStorage = function (key, val) {
    try {
      window.localStorage.setItem(key, val);
    } catch (_) {}
  };
})();
