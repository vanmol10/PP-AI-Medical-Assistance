// src/config/gemini.js
// Note: project expects Node-style requires in this file (keep same style as repo)
const {
  GoogleGenerativeAI,
  HarmCategory,
  HarmBlockThreshold,
} = require("@google/generative-ai");

const DEFAULT_MODELS = ["gemini-1.5-flash", "gemini-1.5-pro"]; // preferred order
const MODEL_NAME = process.env.REACT_APP_MODEL_NAME || DEFAULT_MODELS[0];
const API_KEY = process.env.REACT_APP_GEMINI_API_KEY;

if (!API_KEY) {
  console.error(
    "Missing REACT_APP_GEMINI_API_KEY. Add it to frontend/.env and restart the dev server."
  );
}

const generationConfig = {
  temperature: 0.9,
  topK: 1,
  topP: 1,
  maxOutputTokens: 2048,
};

const safetySettings = [
  {
    category: HarmCategory.HARM_CATEGORY_HARASSMENT,
    threshold: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
  },
  {
    category: HarmCategory.HARM_CATEGORY_HATE_SPEECH,
    threshold: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
  },
  {
    category: HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
    threshold: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
  },
  {
    category: HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
    threshold: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
  },
];

// tiny helper
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

async function runChat(prompt) {
  // create client with your key
  const genAI = new GoogleGenerativeAI(API_KEY);

  // try models in order; the code will recreate model if we switch fallback
  let currentModelName = MODEL_NAME;
  let model = genAI.getGenerativeModel({ model: currentModelName });

  async function sendWithRetries(pr, maxRetries = 4) {
    for (let attempt = 0; attempt <= maxRetries; attempt++) {
      try {
        const chat = model.startChat({
          generationConfig,
          safetySettings,
          history: [], // send fresh prompt; adjust if you need conversation history
        });

        const result = await chat.sendMessage(pr);
        const response = result.response;
        return response.text();
      } catch (err) {
        const msg = (err && err.message) || String(err);
        // If model not found / not supported -> switch to fallback (flash)
        if (
          (msg.includes("not found") || msg.includes("not supported") || msg.includes("404")) &&
          currentModelName !== DEFAULT_MODELS[0]
        ) {
          console.warn(`Model ${currentModelName} not available. Switching to ${DEFAULT_MODELS[0]}.`);
          currentModelName = DEFAULT_MODELS[0];
          model = genAI.getGenerativeModel({ model: currentModelName });
          // immediate retry without backoff
          continue;
        }

        // Quota / rate limit error -> exponential backoff + jitter, then retry
        if (msg.includes("429") || msg.toLowerCase().includes("quota")) {
          if (attempt === maxRetries) throw err;
          const backoffBase = Math.min(1000 * 2 ** attempt, 30000); // cap 30s
          const jitter = Math.floor(Math.random() * 1000);
          const waitMs = backoffBase + jitter;
          console.warn(`Received 429/quota. Backing off ${waitMs}ms (attempt ${attempt}).`);
          await wait(waitMs);
          continue;
        }

        // Other errors: rethrow
        throw err;
      }
    }
    throw new Error("Failed to get response after retries");
  }

  return await sendWithRetries(prompt, 4);
}

export default runChat;
