// Fake backend for previewing the UI in a normal browser: open index.html?mock
// Not used by the real app.
window.mockApi = (() => {
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  let pending = null;
  const status = { local: "starting", local_detail: "loading the model...", gemini: "on", gemini_detail: "", mode: "auto",
                   gemini_model: "gemini-flash-latest", tts: true, voice_input: true };
  setTimeout(() => { status.local = "ready"; status.local_detail = "loaded in 9s"; window.areis.onStatus({ ...status }); }, 1500);
  let aid = 0;
  const play = (q, title, channel) => ({ name: "play_youtube", args: { query: q }, ok: true, error: "", ms: 1164,
    url: "https://www.youtube.com/watch?v=4NRXx6U8ABQ", title, channel, action_id: ++aid });
  const now = Date.now() / 1000;
  const mem = { enabled: true, promote_after: 2,
    reasons: {}, stats: { actions: 14, success: 11, wrong: 2, failed: 1, held: 0, corrections: 2, skills: 1 },
    skills: [{ id: 1, name: "play_hello_lionel_richie", tool: "play_youtube", args: { query: "hello lionel richie" },
               triggers: ["play hello", "play hello please", "can you play hello"], uses: 3, successes: 3, failures: 0, enabled: 1 }],
    corrections: [
      { id: 2, user_text: "play numb", wrong_tool: "play_youtube", wrong_args: { query: "numb" }, right_tool: "play_youtube",
        right_args: { query: "numb linkin park" }, failure_reason: "ambiguous_instruction", successes: 1, skill_id: null },
      { id: 1, user_text: "play hello", wrong_tool: "play_youtube", wrong_args: { query: "hello adele" }, right_tool: "play_youtube",
        right_args: { query: "hello lionel richie" }, failure_reason: "ambiguous_instruction", successes: 2, skill_id: 1 }],
    recent: [
      { ts: now - 60, source: "skill", outcome: "success", user_text: "play hello", args: { query: "hello lionel richie" } },
      { ts: now - 300, source: "user_correction", outcome: "success", user_text: "play hello", args: { query: "hello lionel richie" } },
      { ts: now - 320, source: "reasoning", outcome: "wrong", user_text: "play hello", args: { query: "hello adele" } }] };
  return {
    get_status: async () => ({ ...status }),
    set_tts: async (on) => on,
    set_mode: async (m) => { status.mode = m; return { ...status }; },
    new_chat: async () => true,
    open_url: async () => true,
    memory_state: async () => mem,
    memory_edit: async () => mem,
    correct: async (id, text) => {
      await wait(900);
      return { reply: "Playing Lionel Richie - Hello (Official Music Video) on YouTube. Got it, I'll remember that.", brain: "Gemini",
               route_reason: "correcting what I did for \"play hello\"", escalation: "", llm_ms: [["Gemini", 1650]], total_ms: 2900,
               pending: null, source: "user_correction", memory: null, learned: { correction_id: 3, reason: "ambiguous_instruction" },
               gate: { tool: "play_youtube", act: true, confidence: 0.95, kind: "", reason: "confidence 0.95" },
               tools: [play("hello lionel richie", "Lionel Richie - Hello (Official Music Video)", "Lionel Richie")] };
    },
    start_recording: async () => ({ ok: true }),
    stop_recording: async () => { await wait(500); return { text: "play save your tears by the weeknd", ms: 420 }; },
    send: async (text) => {
      await wait(900);
      const t = text.toLowerCase();
      if (pending && t === "yes") {
        pending = null;
        return { reply: "Deleted notes.txt.", brain: "Local", route_reason: "answer to a confirm question", escalation: "",
                 gate: null, tools: [{ name: "delete_file", args: { path: "notes.txt" }, ok: true, error: "", ms: 12, url: "", title: "Deleted notes.txt", channel: "" }],
                 llm_ms: [], total_ms: 15, pending: null };
      }
      if (t.includes("delete")) {
        pending = true;
        return { reply: "I'm about 97% sure. I'm going to permanently delete notes.txt. Should I go ahead?", brain: "Local",
                 route_reason: "short, direct command", escalation: "", tools: [], llm_ms: [["Local", 1320]], total_ms: 1340,
                 gate: { tool: "delete_file", act: false, confidence: 0.97, kind: "confirm", reason: "high-risk action always needs a yes" },
                 pending: { kind: "confirm", can_confirm: true } };
      }
      if (t.includes("that song")) {
        return { reply: "I'm about 30% sure. Which song or video do you mean? Tell me a title or an artist.", brain: "Local",
                 route_reason: "short, direct command", escalation: "", tools: [], llm_ms: [["Local", 1192]], total_ms: 1210,
                 gate: { tool: "play_youtube", act: false, confidence: 0.3, kind: "clarify", reason: "ambiguity check flagged the arguments" },
                 pending: { kind: "clarify", can_confirm: false } };
      }
      if (t.includes("hello")) {
        return { reply: "Playing Lionel Richie - Hello (Official Music Video) on YouTube.", brain: "Memory",
                 route_reason: "skill 'play_hello_lionel_richie'", escalation: "", llm_ms: [], total_ms: 1180, pending: null,
                 source: "skill", memory: { kind: "skill", mode: "replay", name: "play_hello_lionel_richie", trigger: "play hello" },
                 gate: null, tools: [play("hello lionel richie", "Lionel Richie - Hello (Official Music Video)", "Lionel Richie")] };
      }
      if (t.includes("explain")) {
        return { reply: "A process is a running program with its own memory space. A thread is a path of execution inside a process; threads of the same process share its memory, which makes them cheaper to create but means they must coordinate access to shared data.",
                 brain: "Gemini", route_reason: "open-ended request ('explain')", escalation: "", tools: [], gate: null,
                 llm_ms: [["Gemini", 2140]], total_ms: 2160, pending: null };
      }
      if (t.includes("focus")) {
        return { reply: "Playing Deep Focus - Music for Studying and Concentration on YouTube.", brain: "Gemini",
                 route_reason: "open-ended request ('pick')", escalation: "", llm_ms: [["Gemini", 1810]], total_ms: 3020, pending: null,
                 gate: { tool: "play_youtube", act: true, confidence: 0.85, kind: "", reason: "confidence 0.85" },
                 tools: [play("deep focus music for studying", "Deep Focus - Music for Studying and Concentration", "Yellow Brick Cinema")] };
      }
      return { reply: "Playing The Weeknd - Blinding Lights (Official Video) on YouTube.", brain: "Local",
               route_reason: "short, direct command", escalation: "", llm_ms: [["Local", 2359]], total_ms: 3523, pending: null,
               gate: { tool: "play_youtube", act: true, confidence: 1.0, kind: "", reason: "confidence 1.00" },
               tools: [play("blinding lights the weeknd", "The Weeknd - Blinding Lights (Official Video)", "The Weeknd")] };
    },
  };
})();
