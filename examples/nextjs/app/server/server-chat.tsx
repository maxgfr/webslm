"use client";

import { useState } from "react";

export function ServerChat() {
  const [draft, setDraft] = useState("What is the capital of France?");
  const [answer, setAnswer] = useState("");
  const [status, setStatus] = useState("idle");

  async function ask() {
    setAnswer("");
    setStatus("answering");
    try {
      const response = await fetch("/api/stream", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ prompt: draft }),
      });
      if (!response.ok || response.body === null) throw new Error(`HTTP ${response.status}`);
      const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        setAnswer((text) => text + value);
      }
      setStatus("done");
    } catch (error) {
      setStatus(`error: ${error instanceof Error ? error.message : String(error)}`);
    }
  }

  return (
    <section>
      <p id="status">{status}</p>
      <form
        onSubmit={(event) => {
          event.preventDefault();
          void ask();
        }}
      >
        <input aria-label="Prompt" value={draft} onChange={(event) => setDraft(event.target.value)} />
        <button type="submit" disabled={status === "answering"}>
          Ask
        </button>
      </form>
      <pre id="answer">{answer}</pre>
    </section>
  );
}
