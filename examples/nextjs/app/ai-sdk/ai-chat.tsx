"use client";

import { useChat } from "@ai-sdk/react";
import { useState } from "react";

export function AiChat() {
  // Posts to /api/chat (the default transport) and streams the answer.
  const { messages, sendMessage, status, error } = useChat();
  const [draft, setDraft] = useState("What is the capital of France?");
  const busy = status === "submitted" || status === "streaming";

  return (
    <section>
      <p id="status">{status}</p>
      {error !== undefined && <p role="alert">{error.message}</p>}
      <form
        onSubmit={(event) => {
          event.preventDefault();
          void sendMessage({ text: draft });
        }}
      >
        <input aria-label="Prompt" value={draft} onChange={(event) => setDraft(event.target.value)} />
        <button type="submit" disabled={busy}>
          Ask
        </button>
      </form>
      {messages.map((message) => (
        <p key={message.id} className={`message message-${message.role}`}>
          <b>{message.role}</b>{" "}
          {message.parts.map((part, index) => (part.type === "text" ? <span key={index}>{part.text}</span> : null))}
        </p>
      ))}
    </section>
  );
}
