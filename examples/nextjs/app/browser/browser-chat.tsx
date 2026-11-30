"use client";

import { useState } from "react";
import { useChat, useModel } from "webslm-react";

import { MODEL } from "../model";

export function BrowserChat() {
  // Nothing loads until the button is pressed (`null` loads nothing). The
  // hooks only run in the browser: server rendering never touches webslm.
  const [wanted, setWanted] = useState(false);
  const { model, status, progress, error } = useModel(wanted ? MODEL : null, { device: "auto" });
  const chat = useChat(model, { maxTokens: 128, temperature: 0 });
  const [draft, setDraft] = useState("What is the capital of France?");
  const info = model?.info();

  return (
    <section>
      <p id="status">{chat.isGenerating ? "answering" : status}</p>
      {status === "loading" && progress !== undefined && progress.overallTotalBytes > 0 && (
        <progress value={progress.overallLoadedBytes} max={progress.overallTotalBytes} />
      )}
      {error !== undefined && <p role="alert">{error.message}</p>}
      {info !== undefined && (
        <p id="backend" data-flavour={info.cpu?.flavour ?? ""}>
          {info.backend}
        </p>
      )}
      {status === "idle" && (
        <button type="button" onClick={() => setWanted(true)}>
          Load
        </button>
      )}
      <form
        onSubmit={(event) => {
          event.preventDefault();
          chat.send(draft);
        }}
      >
        <input aria-label="Prompt" value={draft} onChange={(event) => setDraft(event.target.value)} />
        <button type="submit" disabled={status !== "ready" || chat.isGenerating}>
          Ask
        </button>
      </form>
      {chat.messages.map((message, index) => (
        <p key={index} className={`message message-${message.role}`}>
          <b>{message.role}</b> {message.content}
        </p>
      ))}
      {chat.isGenerating && <p className="message message-assistant">{chat.streamingText}</p>}
    </section>
  );
}
