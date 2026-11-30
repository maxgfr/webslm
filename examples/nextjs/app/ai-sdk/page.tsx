import { AiChat } from "./ai-chat";

export default function AiSdkPage() {
  return (
    <>
      <h1>AI SDK</h1>
      <p>
        <code>useChat</code> from <code>@ai-sdk/react</code> talks to <code>app/api/chat/route.ts</code>,
        where <code>streamText</code> runs <code>webslm(&quot;…&quot;)</code> in Node.
      </p>
      <AiChat />
    </>
  );
}
