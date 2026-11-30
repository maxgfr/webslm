import Link from "next/link";

export default function Home() {
  return (
    <>
      <h1>webslm with Next.js</h1>
      <ul>
        <li>
          <Link href="/browser">In the browser</Link>: a client component chats with a model running
          in the page (a Web Worker, WebGPU or WebAssembly), cached for offline use.
        </li>
        <li>
          <Link href="/server">Route handler</Link>: the server runs the model in Node and streams
          the answer.
        </li>
        <li>
          <Link href="/ai-sdk">AI SDK</Link>: <code>useChat</code> on the page,{" "}
          <code>streamText</code> with the webslm provider in a route handler.
        </li>
      </ul>
    </>
  );
}
