import { ServerChat } from "./server-chat";

export default function ServerPage() {
  return (
    <>
      <h1>Route handler</h1>
      <p>
        The model runs in the Next.js server (Node), in <code>app/api/stream/route.ts</code>, which
        streams its answer to the page.
      </p>
      <ServerChat />
    </>
  );
}
